"""Encrypted per-user Canvas credential storage and client creation."""
import base64
import hashlib
import os
from dataclasses import dataclass

from cryptography.fernet import Fernet, InvalidToken
from lms_interface.canvas_interface import CanvasInterface

from ..database import get_db_connection


class CanvasCredentialsError(ValueError):
  """Raised when a user's Canvas credentials cannot be used."""


def environment_name(use_prod: bool) -> str:
  return "production" if use_prod else "development"


def _fernet() -> Fernet:
  secret = os.getenv("CANVAS_CREDENTIAL_ENCRYPTION_KEY", "").strip()
  if not secret:
    raise CanvasCredentialsError(
      "Canvas credential storage is unavailable: set CANVAS_CREDENTIAL_ENCRYPTION_KEY on the server.")
  key = base64.urlsafe_b64encode(hashlib.sha256(secret.encode()).digest())
  return Fernet(key)


def get_credential_status(user_id: int) -> dict:
  """Saved-key status from the database only; never contacts Canvas."""
  with get_db_connection() as conn:
    rows = conn.execute("""
      SELECT environment, updated_at, verify_status, verified_at
      FROM user_canvas_credentials
      WHERE user_id = ?
    """, (user_id,)).fetchall()
  by_env = {row["environment"]: row for row in rows}
  status = {}
  for environment in ("development", "production"):
    row = by_env.get(environment)
    status[environment] = {
      "configured": row is not None,
      "updated_at": row["updated_at"] if row else None,
      "verify_status": row["verify_status"] if row else None,
      "verified_at": row["verified_at"] if row else None,
    }
  return status


def save_credential(user_id: int, environment: str, api_key: str) -> None:
  if environment not in ("development", "production"):
    raise CanvasCredentialsError("Canvas environment must be development or production.")
  api_key = api_key.strip()
  if not api_key:
    raise CanvasCredentialsError("Canvas API key is required.")
  encrypted_key = _fernet().encrypt(api_key.encode()).decode()
  with get_db_connection() as conn:
    conn.execute("""
      INSERT INTO user_canvas_credentials (user_id, environment, encrypted_api_key)
      VALUES (?, ?, ?)
      ON CONFLICT(user_id, environment) DO UPDATE SET
        encrypted_api_key = excluded.encrypted_api_key,
        updated_at = CURRENT_TIMESTAMP,
        verify_status = NULL,
        verified_at = NULL
    """, (user_id, environment, encrypted_key))


def delete_credential(user_id: int, environment: str) -> bool:
  if environment not in ("development", "production"):
    raise CanvasCredentialsError("Canvas environment must be development or production.")
  with get_db_connection() as conn:
    result = conn.execute("""
      DELETE FROM user_canvas_credentials WHERE user_id = ? AND environment = ?
    """, (user_id, environment))
  return result.rowcount > 0


def _get_api_key(user_id: int, environment: str) -> str:
  with get_db_connection() as conn:
    row = conn.execute("""
      SELECT encrypted_api_key FROM user_canvas_credentials
      WHERE user_id = ? AND environment = ?
    """, (user_id, environment)).fetchone()
  if not row:
    raise CanvasCredentialsError(
      f"No {environment} Canvas API key is configured for this user.")
  try:
    return _fernet().decrypt(row["encrypted_api_key"].encode()).decode()
  except (InvalidToken, UnicodeDecodeError) as exc:
    raise CanvasCredentialsError(
      "The saved Canvas API key cannot be decrypted. Ask an administrator to verify CANVAS_CREDENTIAL_ENCRYPTION_KEY.") from exc


def create_canvas_interface(user_id: int, *, use_prod: bool = False,
                            privacy_mode: str | None = None,
                            reveal_identity: bool = False) -> CanvasInterface:
  """Create a Canvas client using only the requesting user's saved key."""
  canvas_url = configured_canvas_url()
  return CanvasInterface(
    prod=True,
    canvas_url=canvas_url,
    canvas_key=_get_api_key(user_id, "production"),
    privacy_mode=privacy_mode,
    reveal_identity=reveal_identity,
  )


def configured_canvas_url() -> str:
  url = os.getenv("CANVAS_API_URL", "").strip().rstrip("/")
  if not url:
    raise CanvasCredentialsError("Canvas URL is not configured on the server (CANVAS_API_URL).")
  return url


# --- Canvas key verification and error classification -----------------------

CANVAS_VERIFY_TIMEOUT_SECONDS = 10

KEY_MISSING = "missing"
KEY_REJECTED = "rejected"
KEY_NO_ACCESS = "no_access"
CANVAS_UNREACHABLE = "unreachable"
CANVAS_ERROR = "error"

_KEY_SETTINGS_HINT = "Open the Canvas button in the header to update it."


@dataclass
class CanvasProblem:
  """A user-facing explanation of why a Canvas call failed."""
  kind: str
  message: str
  status_code: int


def _api_base(canvas_url: str) -> str:
  url = canvas_url.rstrip("/")
  return url if url.endswith("/api/v1") else f"{url}/api/v1"


def describe_canvas_error(exc: BaseException) -> CanvasProblem:
  """Classify a Canvas failure so the UI can say what is actually wrong.

  Distinguishes a missing key, a key Canvas rejects (expired, rotated or
  revoked), a key that works but lacks access, and Canvas being unreachable.
  """
  import requests
  from canvasapi import exceptions as canvas_exc

  if isinstance(exc, CanvasCredentialsError):
    return CanvasProblem(KEY_MISSING, f"{exc} {_KEY_SETTINGS_HINT}", 422)
  if isinstance(exc, canvas_exc.InvalidAccessToken):
    return CanvasProblem(
      KEY_REJECTED,
      "Canvas rejected your saved API key. It may have expired or been "
      f"rotated. Generate a new key in Canvas and save it here. {_KEY_SETTINGS_HINT}",
      422)
  if isinstance(exc, canvas_exc.RateLimitExceeded):
    return CanvasProblem(
      CANVAS_ERROR, "Canvas rate limit exceeded. Wait a minute and retry.", 503)
  if isinstance(exc, (canvas_exc.Unauthorized, canvas_exc.Forbidden)):
    return CanvasProblem(
      KEY_NO_ACCESS,
      "Your Canvas API key works, but it cannot access this course or "
      "assignment. Check that the key belongs to an account enrolled as a "
      "teacher in the course.",
      403)
  if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
    return CanvasProblem(
      CANVAS_UNREACHABLE,
      "Could not reach Canvas from the grading server. Check Canvas "
      "connectivity and retry.",
      503)
  return CanvasProblem(CANVAS_ERROR, f"Canvas request failed: {exc}", 502)


def _record_verify_status(user_id: int, status: str) -> None:
  with get_db_connection() as conn:
    conn.execute("""
      UPDATE user_canvas_credentials
      SET verify_status = ?, verified_at = CURRENT_TIMESTAMP
      WHERE user_id = ? AND environment = 'production'
    """, (status, user_id))


def record_canvas_failure(user_id: int | None, exc: BaseException) -> None:
  """Mark the cached key status rejected when a real Canvas call says so.

  Only an explicit token rejection changes the cache: outages and permission
  errors say nothing about whether the key itself is still valid.
  """
  if not isinstance(user_id, int):
    return
  if describe_canvas_error(exc).kind != KEY_REJECTED:
    return
  try:
    _record_verify_status(user_id, KEY_REJECTED)
  except Exception:
    pass


def verify_credential(user_id: int) -> dict:
  """Check the user's saved key against Canvas and cache the outcome.

  Called only on explicit user action (saving a key or "Check key"), never
  on page load. Never raises for Canvas or credential failures.
  """
  import requests

  try:
    api_key = _get_api_key(user_id, "production")
    canvas_url = configured_canvas_url()
    response = requests.get(
      f"{_api_base(canvas_url)}/users/self",
      headers={"Authorization": f"Bearer {api_key}"},
      timeout=CANVAS_VERIFY_TIMEOUT_SECONDS,
    )
  except Exception as exc:
    problem = describe_canvas_error(exc)
    return {"ok": False, "problem": problem.kind, "message": problem.message}

  if response.status_code == 200:
    _record_verify_status(user_id, "ok")
    return {"ok": True}
  if response.status_code == 401:
    _record_verify_status(user_id, KEY_REJECTED)
    problem = describe_canvas_error(_invalid_token_error())
  else:
    problem = CanvasProblem(
      CANVAS_ERROR,
      f"Canvas returned HTTP {response.status_code} while checking your key.",
      502)
  return {"ok": False, "problem": problem.kind, "message": problem.message}


def _invalid_token_error() -> BaseException:
  from canvasapi.exceptions import InvalidAccessToken
  return InvalidAccessToken("401")


KEY_PROBLEMS = frozenset({KEY_MISSING, KEY_REJECTED, KEY_NO_ACCESS})


def canvas_key_problem(exc: BaseException,
                       user_id: int | None = None) -> CanvasProblem | None:
  """Return the classified problem only when it is about the user's key.

  When ``user_id`` is given, a rejected key also updates the cached status.
  """
  record_canvas_failure(user_id, exc)
  problem = describe_canvas_error(exc)
  return problem if problem.kind in KEY_PROBLEMS else None


def canvas_error_message(exc: BaseException, user_id: int | None = None) -> str:
  """Prefer the specific key explanation; otherwise keep the raw error text."""
  problem = canvas_key_problem(exc, user_id)
  return problem.message if problem else str(exc)
