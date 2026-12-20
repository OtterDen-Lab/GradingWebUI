"""Tests for encrypted per-user Canvas API credentials."""
from grading_web_ui.web_api.database import get_db_connection, init_database
from grading_web_ui.web_api.services import canvas_credentials


def test_canvas_key_is_encrypted_and_resolved_per_user(tmp_path, monkeypatch):
  monkeypatch.setenv("GRADING_DB_PATH", str(tmp_path / "grading.db"))
  monkeypatch.setenv("CANVAS_CREDENTIAL_ENCRYPTION_KEY", "test-only-secret")
  monkeypatch.setenv("CANVAS_API_URL", "https://canvas.example.test")
  init_database()
  with get_db_connection() as conn:
    conn.execute("""
      INSERT INTO users (username, password_hash, role)
      VALUES ('canvas-user', 'not-used', 'instructor')
    """)
    user_id = conn.execute(
      "SELECT id FROM users WHERE username = 'canvas-user'").fetchone()["id"]

  canvas_credentials.save_credential(user_id, "production", "secret-canvas-key")

  with get_db_connection() as conn:
    stored = conn.execute("""
      SELECT encrypted_api_key FROM user_canvas_credentials
      WHERE user_id = ? AND environment = 'production'
    """, (user_id,)).fetchone()["encrypted_api_key"]
  assert stored != "secret-canvas-key"
  assert canvas_credentials.get_credential_status(user_id)["production"]["configured"]

  captured = {}

  class FakeCanvasInterface:
    def __init__(self, **kwargs):
      captured.update(kwargs)

  monkeypatch.setattr(canvas_credentials, "CanvasInterface", FakeCanvasInterface)
  canvas_credentials.create_canvas_interface(user_id)

  assert captured["canvas_url"] == "https://canvas.example.test"
  assert captured["canvas_key"] == "secret-canvas-key"
  monkeypatch.setenv("CANVAS_API_URL_PROD", "https://wrong.example")
  canvas_credentials.create_canvas_interface(user_id, use_prod=True)
  assert captured["canvas_url"] == "https://canvas.example.test"
  assert captured["canvas_key"] == "secret-canvas-key"
  assert canvas_credentials.delete_credential(user_id, "production")
  assert not canvas_credentials.get_credential_status(user_id)["production"]["configured"]


def _make_user(monkeypatch, tmp_path, username="canvas-user"):
  monkeypatch.setenv("GRADING_DB_PATH", str(tmp_path / "grading.db"))
  monkeypatch.setenv("CANVAS_CREDENTIAL_ENCRYPTION_KEY", "test-only-secret")
  monkeypatch.setenv("CANVAS_API_URL", "https://canvas.example.test")
  init_database()
  with get_db_connection() as conn:
    conn.execute("""
      INSERT INTO users (username, password_hash, role)
      VALUES (?, 'not-used', 'instructor')
    """, (username,))
    return conn.execute(
      "SELECT id FROM users WHERE username = ?", (username,)).fetchone()["id"]


class _FakeResponse:
  def __init__(self, status_code, body=None):
    self.status_code = status_code
    self._body = body or {}

  def json(self):
    return self._body


def test_describe_canvas_error_distinguishes_key_problems():
  import requests
  from canvasapi import exceptions as canvas_exc

  missing = canvas_credentials.describe_canvas_error(
    canvas_credentials.CanvasCredentialsError("No production Canvas API key is configured for this user."))
  assert missing.kind == canvas_credentials.KEY_MISSING
  assert missing.status_code == 422
  assert "connectivity" not in missing.message.lower()

  rejected = canvas_credentials.describe_canvas_error(
    canvas_exc.InvalidAccessToken([{"message": "Invalid access token."}]))
  assert rejected.kind == canvas_credentials.KEY_REJECTED
  assert "rotated" in rejected.message

  no_access = canvas_credentials.describe_canvas_error(canvas_exc.Forbidden("nope"))
  assert no_access.kind == canvas_credentials.KEY_NO_ACCESS
  assert no_access.status_code == 403

  rate_limited = canvas_credentials.describe_canvas_error(
    canvas_exc.RateLimitExceeded("Rate Limit Exceeded"))
  assert rate_limited.kind == canvas_credentials.CANVAS_ERROR

  unreachable = canvas_credentials.describe_canvas_error(requests.ConnectionError("down"))
  assert unreachable.kind == canvas_credentials.CANVAS_UNREACHABLE
  assert "connectivity" in unreachable.message.lower()

  # Not-found is usually a wrong course/assignment ID, not a key problem.
  assert canvas_credentials.canvas_key_problem(
    canvas_exc.ResourceDoesNotExist("Not Found")) is None
  assert canvas_credentials.canvas_error_message(RuntimeError("boom")) == "boom"


def test_verify_credential_reports_missing_key(tmp_path, monkeypatch):
  user_id = _make_user(monkeypatch, tmp_path)

  result = canvas_credentials.verify_credential(user_id)

  assert result["ok"] is False
  assert result["problem"] == canvas_credentials.KEY_MISSING


def test_verify_credential_caches_successful_check(tmp_path, monkeypatch):
  import requests

  user_id = _make_user(monkeypatch, tmp_path)
  canvas_credentials.save_credential(user_id, "production", "good-key")
  calls = {}

  def fake_get(url, headers, timeout):
    calls.update(url=url, headers=headers, timeout=timeout)
    return _FakeResponse(200, {"id": 42, "name": "Sam O", "login_id": "sam"})

  monkeypatch.setattr(requests, "get", fake_get)
  result = canvas_credentials.verify_credential(user_id)

  assert result == {"ok": True}
  assert calls["url"] == "https://canvas.example.test/api/v1/users/self"
  assert calls["headers"]["Authorization"] == "Bearer good-key"
  assert calls["timeout"] > 0
  status = canvas_credentials.get_credential_status(user_id)["production"]
  assert status["verify_status"] == "ok"
  assert status["verified_at"]

  # Saving a replacement key clears the stale check.
  canvas_credentials.save_credential(user_id, "production", "new-key")
  status = canvas_credentials.get_credential_status(user_id)["production"]
  assert status["verify_status"] is None
  assert status["verified_at"] is None


def test_verify_credential_reports_rejected_key(tmp_path, monkeypatch):
  import requests

  user_id = _make_user(monkeypatch, tmp_path)
  canvas_credentials.save_credential(user_id, "production", "rotated-key")
  monkeypatch.setattr(requests, "get", lambda *a, **k: _FakeResponse(401))

  result = canvas_credentials.verify_credential(user_id)

  assert result["ok"] is False
  assert result["problem"] == canvas_credentials.KEY_REJECTED
  assert canvas_credentials.get_credential_status(user_id)["production"]["verify_status"] == "rejected"


def test_verify_credential_reports_unreachable_canvas(tmp_path, monkeypatch):
  import requests

  user_id = _make_user(monkeypatch, tmp_path)
  canvas_credentials.save_credential(user_id, "production", "good-key")

  def raise_timeout(*args, **kwargs):
    raise requests.Timeout("timed out")

  monkeypatch.setattr(requests, "get", raise_timeout)
  result = canvas_credentials.verify_credential(user_id)

  assert result["ok"] is False
  assert result["problem"] == canvas_credentials.CANVAS_UNREACHABLE
  # An outage says nothing about the key, so the cached status is untouched.
  assert canvas_credentials.get_credential_status(user_id)["production"]["verify_status"] is None


def test_real_canvas_rejection_updates_cached_status(tmp_path, monkeypatch):
  from canvasapi.exceptions import Forbidden, InvalidAccessToken

  user_id = _make_user(monkeypatch, tmp_path)
  canvas_credentials.save_credential(user_id, "production", "rotated-key")

  canvas_credentials.canvas_key_problem(Forbidden("no access"), user_id)
  assert canvas_credentials.get_credential_status(user_id)["production"]["verify_status"] is None

  problem = canvas_credentials.canvas_key_problem(InvalidAccessToken("401"), user_id)
  assert problem.kind == canvas_credentials.KEY_REJECTED
  assert canvas_credentials.get_credential_status(user_id)["production"]["verify_status"] == "rejected"
