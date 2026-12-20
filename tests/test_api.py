"""
Basic API tests to verify setup.
"""
import asyncio
import base64
import csv
import io
import os
import time
from pathlib import Path
import zipfile
from concurrent.futures import ThreadPoolExecutor
import pytest
import fitz
from fastapi.testclient import TestClient
from grading_web_ui.web_api.main import app
from grading_web_ui.web_api.database import get_db_connection
from grading_web_ui.web_api.repositories.session_repository import SessionRepository
from grading_web_ui.web_api.repositories.problem_metadata_repository import ProblemMetadataRepository
from grading_web_ui.web_api.repositories.feedback_tag_repository import FeedbackTagRepository
from grading_web_ui.web_api.repositories.problem_stats_repository import ProblemStatsRepository
from grading_web_ui.web_api.repositories.session_assignment_repository import SessionAssignmentRepository
from grading_web_ui.web_api.repositories import with_transaction
from grading_web_ui.web_api.domain.submission import Submission
from grading_web_ui.web_api.domain.problem import Problem
from grading_web_ui.web_api import workflow_locks


@pytest.fixture
def client(tmp_path, monkeypatch):
  """Create authenticated test client with isolated DB"""
  db_path = tmp_path / "test_api.db"
  monkeypatch.setenv("GRADING_DB_PATH", str(db_path))
  monkeypatch.setenv("GRADING_BOOTSTRAP_ADMIN_USERNAME", "admin")
  monkeypatch.setenv("GRADING_BOOTSTRAP_ADMIN_PASSWORD", "changeme123")
  monkeypatch.setenv("GRADING_BOOTSTRAP_ADMIN_EMAIL", "admin@example.com")
  monkeypatch.setenv("AUTH_COOKIE_SECURE", "false")
  monkeypatch.setenv("CANVAS_API_URL", "https://canvas.example.test")
  monkeypatch.setenv("CANVAS_API_KEY", "test-canvas-key")
  monkeypatch.setenv("GRADING_STRICT_STARTUP_CONFIG", "true")

  with TestClient(app) as test_client:
    login_response = test_client.post(
      "/api/auth/login",
      json={
        "username": "admin",
        "password": "changeme123"
      }
    )
    assert login_response.status_code == 200
    yield test_client


def test_version_info_reports_deployment_metadata(client):
  response = client.get("/api/version")

  assert response.status_code == 200
  payload = response.json()
  assert payload["display"]
  assert "branch" in payload
  assert "commit" in payload
  assert payload["is_testing"] is (payload["branch"] == "testing")
  if payload["is_testing"]:
    assert payload["display"] == f"testing · {payload['commit']}"


@pytest.mark.parametrize("path", ["/123", "/123/4"])
def test_numeric_grading_routes_serve_application_shell(client, path):
  """Deep links must survive a full browser refresh."""
  response = client.get(path)

  assert response.status_code == 200
  assert "Web Grading Interface" in response.text


def create_test_session(client, assignment_name: str = "Test Session") -> int:
  """Create a session through API and return session_id."""
  response = client.post("/api/sessions",
                         json={
                           "course_id": 12345,
                           "assignment_id": 67890,
                           "assignment_name": assignment_name
                         })
  assert response.status_code == 200
  return response.json()["id"]


def test_legacy_session_requires_canvas_target_confirmation(client, monkeypatch):
  from grading_web_ui.web_api.routes import sessions as sessions_routes

  session_id = create_test_session(client)
  repo = SessionRepository()
  metadata = repo.get_metadata(session_id)
  assert metadata.pop("canvas_target_url") == "https://canvas.example.test"
  repo.update_metadata(session_id, metadata)

  response = client.post(f"/api/finalize/{session_id}/finalize")
  assert response.status_code == 409
  assert "confirm" in response.json()["detail"].lower()

  class FakeCourse:
    name = "Course"

    def get_assignment(self, assignment_id):
      return type("Assignment", (), {"name": "Exam"})()

  class FakeCanvas:
    def get_course(self, course_id):
      return FakeCourse()

  monkeypatch.setattr(sessions_routes, "_canvas_for_user", lambda *args, **kwargs: FakeCanvas())
  path = f"/api/sessions/{session_id}/canvas-config?course_id=12345&assignment_id=67890"
  assert client.put(path).status_code == 409
  assert client.put(path + "&confirmed_canvas_url=https%3A%2F%2Fcanvas.example.test").status_code == 200
  assert repo.get_metadata(session_id)["canvas_target_url"] == "https://canvas.example.test"

  monkeypatch.setenv("CANVAS_API_URL", "https://other.example")
  assert client.post(f"/api/finalize/{session_id}/finalize").status_code == 409


def seed_submission_with_problem(session_id: int,
                                 *,
                                 document_id: int = 1,
                                 student_name: str = "Student One",
                                 canvas_user_id: int | None = None,
                                 file_hash: str | None = None,
                                 original_filename: str | None = None,
                                 exam_pdf_data: str | None = None,
                                 problem_number: int = 1,
                                 graded: bool = False,
                                 score: float | None = None,
                                 feedback: str | None = None,
                                 is_blank: bool = False,
                                 blank_method: str | None = None,
                                 blank_reasoning: str | None = None,
                                 region_coords: dict | None = None,
                                 qr_encrypted_data: str | None = None,
                                 max_points: float | None = None) -> tuple[int, int]:
  """Create one submission and one problem via repositories."""
  with with_transaction() as repos:
    created_submission = repos.submissions.create(
      Submission(
        id=0,
        session_id=session_id,
        document_id=document_id,
        approximate_name=None,
        name_image_data=None,
        student_name=student_name,
        display_name=student_name,
        canvas_user_id=canvas_user_id,
        page_mappings={},
        file_hash=file_hash,
        original_filename=original_filename,
        exam_pdf_data=exam_pdf_data,
      ))
    created_problem = repos.problems.create(
      Problem(
        id=0,
        session_id=session_id,
        submission_id=created_submission.id,
        problem_number=problem_number,
        graded=graded,
        score=score,
        feedback=feedback,
        is_blank=is_blank,
        blank_method=blank_method,
        blank_reasoning=blank_reasoning,
        region_coords=region_coords,
        qr_encrypted_data=qr_encrypted_data,
        max_points=max_points,
      ))
    return created_submission.id, created_problem.id


def test_no_default_admin_without_bootstrap(tmp_path, monkeypatch):
  """Without bootstrap env vars, database should not include known default admin."""
  db_path = tmp_path / "test_no_default_admin.db"
  monkeypatch.setenv("GRADING_DB_PATH", str(db_path))
  monkeypatch.delenv("GRADING_BOOTSTRAP_ADMIN_USERNAME", raising=False)
  monkeypatch.delenv("GRADING_BOOTSTRAP_ADMIN_PASSWORD", raising=False)
  monkeypatch.delenv("GRADING_BOOTSTRAP_ADMIN_EMAIL", raising=False)
  monkeypatch.setenv("AUTH_COOKIE_SECURE", "false")
  monkeypatch.setenv("CANVAS_API_URL", "https://canvas.example.test")
  monkeypatch.setenv("CANVAS_API_KEY", "test-canvas-key")
  monkeypatch.setenv("GRADING_STRICT_STARTUP_CONFIG", "true")

  with TestClient(app) as test_client:
    login_response = test_client.post(
      "/api/auth/login",
      json={
        "username": "admin",
        "password": "changeme123"
      }
    )
  assert login_response.status_code == 401


def test_login_sets_secure_cookie_when_enabled(tmp_path, monkeypatch):
  """Auth cookie should include Secure flag when AUTH_COOKIE_SECURE=true."""
  db_path = tmp_path / "test_cookie_secure.db"
  monkeypatch.setenv("GRADING_DB_PATH", str(db_path))
  monkeypatch.setenv("GRADING_BOOTSTRAP_ADMIN_USERNAME", "admin")
  monkeypatch.setenv("GRADING_BOOTSTRAP_ADMIN_PASSWORD", "changeme123")
  monkeypatch.setenv("GRADING_BOOTSTRAP_ADMIN_EMAIL", "admin@example.com")
  monkeypatch.setenv("AUTH_COOKIE_SECURE", "true")
  monkeypatch.setenv("CANVAS_API_URL", "https://canvas.example.test")
  monkeypatch.setenv("CANVAS_API_KEY", "test-canvas-key")
  monkeypatch.setenv("GRADING_STRICT_STARTUP_CONFIG", "true")

  with TestClient(app) as test_client:
    response = test_client.post(
      "/api/auth/login",
      json={
        "username": "admin",
        "password": "changeme123"
      }
    )

  assert response.status_code == 200
  set_cookie = response.headers.get("set-cookie", "")
  assert "Secure" in set_cookie


def test_health_check(client):
  """Test health endpoint"""
  response = client.get("/api/health")
  assert response.status_code == 200
  data = response.json()
  assert data["status"] == "healthy"
  assert "version" in data
  assert "requests_total" in data
  assert "requests_5xx_total" in data


def test_metrics_endpoint(client):
  """Metrics endpoint should return runtime counters for instructors."""
  response = client.get("/api/metrics")
  assert response.status_code == 200
  data = response.json()
  assert "requests_total" in data
  assert "status_buckets" in data
  assert "route_totals" in data


def test_create_session(client):
  """Test session creation"""
  response = client.post("/api/sessions",
                         json={
                           "course_id": 12345,
                           "assignment_id": 67890,
                           "assignment_name": "Test Exam"
                         })
  assert response.status_code == 200
  data = response.json()
  assert data["assignment_name"] == "Test Exam"
  assert data["status"] == "preprocessing"
  assert data["qr_scan_enabled"] is False
  assert data["qr_scan_max_dpi"] == 300
  assert data["llm_blank_detection_enabled"] is True


def test_session_without_llm_blank_flag_defaults_enabled(client):
  """Sessions predating the flag should report AI blank detection as on."""
  session_id = create_test_session(client)
  repo = SessionRepository()
  metadata = repo.get_metadata(session_id)
  metadata.pop("llm_blank_detection_enabled")
  repo.update_metadata(session_id, metadata)

  response = client.get(f"/api/sessions/{session_id}")
  assert response.status_code == 200
  assert response.json()["llm_blank_detection_enabled"] is True


def test_create_session_accepts_qr_scan_settings(client):
  """Session creation should persist explicit QR scan settings."""
  response = client.post("/api/sessions",
                         json={
                           "course_id": 12345,
                           "assignment_id": 67890,
                           "assignment_name": "Test Exam",
                           "qr_scan_enabled": True,
                           "qr_scan_max_dpi": 150
                         })
  assert response.status_code == 200
  data = response.json()
  assert data["qr_scan_enabled"] is True
  assert data["qr_scan_max_dpi"] == 150


def test_create_session_rejects_invalid_qr_scan_max_dpi(client):
  """Session creation should reject unsupported QR DPI values."""
  response = client.post("/api/sessions",
                         json={
                           "course_id": 12345,
                           "assignment_id": 67890,
                           "assignment_name": "Test Exam",
                           "qr_scan_max_dpi": 900
                         })
  assert response.status_code == 400
  assert "qr_scan_max_dpi must be one of" in response.json()["detail"]


def test_get_nonexistent_session(client):
  """Test getting non-existent session returns 404"""
  response = client.get("/api/sessions/99999")
  assert response.status_code == 404


def test_list_sessions(client):
  """Test listing sessions"""
  # Create a session first
  client.post("/api/sessions",
              json={
                "course_id": 12345,
                "assignment_id": 67890,
                "assignment_name": "Test Exam"
              })

  # List sessions
  response = client.get("/api/sessions")
  assert response.status_code == 200
  data = response.json()
  assert isinstance(data, list)
  assert len(data) > 0


def test_matching_students_uses_cached_roster_when_canvas_unavailable(client,
                                                                       monkeypatch):
  """Matching students endpoint should fall back to cached roster on Canvas errors."""
  from grading_web_ui.web_api.routes import matching as matching_routes

  session_id = create_test_session(client, "Matching Cached Roster")
  SessionRepository().update_metadata(
    session_id, {
      "cached_canvas_students": [{
        "user_id": 101,
        "name": "Student One"
      }]
    })

  class FakeCanvasInterface:

    def __init__(self, prod=False, privacy_mode="none"):
      pass

    def get_course(self, course_id):
      raise RuntimeError("simulated canvas network outage")

  monkeypatch.setattr(matching_routes, "CanvasInterface", FakeCanvasInterface)

  response = client.get(f"/api/matching/{session_id}/students")
  assert response.status_code == 200
  payload = response.json()
  assert payload["students"] == [{
    "user_id": 101,
    "name": "Student One",
    "section": None,
    "is_matched": False
  }]


def test_matching_students_returns_503_when_canvas_and_cache_unavailable(
    client, monkeypatch):
  """Matching students endpoint should return 503 if no Canvas roster is available."""
  from grading_web_ui.web_api.routes import matching as matching_routes

  session_id = create_test_session(client, "Matching No Roster")

  class FakeCanvasInterface:

    def __init__(self, prod=False, privacy_mode="none"):
      pass

    def get_course(self, course_id):
      raise RuntimeError("simulated canvas network outage")

  monkeypatch.setattr(matching_routes, "CanvasInterface", FakeCanvasInterface)

  response = client.get(f"/api/matching/{session_id}/students")
  assert response.status_code == 503
  assert "no cached roster" in response.json()["detail"].lower()


def test_matching_students_reports_missing_canvas_key(client, monkeypatch):
  """A missing Canvas key should be reported as such, not as a connectivity outage."""
  from grading_web_ui.web_api.routes import matching as matching_routes
  from grading_web_ui.web_api.services.canvas_credentials import CanvasCredentialsError

  session_id = create_test_session(client, "Matching Missing Key")

  def fake_canvas_for_user(user_id, *, use_prod, privacy_mode):
    raise CanvasCredentialsError(
      "No production Canvas API key is configured for this user.")

  monkeypatch.setattr(matching_routes, "_canvas_for_user", fake_canvas_for_user)

  response = client.get(f"/api/matching/{session_id}/students")
  assert response.status_code == 422
  detail = response.json()["detail"]
  assert "no production canvas api key" in detail.lower()
  assert "connectivity" not in detail.lower()


def test_matching_students_reports_rejected_canvas_key(client, monkeypatch):
  """A rotated or revoked key should be named as the problem."""
  from canvasapi.exceptions import InvalidAccessToken
  from grading_web_ui.web_api.routes import matching as matching_routes

  session_id = create_test_session(client, "Matching Rejected Key")

  def fake_canvas_for_user(user_id, *, use_prod, privacy_mode):
    raise InvalidAccessToken([{"message": "Invalid access token."}])

  monkeypatch.setattr(matching_routes, "_canvas_for_user", fake_canvas_for_user)

  response = client.get(f"/api/matching/{session_id}/students")
  assert response.status_code == 422
  assert "rejected your saved api key" in response.json()["detail"].lower()


def test_canvas_credentials_status_never_calls_canvas(client, monkeypatch):
  """Page-load status reads the cache only; checking Canvas is an explicit POST."""
  import requests
  from grading_web_ui.web_api.routes import canvas_credentials as cred_routes

  def fail_if_called(*args, **kwargs):
    raise AssertionError("status endpoint must not contact Canvas")

  monkeypatch.setattr(requests, "get", fail_if_called)
  response = client.get("/api/canvas/credentials")
  assert response.status_code == 200
  production = response.json()["credentials"]["production"]
  assert production["configured"] is False
  assert "verify_status" in production

  assert client.get("/api/canvas/credentials/verify").status_code != 200
  monkeypatch.setattr(cred_routes, "verify_credential", lambda user_id: {
    "ok": False, "problem": "missing", "message": "No key."})
  response = client.post("/api/canvas/credentials/verify")
  assert response.status_code == 200
  assert response.json()["problem"] == "missing"
  assert "credentials" in response.json()


def test_canvas_info_returns_actionable_error_for_invalid_user_key(client,
                                                                    monkeypatch):
  """Canvas target failures should be JSON errors suitable for the finalize UI."""
  from grading_web_ui.web_api.routes import sessions as sessions_routes

  session_id = create_test_session(client, "Invalid Canvas Key")

  def raise_canvas_auth_error(*args, **kwargs):
    raise RuntimeError("401 Unauthorized")

  monkeypatch.setattr(sessions_routes, "_canvas_for_user", raise_canvas_auth_error)

  response = client.get(f"/api/sessions/{session_id}/canvas-info")

  assert response.status_code == 502
  assert response.headers["content-type"].startswith("application/json")
  assert "api key is correct" in response.json()["detail"].lower()


def test_matching_students_includes_section_labels_when_available(
    client, monkeypatch):
  """Matching students endpoint should expose Canvas section labels."""
  from grading_web_ui.web_api.routes import matching as matching_routes

  session_id = create_test_session(client, "Matching Sections")

  class FakeStudent:

    def __init__(self, user_id, name):
      self.user_id = user_id
      self.name = name

  class FakeAssignment:

    def get_students(self, include_names=True):
      return [
        FakeStudent(101, "Sam Ogden"),
        FakeStudent(102, "Ada Lovelace"),
      ]

  class FakeSection:

    def __init__(self, section_id, name):
      self.id = section_id
      self.name = name

  class FakeEnrollment:

    def __init__(self, user_id, course_section_id):
      self.user_id = user_id
      self.course_section_id = course_section_id

  class FakeCourse:

    def get_assignment(self, assignment_id):
      return FakeAssignment()

    def get_sections(self):
      return [FakeSection(11, "01")]

    def get_enrollments(self, **kwargs):
      return [
        FakeEnrollment(101, 11),
        FakeEnrollment(102, 11),
      ]

  class FakeCanvasInterface:

    def __init__(self, prod=False, privacy_mode="none"):
      pass

    def get_course(self, course_id):
      return FakeCourse()

  monkeypatch.setattr(matching_routes, "CanvasInterface", FakeCanvasInterface)

  response = client.get(f"/api/matching/{session_id}/students")
  assert response.status_code == 200
  payload = response.json()
  assert payload["students"] == [
    {
      "user_id": 102,
      "name": "Ada Lovelace",
      "section": "01",
      "is_matched": False
    },
    {
      "user_id": 101,
      "name": "Sam Ogden",
      "section": "01",
      "is_matched": False
    },
  ]


def test_update_problem_max_points_accepts_zero_to_hundred(client):
  """Max points endpoint should accept values in [0, 100]."""
  session_id = create_test_session(client, "Max Points Range Test")

  response_zero = client.put(
    f"/api/sessions/{session_id}/problem-max-points",
    params={"problem_number": 1, "max_points": 0},
  )
  assert response_zero.status_code == 200
  assert response_zero.json()["max_points"] == 0

  response_hundred = client.put(
    f"/api/sessions/{session_id}/problem-max-points",
    params={"problem_number": 1, "max_points": 100},
  )
  assert response_hundred.status_code == 200
  assert response_hundred.json()["max_points"] == 100


def test_update_problem_max_points_rejects_values_outside_zero_to_hundred(client):
  """Max points endpoint should reject values outside [0, 100]."""
  session_id = create_test_session(client, "Max Points Invalid Range Test")

  response_negative = client.put(
    f"/api/sessions/{session_id}/problem-max-points",
    params={"problem_number": 1, "max_points": -0.1},
  )
  assert response_negative.status_code == 400
  assert "between 0 and 100" in response_negative.json()["detail"]

  response_over = client.put(
    f"/api/sessions/{session_id}/problem-max-points",
    params={"problem_number": 1, "max_points": 100.1},
  )
  assert response_over.status_code == 400
  assert "between 0 and 100" in response_over.json()["detail"]


def test_upload_quiz_yaml_for_session(client):
  """Test uploading quiz YAML directly to session metadata"""
  session_response = client.post("/api/sessions",
                                 json={
                                   "course_id": 12345,
                                   "assignment_id": 67890,
                                   "assignment_name": "YAML Test"
                                 })
  assert session_response.status_code == 200
  session_id = session_response.json()["id"]

  yaml_text = "yaml_id: demo-exam\nquestions: []\n"
  upload_response = client.post(
    f"/api/sessions/{session_id}/quiz-yaml",
    files={
      "yaml_file": ("exam.yaml", yaml_text, "application/x-yaml")
    })

  assert upload_response.status_code == 200
  upload_data = upload_response.json()
  assert upload_data["status"] == "uploaded"
  assert upload_data["filename"] == "exam.yaml"
  assert upload_data["yaml_ids"] == ["demo-exam"]

  status_response = client.get(f"/api/sessions/{session_id}/quiz-yaml")
  assert status_response.status_code == 200
  status_data = status_response.json()
  assert status_data["has_quiz_yaml"] is True
  assert status_data["filename"] == "exam.yaml"


def test_upload_yaml_only_via_upload_endpoint(client):
  """Test YAML-only upload through exam upload endpoint."""
  session_response = client.post("/api/sessions",
                                 json={
                                   "course_id": 12345,
                                   "assignment_id": 67890,
                                   "assignment_name": "Upload YAML Test"
                                 })
  assert session_response.status_code == 200
  session_id = session_response.json()["id"]

  yaml_text = "yaml_id: upload-exam\nquestions: []\n"
  response = client.post(
    f"/api/uploads/{session_id}/upload",
    files=[("files", ("exam.yaml", yaml_text, "application/x-yaml"))])
  assert response.status_code == 200
  data = response.json()
  assert data["status"] == "yaml_uploaded"
  assert data["files_uploaded"] == 0

  status_response = client.get(f"/api/sessions/{session_id}/quiz-yaml")
  assert status_response.status_code == 200
  assert status_response.json()["has_quiz_yaml"] is True


def test_upload_filename_sanitized_for_storage(client):
  """Upload path traversal names should be sanitized before filesystem writes."""
  session_response = client.post("/api/sessions",
                                 json={
                                   "course_id": 12345,
                                   "assignment_id": 67890,
                                   "assignment_name": "Filename Sanitization Test"
                                 })
  assert session_response.status_code == 200
  session_id = session_response.json()["id"]

  pdf_content = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF"
  response = client.post(
    f"/api/uploads/{session_id}/upload",
    files=[("files", ("../../../../exam.pdf", pdf_content, "application/pdf"))])

  assert response.status_code == 200

  session_repo = SessionRepository()
  metadata = session_repo.get_metadata(session_id)
  assert metadata is not None
  stored_paths = [Path(path_str) for path_str in metadata["file_paths"]]
  assert stored_paths
  assert all(".." not in path.parts for path in stored_paths)
  assert all(path.name == "exam.pdf" for path in stored_paths)


def test_zip_upload_rejects_unsafe_paths(client):
  """Zip archives with traversal entries should be rejected."""
  session_response = client.post("/api/sessions",
                                 json={
                                   "course_id": 12345,
                                   "assignment_id": 67890,
                                   "assignment_name": "Zip Safety Test"
                                 })
  assert session_response.status_code == 200
  session_id = session_response.json()["id"]

  zip_buffer = io.BytesIO()
  with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
    zip_file.writestr("../evil.pdf", b"%PDF-1.4\n")
  zip_buffer.seek(0)

  response = client.post(
    f"/api/uploads/{session_id}/upload",
    files=[("files", ("unsafe.zip", zip_buffer.getvalue(), "application/zip"))])

  assert response.status_code == 400
  assert "unsafe file paths" in response.json()["detail"]


def test_delete_session_with_dependent_rows(client):
  """Deleting a session should cascade through dependent rows without FK errors."""
  session_id = create_test_session(client, "Delete Cascade Test")
  seed_submission_with_problem(session_id, graded=False)
  ProblemMetadataRepository().bulk_insert_for_session(
    session_id,
    [{
      "problem_number": 1,
      "max_points": 10.0
    }],
  )
  ProblemStatsRepository().bulk_insert_for_session(
    session_id,
    [{
      "problem_number": 1,
      "num_total": 1,
      "num_graded": 0
    }],
  )
  FeedbackTagRepository().bulk_insert_for_session(
    session_id,
    [{
      "problem_number": 1,
      "short_name": "tag1",
      "comment_text": "comment"
    }],
  )

  with get_db_connection() as conn:
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM users WHERE username = 'admin' LIMIT 1")
    admin_row = cursor.fetchone()
    assert admin_row is not None
    admin_id = admin_row["id"]

  SessionAssignmentRepository().assign_user_to_session(session_id, admin_id,
                                                       admin_id)

  delete_response = client.delete(f"/api/sessions/{session_id}")
  assert delete_response.status_code == 200
  assert delete_response.json()["status"] == "deleted"

  with get_db_connection() as conn:
    cursor = conn.cursor()
    table_filters = {
      "grading_sessions": "id = ?",
      "submissions": "session_id = ?",
      "problems": "session_id = ?",
      "problem_metadata": "session_id = ?",
      "problem_stats": "session_id = ?",
      "feedback_tags": "session_id = ?",
      "session_assignments": "session_id = ?",
    }
    for table, where_clause in table_filters.items():
      cursor.execute(
        f"SELECT COUNT(*) AS count FROM {table} WHERE {where_clause}",
        (session_id, ))
      assert cursor.fetchone()["count"] == 0


def test_regenerate_answer_avoids_signature_mismatch_error(client):
  """Answer regeneration should not fail with unexpected keyword-argument errors."""
  session_id = create_test_session(client, "Regeneration Signature Test")
  _, problem_id = seed_submission_with_problem(
    session_id,
    qr_encrypted_data="invalid-encrypted-payload",
    max_points=5.0,
  )

  response = client.get(f"/api/problems/{problem_id}/regenerate-answer")
  assert response.status_code in (400, 500)
  detail = response.json().get("detail", "")
  assert "unexpected keyword argument" not in detail


def test_prefetch_regeneration_returns_no_qr_data_when_empty(client):
  """Session-level regeneration prefetch should no-op when no QR-backed problems exist."""
  session_id = create_test_session(client, "Regeneration Prefetch Empty")

  response = client.post(f"/api/problems/session/{session_id}/prefetch-regeneration")
  assert response.status_code == 200
  payload = response.json()
  assert payload["status"] == "no_qr_data"
  assert payload["total_qr_problems"] == 0


def test_prefetch_regeneration_warms_cache_for_problem(client, monkeypatch):
  """Session-level regeneration prefetch should warm cache used by regenerate-answer."""
  from grading_web_ui.web_api.routes import problems as problems_routes

  session_id = create_test_session(client, "Regeneration Prefetch Warm")
  _, problem_id = seed_submission_with_problem(
    session_id,
    qr_encrypted_data="fake-encrypted",
    max_points=5.0,
  )

  call_count = {"count": 0}

  def fake_regenerate(**kwargs):
    call_count["count"] += 1
    return {
      "question_type": "numeric",
      "seed": 123,
      "version": "test",
      "answer_objects": [{"value": "42"}],
      "explanation_markdown": "Test explanation"
    }

  monkeypatch.setattr(
    problems_routes,
    "regenerate_from_encrypted_compat",
    fake_regenerate
  )

  prefetch_response = client.post(
    f"/api/problems/session/{session_id}/prefetch-regeneration"
  )
  assert prefetch_response.status_code == 200
  assert prefetch_response.json()["status"] == "started"

  for _ in range(40):
    if call_count["count"] >= 1:
      break
    time.sleep(0.05)
  assert call_count["count"] >= 1

  call_count_before = call_count["count"]
  regen_response = client.get(f"/api/problems/{problem_id}/regenerate-answer")
  assert regen_response.status_code == 200
  regen_payload = regen_response.json()
  assert regen_payload["answers"][0]["value"] == "42"
  assert regen_payload["explanation_markdown"] == "Test explanation"
  assert call_count["count"] == call_count_before


def test_regeneration_cache_persists_when_memory_cache_is_cleared(client, monkeypatch):
  """Regeneration payload should be reused from DB cache after in-memory cache clears."""
  from grading_web_ui.web_api.routes import problems as problems_routes

  session_id = create_test_session(client, "Regeneration Persistent Cache")
  _, problem_id = seed_submission_with_problem(
    session_id,
    qr_encrypted_data="persistent-cache-encrypted",
    max_points=7.0,
  )

  call_count = {"count": 0}

  def fake_regenerate(**kwargs):
    call_count["count"] += 1
    return {
      "question_type": "numeric",
      "seed": 456,
      "version": "test",
      "answer_objects": [{"value": "99"}],
      "explanation_markdown": "Persistent cache explanation"
    }

  monkeypatch.setattr(
    problems_routes,
    "regenerate_from_encrypted_compat",
    fake_regenerate
  )

  first_response = client.get(f"/api/problems/{problem_id}/regenerate-answer")
  assert first_response.status_code == 200
  assert first_response.json()["answers"][0]["value"] == "99"
  assert call_count["count"] == 1

  with get_db_connection() as conn:
    cursor = conn.cursor()
    cursor.execute(
      """
      SELECT regeneration_cache_key, regeneration_response_json
      FROM problems
      WHERE id = ?
      """,
      (problem_id,)
    )
    row = cursor.fetchone()
    assert row is not None
    assert row["regeneration_cache_key"] is not None
    assert row["regeneration_response_json"] is not None

  with problems_routes._regeneration_cache_lock:
    problems_routes._regeneration_cache.clear()

  second_response = client.get(f"/api/problems/{problem_id}/regenerate-answer")
  assert second_response.status_code == 200
  assert second_response.json()["answers"][0]["value"] == "99"
  assert call_count["count"] == 1


def test_manual_qr_payload_updates_problem_and_metadata(client):
  """Manual QR payload endpoint should persist max_points and encrypted data."""
  session_id = create_test_session(client, "Manual QR Payload")
  _, problem_id = seed_submission_with_problem(
    session_id,
    problem_number=4,
    qr_encrypted_data=None,
    max_points=None,
  )

  response = client.post(
    f"/api/problems/{problem_id}/manual-qr",
    json={"payload_text": '{"q": 4, "pts": 9, "s": "manual-encrypted"}'}
  )
  assert response.status_code == 200
  payload = response.json()
  assert payload["status"] == "success"
  assert payload["problem_number"] == 4
  assert payload["max_points"] == 9.0
  assert payload["has_qr_data"] is True

  with get_db_connection() as conn:
    cursor = conn.cursor()
    cursor.execute(
      "SELECT max_points, qr_encrypted_data FROM problems WHERE id = ?",
      (problem_id,)
    )
    row = cursor.fetchone()
    assert row["max_points"] == 9.0
    assert row["qr_encrypted_data"] == "manual-encrypted"

    cursor.execute(
      """
      SELECT max_points FROM problem_metadata
      WHERE session_id = ? AND problem_number = ?
      """,
      (session_id, 4)
    )
    metadata_row = cursor.fetchone()
    assert metadata_row is not None
    assert metadata_row["max_points"] == 9.0


def test_manual_qr_payload_rejects_question_number_mismatch(client):
  """Manual QR payload should reject JSON for the wrong problem number."""
  session_id = create_test_session(client, "Manual QR Mismatch")
  _, problem_id = seed_submission_with_problem(session_id, problem_number=2)

  response = client.post(
    f"/api/problems/{problem_id}/manual-qr",
    json={"payload_text": '{"q": 7, "pts": 8, "s": "wrong-problem"}'}
  )
  assert response.status_code == 400
  assert "does not match current problem number" in response.json()["detail"]


def test_qr_match_helper_requires_matching_question_number():
  """QR helper should only accept payloads for the expected problem number."""
  from grading_web_ui.web_api.services.qr_scanner import qr_matches_problem_number

  assert qr_matches_problem_number({"question_number": 2}, 2) is True
  assert qr_matches_problem_number({"question_number": "2"}, 2) is True
  assert qr_matches_problem_number({"question_number": 3}, 2) is False
  assert qr_matches_problem_number({}, 2) is False
  assert qr_matches_problem_number(None, 2) is False


def test_rescan_qr_rejects_mismatched_question_number(client, monkeypatch):
  """Single-problem QR re-scan should reject payloads for the wrong question."""
  from grading_web_ui.web_api.routes import problems as problems_routes
  from grading_web_ui.web_api.services import qr_scanner as qr_scanner_service

  session_id = create_test_session(client, "QR Rescan Mismatch")

  pdf_doc = fitz.open()
  pdf_doc.new_page(width=200, height=200)
  pdf_bytes = pdf_doc.tobytes()
  pdf_doc.close()

  _, problem_id = seed_submission_with_problem(
    session_id,
    problem_number=2,
    exam_pdf_data=base64.b64encode(pdf_bytes).decode("utf-8"),
    region_coords={
      "page_number": 0,
      "region_y_start": 0,
      "region_y_end": 100,
    },
    qr_encrypted_data=None,
    max_points=None,
  )

  class FakeQRScanner:
    available = True

    def __init__(self):
      pass

    def scan_qr_from_image(self, image_base64):
      return {
        "question_number": 3,
        "max_points": 8.0,
        "encrypted_data": "wrong-encrypted-data",
      }

  def fake_extract_image_from_document(*args, **kwargs):
    return ("fake-image", 100)

  monkeypatch.setattr(qr_scanner_service, "QRScanner", FakeQRScanner)
  monkeypatch.setattr(
    problems_routes._problem_service,
    "extract_image_from_document",
    fake_extract_image_from_document,
  )

  response = client.post(f"/api/problems/{problem_id}/rescan-qr")
  assert response.status_code == 400
  assert "question number 3 does not match problem number 2" in response.json()["detail"]

  with get_db_connection() as conn:
    cursor = conn.cursor()
    cursor.execute(
      "SELECT qr_encrypted_data, max_points FROM problems WHERE id = ?",
      (problem_id,),
    )
    row = cursor.fetchone()
    assert row["qr_encrypted_data"] is None
    assert row["max_points"] is None


def test_manual_qr_payload_accepts_zero_max_points(client):
  """Manual QR payload should accept max_points = 0."""
  session_id = create_test_session(client, "Manual QR Zero Max Points")
  _, problem_id = seed_submission_with_problem(session_id, problem_number=2)

  response = client.post(
    f"/api/problems/{problem_id}/manual-qr",
    json={"payload_text": '{"q": 2, "pts": 0, "s": "zero-points"}'}
  )
  assert response.status_code == 200
  assert response.json()["max_points"] == 0.0


def test_manual_qr_payload_rejects_max_points_above_hundred(client):
  """Manual QR payload should reject max_points above 100."""
  session_id = create_test_session(client, "Manual QR Invalid Max Points")
  _, problem_id = seed_submission_with_problem(session_id, problem_number=2)

  response = client.post(
    f"/api/problems/{problem_id}/manual-qr",
    json={"payload_text": '{"q": 2, "pts": 101, "s": "too-many"}'}
  )
  assert response.status_code == 400
  assert "between 0 and 100" in response.json()["detail"]


def test_subjective_settings_and_triage_flow(client, monkeypatch):
  """Subjective mode should support bucket edits and triage iteration."""
  from grading_web_ui.web_api.routes import problems as problems_routes

  monkeypatch.setattr(
    problems_routes,
    "get_problem_image_data",
    lambda problem, submission_repo=None: ""
  )

  session_id = create_test_session(client, "Subjective Flow")
  _, problem_id_a = seed_submission_with_problem(
    session_id, document_id=1, problem_number=3
  )
  _, problem_id_b = seed_submission_with_problem(
    session_id, document_id=2, problem_number=3
  )
  _, problem_id_c = seed_submission_with_problem(
    session_id, document_id=3, problem_number=3
  )

  update_response = client.put(
    f"/api/sessions/{session_id}/subjective-settings",
    json={
      "problem_number": 3,
      "grading_mode": "subjective",
      "buckets": [
        {"id": "perfect", "label": "Perfect"},
        {"id": "good", "label": "Good"},
      ]
    }
  )
  assert update_response.status_code == 200
  assert update_response.json()["grading_mode"] == "subjective"

  triage_response = client.post(
    f"/api/problems/{problem_id_a}/subjective-triage",
    json={"bucket_id": "perfect", "notes": "Strong work"}
  )
  assert triage_response.status_code == 200
  triage_payload = triage_response.json()
  assert triage_payload["status"] == "triaged"
  assert triage_payload["previous_bucket_id"] is None
  assert triage_payload["bucket_usage"]["perfect"] == 1
  assert triage_payload["triaged_count"] == 1

  next_response = client.get(f"/api/problems/{session_id}/3/next")
  assert next_response.status_code == 200
  next_payload = next_response.json()
  assert next_payload["grading_mode"] == "subjective"
  assert next_payload["id"] in {problem_id_b, problem_id_c}
  assert next_payload["id"] != problem_id_a

  previous_response = client.get(f"/api/problems/{session_id}/3/previous")
  assert previous_response.status_code == 200
  previous_payload = previous_response.json()
  assert previous_payload["id"] == problem_id_a
  assert previous_payload["subjective_bucket_id"] == "perfect"
  assert previous_payload["subjective_triaged"] is True

  # Removing a bucket that is actively used should fail
  invalid_update = client.put(
    f"/api/sessions/{session_id}/subjective-settings",
    json={
      "problem_number": 3,
      "grading_mode": "subjective",
      "buckets": [
        {"id": "good", "label": "Good"},
      ]
    }
  )
  assert invalid_update.status_code == 400
  assert "Cannot remove buckets with active triaged responses" in invalid_update.json()["detail"]

  # Adding buckets after triaging should work (bucket-count change support)
  valid_update = client.put(
    f"/api/sessions/{session_id}/subjective-settings",
    json={
      "problem_number": 3,
      "grading_mode": "subjective",
      "buckets": [
        {"id": "perfect", "label": "Perfect"},
        {"id": "excellent", "label": "Excellent"},
        {"id": "good", "label": "Good"},
      ]
    }
  )
  assert valid_update.status_code == 200
  updated_payload = valid_update.json()
  assert len(updated_payload["buckets"]) == 3


def test_subjective_triage_clear_returns_bucket_usage(client):
  """Clearing subjective triage should return updated bucket usage/counts."""
  session_id = create_test_session(client, "Subjective Clear Usage")
  _, problem_id = seed_submission_with_problem(
    session_id, document_id=1, problem_number=11
  )

  settings_response = client.put(
    f"/api/sessions/{session_id}/subjective-settings",
    json={
      "problem_number": 11,
      "grading_mode": "subjective",
      "buckets": [
        {"id": "good", "label": "Good"},
      ]
    }
  )
  assert settings_response.status_code == 200

  triage_response = client.post(
    f"/api/problems/{problem_id}/subjective-triage",
    json={"bucket_id": "good", "notes": "First pass"}
  )
  assert triage_response.status_code == 200
  assert triage_response.json()["bucket_usage"]["good"] == 1

  clear_response = client.delete(f"/api/problems/{problem_id}/subjective-triage")
  assert clear_response.status_code == 200
  payload = clear_response.json()
  assert payload["status"] == "cleared"
  assert payload["cleared_bucket_id"] == "good"
  assert payload["triaged_count"] == 0
  assert payload["bucket_usage"] == {}


def test_tag_mode_triage_and_finalize(client, monkeypatch):
  """Tag mode should support multi-tag triage and finalize by tag signature."""
  from grading_web_ui.web_api.routes import problems as problems_routes

  monkeypatch.setattr(
    problems_routes,
    "get_problem_image_data",
    lambda problem, submission_repo=None: ""
  )

  session_id = create_test_session(client, "Tag Mode Flow")
  _, problem_id_a = seed_submission_with_problem(
    session_id, document_id=1, problem_number=16, max_points=8.0
  )
  _, problem_id_b = seed_submission_with_problem(
    session_id, document_id=2, problem_number=16, max_points=8.0
  )

  update_response = client.put(
    f"/api/sessions/{session_id}/subjective-settings",
    json={
      "problem_number": 16,
      "grading_mode": "tag",
      "buckets": [
        {"id": "missing_x", "label": "Missing X"},
        {"id": "poorly_written", "label": "Poorly Written"},
      ]
    }
  )
  assert update_response.status_code == 200
  assert update_response.json()["grading_mode"] == "tag"

  triage_a = client.post(
    f"/api/problems/{problem_id_a}/subjective-triage",
    json={"tag_ids": ["poorly_written", "missing_x"], "notes": "Needs clarity"}
  )
  assert triage_a.status_code == 200
  triage_a_payload = triage_a.json()
  assert triage_a_payload["bucket_id"] == "missing_x|poorly_written"
  assert triage_a_payload["tag_ids"] == ["missing_x", "poorly_written"]

  triage_b = client.post(
    f"/api/problems/{problem_id_b}/subjective-triage",
    json={"tag_ids": ["missing_x"]}
  )
  assert triage_b.status_code == 200
  assert triage_b.json()["bucket_id"] == "missing_x"

  previous_response = client.get(f"/api/problems/{session_id}/16/previous")
  assert previous_response.status_code == 200
  previous_payload = previous_response.json()
  assert previous_payload["grading_mode"] == "tag"
  assert previous_payload["subjective_triaged"] is True

  finalize_response = client.post(
    f"/api/sessions/{session_id}/subjective-finalize",
    json={
      "problem_number": 16,
      "bucket_scores": [
        {"bucket_id": "missing_x", "score": 6.0},
        {"bucket_id": "missing_x|poorly_written", "score": 4.0},
      ]
    }
  )
  assert finalize_response.status_code == 200
  finalize_payload = finalize_response.json()
  assert finalize_payload["status"] == "finalized"
  assert finalize_payload["graded_count"] == 2

  with get_db_connection() as conn:
    cursor = conn.cursor()
    cursor.execute("""
      SELECT id, score, graded
      FROM problems
      WHERE session_id = ? AND problem_number = ?
      ORDER BY id
    """, (session_id, 16))
    rows = {row["id"]: dict(row) for row in cursor.fetchall()}
    assert rows[problem_id_a]["graded"] == 1
    assert rows[problem_id_a]["score"] == 4.0
    assert rows[problem_id_b]["graded"] == 1
    assert rows[problem_id_b]["score"] == 6.0


def test_next_problem_supports_exclude_problem_ids(client, monkeypatch):
  """Next-problem endpoint should skip IDs listed in exclude_problem_ids."""
  from grading_web_ui.web_api.routes import problems as problems_routes

  monkeypatch.setattr(
    problems_routes,
    "get_problem_image_data",
    lambda problem, submission_repo=None: ""
  )

  session_id = create_test_session(client, "Exclude IDs")
  _, problem_id_a = seed_submission_with_problem(
    session_id, document_id=1, problem_number=7
  )
  _, problem_id_b = seed_submission_with_problem(
    session_id, document_id=2, problem_number=7
  )
  _, problem_id_c = seed_submission_with_problem(
    session_id, document_id=3, problem_number=7
  )

  first_response = client.get(f"/api/problems/{session_id}/7/next")
  assert first_response.status_code == 200
  first_id = first_response.json()["id"]

  second_response = client.get(
    f"/api/problems/{session_id}/7/next?exclude_problem_ids={first_id}"
  )
  assert second_response.status_code == 200
  second_id = second_response.json()["id"]
  assert second_id != first_id

  third_response = client.get(
    f"/api/problems/{session_id}/7/next?exclude_problem_ids={first_id},{second_id}"
  )
  assert third_response.status_code == 200
  third_id = third_response.json()["id"]
  assert third_id in {problem_id_a, problem_id_b, problem_id_c}
  assert third_id not in {first_id, second_id}

  invalid_response = client.get(
    f"/api/problems/{session_id}/7/next?exclude_problem_ids=abc"
  )
  assert invalid_response.status_code == 400
  assert "exclude_problem_ids" in invalid_response.json()["detail"]


def test_decipher_default_uses_bifrost(client, monkeypatch):
  """Default decipher should use the Bifrost helper."""
  from grading_web_ui.web_api.routes import problems as problems_routes

  session_id = create_test_session(client, "Decipher Default")
  _, problem_id = seed_submission_with_problem(
    session_id, document_id=1, problem_number=8
  )

  monkeypatch.setattr(
    problems_routes,
    "get_problem_image_data",
    lambda problem, submission_repo=None: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"
  )

  class _FakeBifrost:
    @classmethod
    def query_ai(cls, *args, **kwargs):
      return ('{"is_blank": false, "is_effectively_blank": false, '
              '"is_relevant": true, "text": "transcribed text"}',
              {"model": "vision-route"})

  monkeypatch.setattr(problems_routes.ai_helper, "AI_Helper__Bifrost", _FakeBifrost)

  response = client.post(f"/api/problems/{problem_id}/decipher?model=default")
  assert response.status_code == 200
  payload = response.json()
  assert payload["transcription"] == "transcribed text"
  assert payload["is_blank"] is False
  assert payload["is_effectively_blank"] is False
  assert payload["is_relevant"] is True
  assert payload["model"] == "Bifrost (vision-route)"

  with get_db_connection() as conn:
    cached = conn.execute(
      "SELECT transcription, transcription_model, transcription_is_blank, "
      "transcription_is_effectively_blank, transcription_is_relevant "
      "FROM problems WHERE id = ?",
      (problem_id,)
    ).fetchone()
  assert cached["transcription"] == "transcribed text"
  assert cached["transcription_model"] == "Bifrost (vision-route)"
  assert cached["transcription_is_blank"] == 0
  assert cached["transcription_is_effectively_blank"] == 0
  assert cached["transcription_is_relevant"] == 1


def test_decipher_all_queues_uncached_responses_including_blanks(client, monkeypatch):
  """Batch analysis includes blank responses but leaves cached ones alone by default."""
  from grading_web_ui.web_api.routes import problems as problems_routes

  session_id = create_test_session(client, "Batch Decipher")
  _, queued_problem_id = seed_submission_with_problem(
    session_id, document_id=1, problem_number=8)
  _, cached_problem_id = seed_submission_with_problem(
    session_id, document_id=2, problem_number=8)
  _, blank_problem_id = seed_submission_with_problem(
    session_id, document_id=3, problem_number=8, is_blank=True)
  with get_db_connection() as conn:
    conn.execute(
      "UPDATE problems SET transcription = 'already cached' WHERE id = ?",
      (cached_problem_id,)
    )

  queued_calls = []
  monkeypatch.setattr(
    problems_routes,
    "_batch_decipher_handwriting",
    lambda job_id, problem_ids, model, user_id, overwrite: queued_calls.append(
      (job_id, problem_ids, model, user_id, overwrite))
  )

  response = client.post(
    f"/api/problems/session/{session_id}/8/decipher-all")

  assert response.status_code == 200
  assert response.json()["status"] == "queued"
  assert response.json()["queued"] == 2
  assert response.json()["job_id"]
  assert len(queued_calls) == 1
  assert queued_calls[0][1:3] == ([queued_problem_id, blank_problem_id], "default")
  assert queued_calls[0][4] is False


def test_subjective_finalize_applies_bucket_scores(client):
  """Finalizing subjective buckets should grade all triaged responses."""
  session_id = create_test_session(client, "Subjective Finalize")
  _, problem_id_a = seed_submission_with_problem(
    session_id, document_id=1, problem_number=4, max_points=8.0
  )
  _, problem_id_b = seed_submission_with_problem(
    session_id, document_id=2, problem_number=4, max_points=8.0
  )
  _, problem_id_c = seed_submission_with_problem(
    session_id, document_id=3, problem_number=4, max_points=8.0
  )

  mode_response = client.put(
    f"/api/sessions/{session_id}/subjective-settings",
    json={
      "problem_number": 4,
      "grading_mode": "subjective",
      "buckets": [
        {"id": "perfect", "label": "Perfect"},
        {"id": "good", "label": "Good"},
      ]
    }
  )
  assert mode_response.status_code == 200

  for problem_id, bucket_id in [
    (problem_id_a, "perfect"),
    (problem_id_b, "good"),
    (problem_id_c, "good"),
  ]:
    triage_response = client.post(
      f"/api/problems/{problem_id}/subjective-triage",
      json={"bucket_id": bucket_id}
    )
    assert triage_response.status_code == 200

  finalize_response = client.post(
    f"/api/sessions/{session_id}/subjective-finalize",
    json={
      "problem_number": 4,
      "bucket_scores": [
        {"bucket_id": "perfect", "score": 8.0, "feedback": "Excellent work"},
        {"bucket_id": "good", "score": 6.0, "feedback": "Mostly correct"},
      ]
    }
  )
  assert finalize_response.status_code == 200
  payload = finalize_response.json()
  assert payload["status"] == "finalized"
  assert payload["graded_count"] == 3
  assert payload["remaining_triaged"] == 0

  with get_db_connection() as conn:
    cursor = conn.cursor()
    cursor.execute("""
      SELECT id, graded, score, feedback
      FROM problems
      WHERE session_id = ? AND problem_number = ?
    """, (session_id, 4))
    rows = {row["id"]: dict(row) for row in cursor.fetchall()}

    assert rows[problem_id_a]["graded"] == 1
    assert rows[problem_id_a]["score"] == 8.0
    assert rows[problem_id_a]["feedback"] == "Excellent work"

    assert rows[problem_id_b]["graded"] == 1
    assert rows[problem_id_b]["score"] == 6.0
    assert rows[problem_id_b]["feedback"] == "Mostly correct"

    assert rows[problem_id_c]["graded"] == 1
    assert rows[problem_id_c]["score"] == 6.0
    assert rows[problem_id_c]["feedback"] == "Mostly correct"

    cursor.execute("""
      SELECT COUNT(*) AS count
      FROM subjective_triage
      WHERE session_id = ? AND problem_number = ?
    """, (session_id, 4))
    assert cursor.fetchone()["count"] == 3


def test_subjective_finalize_supports_dash_blank_score(client):
  """Subjective finalize should allow '-' to mark a bucket as manual blank."""
  session_id = create_test_session(client, "Subjective Finalize Dash Blank")
  _, problem_id_blank = seed_submission_with_problem(
    session_id, document_id=1, problem_number=14, max_points=8.0
  )
  _, problem_id_numeric = seed_submission_with_problem(
    session_id, document_id=2, problem_number=14, max_points=8.0
  )

  mode_response = client.put(
    f"/api/sessions/{session_id}/subjective-settings",
    json={
      "problem_number": 14,
      "grading_mode": "subjective",
      "buckets": [
        {"id": "blank", "label": "Blank"},
        {"id": "missing_little", "label": "Missing a little"},
      ]
    }
  )
  assert mode_response.status_code == 200

  triage_blank = client.post(
    f"/api/problems/{problem_id_blank}/subjective-triage",
    json={"bucket_id": "blank"}
  )
  assert triage_blank.status_code == 200
  triage_numeric = client.post(
    f"/api/problems/{problem_id_numeric}/subjective-triage",
    json={"bucket_id": "missing_little"}
  )
  assert triage_numeric.status_code == 200

  finalize_response = client.post(
    f"/api/sessions/{session_id}/subjective-finalize",
    json={
      "problem_number": 14,
      "bucket_scores": [
        {"bucket_id": "blank", "score": "-", "feedback": "No response provided."},
        {"bucket_id": "missing_little", "score": 5.0, "feedback": "Close, but incomplete."},
      ]
    }
  )
  assert finalize_response.status_code == 200
  payload = finalize_response.json()
  assert payload["status"] == "finalized"
  assert payload["graded_count"] == 2
  blank_updates = [u for u in payload["bucket_updates"] if u["bucket_id"] == "blank"]
  assert blank_updates
  assert blank_updates[0]["score"] == "-"
  assert blank_updates[0]["is_blank"] is True

  with get_db_connection() as conn:
    cursor = conn.cursor()
    cursor.execute("""
      SELECT id, graded, score, feedback, is_blank, blank_method
      FROM problems
      WHERE session_id = ? AND problem_number = ?
    """, (session_id, 14))
    rows = {row["id"]: dict(row) for row in cursor.fetchall()}

    assert rows[problem_id_blank]["graded"] == 1
    assert rows[problem_id_blank]["score"] == 0.0
    assert rows[problem_id_blank]["feedback"] == "No response provided."
    assert rows[problem_id_blank]["is_blank"] == 1
    assert rows[problem_id_blank]["blank_method"] == "manual"

    assert rows[problem_id_numeric]["graded"] == 1
    assert rows[problem_id_numeric]["score"] == 5.0
    assert rows[problem_id_numeric]["feedback"] == "Close, but incomplete."
    assert rows[problem_id_numeric]["is_blank"] in (0, None)


def test_grade_problem_applies_default_feedback_without_persisting_it(client):
  """Manual grading should store only response-specific feedback."""
  session_id = create_test_session(client, "General Feedback Grade")
  submission_id, problem_id = seed_submission_with_problem(
    session_id, document_id=1, problem_number=12, max_points=8.0
  )

  default_feedback_response = client.put(
    f"/api/sessions/{session_id}/default-feedback",
    params={
      "problem_number": 12,
      "default_feedback": "Show all intermediate steps and include units.",
      "threshold": 100.0,
    }
  )
  assert default_feedback_response.status_code == 200

  grade_response = client.post(
    f"/api/problems/{problem_id}/grade",
    json={
      "score": 6.0,
      "feedback": "Sign error in the second line.",
    }
  )
  assert grade_response.status_code == 200

  with get_db_connection() as conn:
    cursor = conn.cursor()
    cursor.execute("SELECT feedback FROM problems WHERE id = ?", (problem_id,))
    row = cursor.fetchone()
    assert row is not None
    assert row["feedback"] == "Sign error in the second line."

  preview_response = client.get(
    f"/api/finalize/{session_id}/submissions/{submission_id}/feedback-preview"
  )
  assert preview_response.status_code == 200
  assert "General feedback:" in preview_response.text
  assert "Show all intermediate steps and include units." in preview_response.text
  assert "Response-specific feedback:" in preview_response.text
  assert "Sign error in the second line." in preview_response.text


def test_default_feedback_accepts_json_body_with_image_markup(client):
  """Default feedback save should accept JSON payloads for embedded HTML/images."""
  session_id = create_test_session(client, "Default Feedback JSON Test")
  submission_id, _ = seed_submission_with_problem(
    session_id, document_id=1, problem_number=9, max_points=8.0
  )

  response = client.put(
    f"/api/sessions/{session_id}/default-feedback",
    json={
      "problem_number": 9,
      "default_feedback": '<p><img src="data:image/png;base64,AAA" alt="chart" /></p>',
      "threshold": 100.0,
    }
  )
  assert response.status_code == 200

  with get_db_connection() as conn:
    row = conn.execute(
      "SELECT default_feedback FROM problem_metadata WHERE session_id = ? AND problem_number = ?",
      (session_id, 9),
    ).fetchone()
    assert row is not None
    assert row["default_feedback"].startswith("<p><img src=\"data:image/png;base64,AAA\"")

  preview_response = client.get(
    f"/api/finalize/{session_id}/submissions/{submission_id}/feedback-preview"
  )
  assert preview_response.status_code == 200
  assert "data:image/png;base64,AAA" in preview_response.text


def test_subjective_finalize_applies_default_feedback_without_persisting_it(client):
  """Subjective finalize should store only bucket-specific feedback."""
  session_id = create_test_session(client, "General Feedback Subjective")
  submission_id_a, problem_id_a = seed_submission_with_problem(
    session_id, document_id=1, problem_number=13, max_points=8.0
  )
  _, problem_id_b = seed_submission_with_problem(
    session_id, document_id=2, problem_number=13, max_points=8.0
  )

  mode_response = client.put(
    f"/api/sessions/{session_id}/subjective-settings",
    json={
      "problem_number": 13,
      "grading_mode": "subjective",
      "buckets": [
        {"id": "good", "label": "Good"},
      ]
    }
  )
  assert mode_response.status_code == 200

  default_feedback_response = client.put(
    f"/api/sessions/{session_id}/default-feedback",
    params={
      "problem_number": 13,
      "default_feedback": "State assumptions clearly.",
      "threshold": 100.0,
    }
  )
  assert default_feedback_response.status_code == 200

  for problem_id in (problem_id_a, problem_id_b):
    triage_response = client.post(
      f"/api/problems/{problem_id}/subjective-triage",
      json={"bucket_id": "good"}
    )
    assert triage_response.status_code == 200

  finalize_response = client.post(
    f"/api/sessions/{session_id}/subjective-finalize",
    json={
      "problem_number": 13,
      "bucket_scores": [
        {"bucket_id": "good", "score": 6.0, "feedback": "Reasoning is mostly correct."},
      ]
    }
  )
  assert finalize_response.status_code == 200

  with get_db_connection() as conn:
    cursor = conn.cursor()
    cursor.execute("""
      SELECT id, feedback
      FROM problems
      WHERE session_id = ? AND problem_number = ?
      ORDER BY id
    """, (session_id, 13))
    rows = cursor.fetchall()
    assert len(rows) == 2
    for row in rows:
      assert row["feedback"] == "Reasoning is mostly correct."

  preview_response = client.get(
    f"/api/finalize/{session_id}/submissions/{submission_id_a}/feedback-preview"
  )
  assert preview_response.status_code == 200
  assert "General feedback:" in preview_response.text
  assert "State assumptions clearly." in preview_response.text
  assert "Response-specific feedback:" in preview_response.text
  assert "Reasoning is mostly correct." in preview_response.text


def test_subjective_finalize_appends_triage_notes_as_response_specific_feedback(client):
  """Per-response subjective notes should become student-facing specific feedback on finalize."""
  session_id = create_test_session(client, "Subjective Notes Feedback")
  submission_id_a, problem_id_a = seed_submission_with_problem(
    session_id, document_id=1, problem_number=17, max_points=8.0
  )
  _, problem_id_b = seed_submission_with_problem(
    session_id, document_id=2, problem_number=17, max_points=8.0
  )

  mode_response = client.put(
    f"/api/sessions/{session_id}/subjective-settings",
    json={
      "problem_number": 17,
      "grading_mode": "subjective",
      "buckets": [
        {"id": "good", "label": "Good"},
      ]
    }
  )
  assert mode_response.status_code == 200

  triage_a = client.post(
    f"/api/problems/{problem_id_a}/subjective-triage",
    json={"bucket_id": "good", "notes": "You justified the sign incorrectly."}
  )
  assert triage_a.status_code == 200

  triage_b = client.post(
    f"/api/problems/{problem_id_b}/subjective-triage",
    json={"bucket_id": "good"}
  )
  assert triage_b.status_code == 200

  finalize_response = client.post(
    f"/api/sessions/{session_id}/subjective-finalize",
    json={
      "problem_number": 17,
      "bucket_scores": [
        {"bucket_id": "good", "score": 6.0, "feedback": "Reasoning is mostly correct."},
      ]
    }
  )
  assert finalize_response.status_code == 200
  payload = finalize_response.json()
  assert payload["status"] == "finalized"
  bucket_updates = {update["bucket_id"]: update for update in payload["bucket_updates"]}
  assert bucket_updates["good"]["has_response_specific_notes"] is True

  with get_db_connection() as conn:
    cursor = conn.cursor()
    cursor.execute("""
      SELECT id, feedback
      FROM problems
      WHERE session_id = ? AND problem_number = ?
      ORDER BY id
    """, (session_id, 17))
    rows = {row["id"]: row["feedback"] for row in cursor.fetchall()}

    assert rows[problem_id_a] == (
      "Reasoning is mostly correct.\n\n"
      "You justified the sign incorrectly."
    )
    assert rows[problem_id_b] == "Reasoning is mostly correct."

  preview_response = client.get(
    f"/api/finalize/{session_id}/submissions/{submission_id_a}/feedback-preview"
  )
  assert preview_response.status_code == 200
  assert "Reasoning is mostly correct." in preview_response.text
  assert "You justified the sign incorrectly." in preview_response.text


def test_subjective_reopen_restores_triaged_state(client):
  """Reopen should clear finalized grades and return to triaged/ungraded."""
  session_id = create_test_session(client, "Subjective Reopen")
  _, problem_id_a = seed_submission_with_problem(
    session_id, document_id=1, problem_number=5, max_points=8.0
  )
  _, problem_id_b = seed_submission_with_problem(
    session_id, document_id=2, problem_number=5, max_points=8.0
  )

  mode_response = client.put(
    f"/api/sessions/{session_id}/subjective-settings",
    json={
      "problem_number": 5,
      "grading_mode": "subjective",
      "buckets": [
        {"id": "good", "label": "Good"},
      ]
    }
  )
  assert mode_response.status_code == 200

  for problem_id in [problem_id_a, problem_id_b]:
    triage_response = client.post(
      f"/api/problems/{problem_id}/subjective-triage",
      json={"bucket_id": "good"}
    )
    assert triage_response.status_code == 200

  finalize_response = client.post(
    f"/api/sessions/{session_id}/subjective-finalize",
    json={
      "problem_number": 5,
      "bucket_scores": [
        {"bucket_id": "good", "score": 6.0}
      ]
    }
  )
  assert finalize_response.status_code == 200

  reopen_response = client.post(
    f"/api/sessions/{session_id}/subjective-reopen",
    json={"problem_number": 5}
  )
  assert reopen_response.status_code == 200
  payload = reopen_response.json()
  assert payload["status"] == "reopened"
  assert payload["reopened_count"] == 2
  assert payload["triaged_count"] == 2
  assert payload["graded_count"] == 0

  with get_db_connection() as conn:
    cursor = conn.cursor()
    cursor.execute("""
      SELECT id, graded, score, feedback
      FROM problems
      WHERE session_id = ? AND problem_number = ?
      ORDER BY id
    """, (session_id, 5))
    rows = [dict(row) for row in cursor.fetchall()]
    assert len(rows) == 2
    for row in rows:
      assert row["graded"] == 0
      assert row["score"] is None
      assert row["feedback"] is None


def test_clear_grades_for_problem_only_resets_selected_problem(client):
  session_id = create_test_session(client, "Clear One Problem's Grades")
  _, target_problem_id = seed_submission_with_problem(
    session_id,
    document_id=1,
    problem_number=5,
    graded=True,
    score=7.0,
    feedback="Needs one more justification.",
    is_blank=True,
    blank_method="manual",
  )
  _, other_problem_id = seed_submission_with_problem(
    session_id,
    document_id=2,
    problem_number=6,
    graded=True,
    score=4.0,
    feedback="Other problem grade.",
  )
  with get_db_connection() as conn:
    conn.execute(
      "UPDATE problems SET ai_reasoning = ?, transcription = ? WHERE id = ?",
      ("Prior AI grade", "Saved handwriting", target_problem_id),
    )

  response = client.post(
    f"/api/sessions/{session_id}/problems/5/clear-grades"
  )

  assert response.status_code == 200
  assert response.json()["cleared_count"] == 1
  with get_db_connection() as conn:
    target = conn.execute(
      """SELECT graded, score, feedback, ai_reasoning, is_blank, blank_method,
                transcription
         FROM problems WHERE id = ?""",
      (target_problem_id,),
    ).fetchone()
    other = conn.execute(
      "SELECT graded, score, feedback FROM problems WHERE id = ?",
      (other_problem_id,),
    ).fetchone()

  assert dict(target) == {
    "graded": 0,
    "score": None,
    "feedback": None,
    "ai_reasoning": None,
    "is_blank": 0,
    "blank_method": None,
    "transcription": "Saved handwriting",
  }
  assert dict(other) == {
    "graded": 1,
    "score": 4.0,
    "feedback": "Other problem grade.",
  }


def test_subjective_previous_falls_back_to_last_graded_after_finalize(client, monkeypatch):
  """Subjective previous endpoint should return a graded response after finalize."""
  from grading_web_ui.web_api.routes import problems as problems_routes

  monkeypatch.setattr(
    problems_routes,
    "get_problem_image_data",
    lambda problem, submission_repo=None: ""
  )

  session_id = create_test_session(client, "Subjective Previous Fallback")
  _, problem_id_a = seed_submission_with_problem(
    session_id, document_id=1, problem_number=15, max_points=8.0
  )
  _, problem_id_b = seed_submission_with_problem(
    session_id, document_id=2, problem_number=15, max_points=8.0
  )

  mode_response = client.put(
    f"/api/sessions/{session_id}/subjective-settings",
    json={
      "problem_number": 15,
      "grading_mode": "subjective",
      "buckets": [
        {"id": "good", "label": "Good"},
      ]
    }
  )
  assert mode_response.status_code == 200

  for problem_id in [problem_id_a, problem_id_b]:
    triage_response = client.post(
      f"/api/problems/{problem_id}/subjective-triage",
      json={"bucket_id": "good"}
    )
    assert triage_response.status_code == 200

  finalize_response = client.post(
    f"/api/sessions/{session_id}/subjective-finalize",
    json={
      "problem_number": 15,
      "bucket_scores": [
        {"bucket_id": "good", "score": 6.0}
      ]
    }
  )
  assert finalize_response.status_code == 200

  previous_response = client.get(f"/api/problems/{session_id}/15/previous")
  assert previous_response.status_code == 200
  payload = previous_response.json()
  assert payload["id"] in {problem_id_a, problem_id_b}
  assert payload["graded"] is True
  assert payload["grading_mode"] == "subjective"
  assert payload["subjective_bucket_id"] == "good"


def test_subjective_bucket_navigation_endpoints(client, monkeypatch):
  """Bucket navigation should iterate triaged responses within a bucket."""
  from grading_web_ui.web_api.routes import problems as problems_routes

  monkeypatch.setattr(
    problems_routes,
    "get_problem_image_data",
    lambda problem, submission_repo=None: ""
  )

  session_id = create_test_session(client, "Subjective Bucket Nav")
  _, problem_id_a = seed_submission_with_problem(
    session_id, document_id=1, problem_number=6
  )
  _, problem_id_b = seed_submission_with_problem(
    session_id, document_id=2, problem_number=6
  )
  _, problem_id_c = seed_submission_with_problem(
    session_id, document_id=3, problem_number=6
  )

  mode_response = client.put(
    f"/api/sessions/{session_id}/subjective-settings",
    json={
      "problem_number": 6,
      "grading_mode": "subjective",
      "buckets": [
        {"id": "good", "label": "Good"},
        {"id": "poor_blank", "label": "Poor/Blank"},
      ]
    }
  )
  assert mode_response.status_code == 200

  for problem_id, bucket_id in [
    (problem_id_a, "good"),
    (problem_id_b, "good"),
    (problem_id_c, "poor_blank"),
  ]:
    triage_response = client.post(
      f"/api/problems/{problem_id}/subjective-triage",
      json={"bucket_id": bucket_id}
    )
    assert triage_response.status_code == 200

  first = client.get(f"/api/problems/{session_id}/6/bucket/good/next")
  assert first.status_code == 200
  first_id = first.json()["id"]
  assert first_id in {problem_id_a, problem_id_b}

  second = client.get(
    f"/api/problems/{session_id}/6/bucket/good/next?current_problem_id={first_id}"
  )
  assert second.status_code == 200
  second_id = second.json()["id"]
  assert second_id in {problem_id_a, problem_id_b}
  assert second_id != first_id

  previous = client.get(
    f"/api/problems/{session_id}/6/bucket/good/previous?current_problem_id={second_id}"
  )
  assert previous.status_code == 200
  assert previous.json()["id"] == first_id

  sample = client.get(f"/api/problems/{session_id}/6/bucket/good/sample")
  assert sample.status_code == 200
  assert sample.json()["id"] in {problem_id_a, problem_id_b}


def test_session_stats_blank_rate_counts_manual_blanks_only(client):
  """Stats blank metrics should use manual '-' marks, not AI/heuristic blank flags."""
  session_id = create_test_session(client, "Manual Blank Stats Test")

  # Manual blank entry (dash grading path equivalent)
  seed_submission_with_problem(session_id,
                               document_id=1,
                               graded=True,
                               score=0.0,
                               is_blank=True,
                               blank_method="manual",
                               blank_reasoning="Manually marked as blank by grader")

  # AI/estimated blank should NOT count toward manual blank-rate tracking.
  seed_submission_with_problem(session_id,
                               document_id=2,
                               graded=True,
                               score=0.0,
                               is_blank=True,
                               blank_method="ai",
                               blank_reasoning="Accepted as blank by AI autograder")

  # Heuristic ungraded blank should also be excluded from stats blank tracking.
  seed_submission_with_problem(session_id,
                               document_id=3,
                               graded=False,
                               score=None,
                               is_blank=True,
                               blank_method="heuristic",
                               blank_reasoning="No writing detected")

  # Non-blank graded example
  seed_submission_with_problem(session_id,
                               document_id=4,
                               graded=True,
                               score=4.0,
                               is_blank=False)

  response = client.get(f"/api/sessions/{session_id}/stats")
  assert response.status_code == 200
  payload = response.json()
  stats_row = next(ps for ps in payload["problem_stats"]
                   if ps["problem_number"] == 1)

  assert stats_row["num_total"] == 4
  assert stats_row["num_graded"] == 3
  assert stats_row["num_blank"] == 1
  assert stats_row["num_blank_ungraded"] == 0
  assert stats_row["pct_blank"] == pytest.approx((1 / 3) * 100, rel=1e-3)


def test_student_scores_include_submission_metadata(client):
  """Student score rows should expose submission metadata for stats-page actions."""
  session_id = create_test_session(client, "Student Score Actions Test")
  pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF"
  submission_id, _ = seed_submission_with_problem(
    session_id,
    student_name="Ada Lovelace",
    original_filename="ada_exam.pdf",
    exam_pdf_data=base64.b64encode(pdf_bytes).decode("utf-8"),
    graded=True,
    score=5.0,
    max_points=6.0,
  )

  response = client.get(f"/api/sessions/{session_id}/student-scores")
  assert response.status_code == 200

  payload = response.json()
  assert payload["students"] == [{
    "submission_id": submission_id,
    "document_id": 1,
    "approximate_name": None,
    "display_name": "Ada Lovelace",
    "student_name": "Ada Lovelace",
    "canvas_user_id": None,
    "section": None,
    "original_filename": "ada_exam.pdf",
    "has_exam_pdf": True,
    "total_problems": 1,
    "graded_problems": 1,
    "total_score": 5.0,
    "total_max_points": 6.0,
    "graded_max_points": 6.0,
    "effective_percentage": 83.33,
    "is_complete": True,
  }]


def test_student_scores_report_graded_max_and_effective_percentage(client):
  """Effective % should only count problems graded so far."""
  from grading_web_ui.web_api.domain.problem import Problem

  session_id = create_test_session(client, "Effective Percentage Test")
  submission_id, _ = seed_submission_with_problem(
    session_id, problem_number=1, graded=True, score=6.0, max_points=8.0)
  # Graded, but max_points missing on the row: fall back to problem metadata.
  ProblemMetadataRepository().upsert_max_points(session_id, 2, 4.0)
  # Ungraded problem must not count toward the graded max.
  with with_transaction() as repos:
    repos.problems.create(Problem(
      id=0, session_id=session_id, submission_id=submission_id,
      problem_number=2, graded=True, score=4.0, max_points=None))
    repos.problems.create(Problem(
      id=0, session_id=session_id, submission_id=submission_id,
      problem_number=3, graded=False, score=None, max_points=10.0))
  seed_submission_with_problem(
    session_id, document_id=2, student_name="Ungraded Student",
    problem_number=1, graded=False, max_points=8.0)

  response = client.get(f"/api/sessions/{session_id}/student-scores")
  assert response.status_code == 200
  by_name = {s["student_name"]: s for s in response.json()["students"]}

  graded = by_name["Student One"]
  assert graded["total_score"] == 10.0
  assert graded["graded_max_points"] == 12.0
  assert graded["effective_percentage"] == 83.33

  ungraded = by_name["Ungraded Student"]
  assert ungraded["graded_max_points"] == 0
  assert ungraded["effective_percentage"] is None


def test_get_submission_exam_pdf_returns_inline_pdf(client):
  """Full-exam preview endpoint should stream the stored PDF inline."""
  session_id = create_test_session(client, "Exam PDF Preview Test")
  pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF"
  submission_id, _ = seed_submission_with_problem(
    session_id,
    student_name="Grace Hopper",
    original_filename="grace_exam.pdf",
    exam_pdf_data=base64.b64encode(pdf_bytes).decode("utf-8"),
  )

  response = client.get(
    f"/api/sessions/{session_id}/submissions/{submission_id}/exam-pdf")

  assert response.status_code == 200
  assert response.headers["content-type"].startswith("application/pdf")
  assert response.headers["content-disposition"] == (
    'inline; filename="grace_exam.pdf"')
  assert response.content == pdf_bytes


def test_delete_submission_removes_exam_and_refreshes_session_counts(client):
  """Deleting one submission should remove its problems and decrement session counts."""
  session_id = create_test_session(client, "Delete Submission Test")
  deleted_submission_id, _ = seed_submission_with_problem(
    session_id,
    document_id=1,
    student_name="Delete Me",
    graded=True,
    score=3.0,
  )
  kept_submission_id, _ = seed_submission_with_problem(
    session_id,
    document_id=2,
    student_name="Keep Me",
    graded=False,
    score=None,
  )

  session_repo = SessionRepository()
  session = session_repo.get_by_id(session_id)
  assert session is not None
  session.total_exams = 2
  session.processed_exams = 2
  session.matched_exams = 0
  session_repo.update(session)

  delete_response = client.delete(
    f"/api/sessions/{session_id}/submissions/{deleted_submission_id}")
  assert delete_response.status_code == 200
  assert delete_response.json()["status"] == "deleted"

  scores_response = client.get(f"/api/sessions/{session_id}/student-scores")
  assert scores_response.status_code == 200
  assert scores_response.json()["students"] == [{
    "submission_id": kept_submission_id,
    "document_id": 2,
    "approximate_name": None,
    "display_name": "Keep Me",
    "student_name": "Keep Me",
    "canvas_user_id": None,
    "section": None,
    "original_filename": None,
    "has_exam_pdf": False,
    "total_problems": 1,
    "graded_problems": 0,
    "total_score": 0,
    "total_max_points": 0,
    "graded_max_points": 0,
    "effective_percentage": None,
    "is_complete": False,
  }]

  stats_response = client.get(f"/api/sessions/{session_id}/stats")
  assert stats_response.status_code == 200
  stats_payload = stats_response.json()
  assert stats_payload["total_submissions"] == 1
  assert stats_payload["total_problems"] == 1
  assert stats_payload["problems_graded"] == 0

  session_response = client.get(f"/api/sessions/{session_id}")
  assert session_response.status_code == 200
  session_payload = session_response.json()
  assert session_payload["total_exams"] == 1
  assert session_payload["processed_exams"] == 1
  assert session_payload["matched_exams"] == 0

  with get_db_connection() as conn:
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) AS count FROM submissions WHERE id = ?",
                   (deleted_submission_id, ))
    assert cursor.fetchone()["count"] == 0
    cursor.execute("SELECT COUNT(*) AS count FROM problems WHERE submission_id = ?",
                   (deleted_submission_id, ))
    assert cursor.fetchone()["count"] == 0


def test_section_filtered_statistics_only_include_matching_students(client):
  """Stats endpoints should filter to one Canvas section when requested."""
  session_id = create_test_session(client, "Section Filter Stats Test")
  SessionRepository().update_metadata(
    session_id,
    {
      "cached_canvas_students": [
        {"user_id": 101, "name": "Section One Student", "section": "01"},
        {"user_id": 202, "name": "Section Two Student", "section": "02"},
      ]
    },
  )

  section_one_submission_id, _ = seed_submission_with_problem(
    session_id,
    document_id=1,
    student_name="Section One Student",
    canvas_user_id=101,
    graded=True,
    score=5.0,
    max_points=10.0,
  )
  seed_submission_with_problem(
    session_id,
    document_id=2,
    student_name="Section Two Student",
    canvas_user_id=202,
    graded=True,
    score=3.0,
    max_points=10.0,
  )

  stats_response = client.get(f"/api/sessions/{session_id}/stats?section=01")
  assert stats_response.status_code == 200
  stats_payload = stats_response.json()
  assert stats_payload["total_submissions"] == 1
  assert stats_payload["total_problems"] == 1
  assert stats_payload["problems_graded"] == 1
  assert len(stats_payload["problem_stats"]) == 1
  assert stats_payload["problem_stats"][0]["avg_score"] == 5.0
  assert stats_payload["problem_stats"][0]["num_total"] == 1

  scores_response = client.get(f"/api/sessions/{session_id}/student-scores?section=01")
  assert scores_response.status_code == 200
  scores_payload = scores_response.json()
  assert scores_payload["available_sections"] == ["01", "02"]
  assert scores_payload["students"] == [{
    "submission_id": section_one_submission_id,
    "document_id": 1,
    "approximate_name": None,
    "display_name": "Section One Student",
    "student_name": "Section One Student",
    "canvas_user_id": 101,
    "section": "01",
    "original_filename": None,
    "has_exam_pdf": False,
    "total_problems": 1,
    "graded_problems": 1,
    "total_score": 5.0,
    "total_max_points": 10.0,
    "graded_max_points": 10.0,
    "effective_percentage": 50.0,
    "is_complete": True,
  }]


def test_section_filtered_statistics_can_load_sections_from_canvas(
    client, monkeypatch):
  """Stats endpoints should be able to discover sections on demand from Canvas."""
  from grading_web_ui.web_api.routes import sessions as sessions_routes

  session_id = create_test_session(client, "Section Fallback Stats Test")

  class FakeStudent:

    def __init__(self, user_id, name):
      self.user_id = user_id
      self.name = name

  class FakeAssignment:

    def get_students(self, include_names=True):
      return [
        FakeStudent(101, "Section One Student"),
        FakeStudent(202, "Section Two Student"),
      ]

  class FakeSection:

    def __init__(self, section_id, name):
      self.id = section_id
      self.name = name

  class FakeEnrollment:

    def __init__(self, user_id, course_section_id):
      self.user_id = user_id
      self.course_section_id = course_section_id

  class FakeCourse:

    def get_assignment(self, assignment_id):
      return FakeAssignment()

    def get_sections(self):
      return [FakeSection(11, "01"), FakeSection(12, "02")]

    def get_enrollments(self, **kwargs):
      return [
        FakeEnrollment(101, 11),
        FakeEnrollment(202, 12),
      ]

  class FakeCanvasInterface:

    def __init__(self, prod=False, privacy_mode="none"):
      pass

    def get_course(self, course_id):
      return FakeCourse()

  monkeypatch.setattr(sessions_routes, "CanvasInterface", FakeCanvasInterface)

  seed_submission_with_problem(
    session_id,
    document_id=1,
    student_name="Section One Student",
    canvas_user_id=101,
    graded=True,
    score=5.0,
    max_points=10.0,
  )
  seed_submission_with_problem(
    session_id,
    document_id=2,
    student_name="Section Two Student",
    canvas_user_id=202,
    graded=True,
    score=3.0,
    max_points=10.0,
  )

  stats_response = client.get(f"/api/sessions/{session_id}/stats?section=01")
  assert stats_response.status_code == 200
  stats_payload = stats_response.json()
  assert stats_payload["total_submissions"] == 1
  assert stats_payload["total_problems"] == 1
  assert stats_payload["problem_stats"][0]["avg_score"] == 5.0

  scores_response = client.get(f"/api/sessions/{session_id}/student-scores?section=01")
  assert scores_response.status_code == 200
  scores_payload = scores_response.json()
  assert scores_payload["available_sections"] == ["01", "02"]
  assert scores_payload["students"][0]["section"] == "01"


def test_delete_submission_prunes_upload_metadata_and_source_file(client, tmp_path):
  """Deleting a submission should remove its upload metadata and backing file."""
  session_id = create_test_session(client, "Delete Submission Metadata Test")
  pdf_path = tmp_path / "blank_exam.pdf"
  pdf_path.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF")

  session_repo = SessionRepository()
  session_repo.update_metadata(session_id, {
    "temp_dir": str(tmp_path),
    "file_paths": [str(pdf_path)],
    "file_metadata": {
      str(pdf_path): {
        "hash": "blank-hash",
        "original_filename": "blank_exam.pdf"
      }
    }
  })

  deleted_submission_id, _ = seed_submission_with_problem(
    session_id,
    document_id=1,
    student_name="Blank Exam",
    file_hash="blank-hash",
    original_filename="blank_exam.pdf",
    graded=False,
    score=None,
  )

  response = client.delete(
    f"/api/sessions/{session_id}/submissions/{deleted_submission_id}")
  assert response.status_code == 200

  metadata = session_repo.get_metadata(session_id)
  assert metadata is not None
  assert metadata.get("file_paths") == []
  assert metadata.get("file_metadata") == {}
  assert not pdf_path.exists()


def test_set_encryption_key_uses_runtime_store_not_env(client):
  """Setting runtime encryption key should not mutate QUIZ_ENCRYPTION_KEY env var."""
  from grading_web_ui.web_api.services.quiz_encryption import (
    get_runtime_encryption_key,
    clear_runtime_encryption_key,
  )

  original_env = os.environ.get("QUIZ_ENCRYPTION_KEY")
  os.environ.pop("QUIZ_ENCRYPTION_KEY", None)
  clear_runtime_encryption_key()
  try:
    response = client.post("/api/sessions/encryption-key/set",
                           params={"encryption_key": "runtime-key-123"})
    assert response.status_code == 200
    assert get_runtime_encryption_key() == b"runtime-key-123"
    assert os.environ.get("QUIZ_ENCRYPTION_KEY") is None
  finally:
    clear_runtime_encryption_key()
    if original_env is not None:
      os.environ["QUIZ_ENCRYPTION_KEY"] = original_env


def test_encryption_key_test_endpoint_handles_invalid_payload(client):
  """Key test endpoint should return failure payload for invalid data, not import errors."""
  response = client.post("/api/sessions/encryption-key/test",
                         params={
                           "encrypted_data": "not-valid",
                           "encryption_key": "runtime-key-123"
                         })
  assert response.status_code == 200
  assert response.json().get("status") == "failed"


def test_session_export_includes_stats_metadata_and_tags(client):
  """Session export should include problem_stats, problem_metadata, and feedback_tags."""
  session_id = create_test_session(client, "Export Coverage Test")
  seed_submission_with_problem(session_id,
                               file_hash="hash-export-1",
                               graded=True,
                               score=4.0,
                               feedback="nice work")

  ProblemStatsRepository().bulk_insert_for_session(
    session_id,
    [{
      "problem_number": 1,
      "avg_score": 4.0,
      "min_score": 4.0,
      "max_score": 4.0,
      "num_graded": 1,
      "num_total": 1,
    }],
  )
  ProblemMetadataRepository().bulk_insert_for_session(
    session_id,
    [{
      "problem_number": 1,
      "max_points": 5.0,
      "default_feedback": "default comment",
      "default_feedback_threshold": 90.0,
    }],
  )
  FeedbackTagRepository().bulk_insert_for_session(
    session_id,
    [{
      "problem_number": 1,
      "short_name": "tag-a",
      "comment_text": "comment a",
      "use_count": 2,
    }],
  )

  export_response = client.get(f"/api/sessions/{session_id}/export")
  assert export_response.status_code == 200
  payload = export_response.json()
  assert payload["session"]["id"] == session_id
  assert len(payload["problem_stats"]) == 1
  assert payload["problem_stats"][0]["problem_number"] == 1
  assert len(payload["problem_metadata"]) == 1
  assert payload["problem_metadata"][0]["problem_number"] == 1
  assert len(payload["feedback_tags"]) == 1
  assert payload["feedback_tags"][0]["short_name"] == "tag-a"


def test_session_compare_export_csv_contains_rows(client):
  """Comparison export should return CSV rows for matching file_hash/problem pairs."""
  session_one_id = create_test_session(client, "Compare One")
  session_two_id = create_test_session(client, "Compare Two")
  seed_submission_with_problem(session_one_id,
                               file_hash="shared-hash-1",
                               graded=True,
                               score=3.0,
                               feedback="ok")
  seed_submission_with_problem(session_two_id,
                               file_hash="shared-hash-1",
                               graded=True,
                               score=4.0,
                               feedback="better")

  response = client.post("/api/sessions/compare-export",
                         json={
                           "session_ids": [session_one_id, session_two_id]
                         })
  assert response.status_code == 200

  rows = list(csv.reader(io.StringIO(response.text)))
  assert len(rows) >= 3
  assert rows[0][0] == "file_hash"
  assert rows[2][0] == "shared-hash-1"
  assert rows[2][1] == "1"


def test_finalize_rejects_when_finalize_lock_active(client):
  """Finalize endpoint should reject duplicate finalize runs for the same session."""
  session_response = client.post("/api/sessions",
                                 json={
                                   "course_id": 12345,
                                   "assignment_id": 67890,
                                   "assignment_name": "Finalize Lock Test"
                                 })
  assert session_response.status_code == 200
  session_id = session_response.json()["id"]

  assert workflow_locks.acquire("finalize", session_id) is True
  try:
    response = client.post(f"/api/finalize/{session_id}/finalize")
    assert response.status_code == 409
    assert "already running" in response.json()["detail"].lower()
  finally:
    workflow_locks.release("finalize", session_id)


def test_finalize_rejects_when_autograde_lock_active(client):
  """Finalize endpoint should reject when autograding lock is active."""
  session_id = create_test_session(client, "Finalize vs Autograde Lock Test")
  seed_submission_with_problem(session_id,
                               student_name="Student Lock",
                               canvas_user_id=9010,
                               graded=True,
                               score=4.0)

  assert workflow_locks.acquire("autograde", session_id) is True
  try:
    response = client.post(f"/api/finalize/{session_id}/finalize")
    assert response.status_code == 409
    assert "autograding is in progress" in response.json()["detail"].lower()
  finally:
    workflow_locks.release("autograde", session_id)


def test_autograde_all_rejects_when_finalize_lock_active(client):
  """Autograde endpoint should reject while finalization lock is active for session."""
  session_id = create_test_session(client, "Autograde Lock Test")
  seed_submission_with_problem(session_id,
                               student_name="Student Lock",
                               file_hash="lock-hash",
                               graded=False)

  assert workflow_locks.acquire("finalize", session_id) is True
  try:
    response = client.post(f"/api/ai-grader/{session_id}/autograde-all",
                           json={
                             "mode": "image-only",
                             "settings": {
                               "batch_size": "small",
                               "image_quality": "medium",
                               "include_answer": False,
                               "include_default_feedback": False,
                               "auto_accept": False,
                               "dry_run": True
                             }
                           })
    assert response.status_code == 409
    assert "finalization is in progress" in response.json()["detail"].lower()
  finally:
    workflow_locks.release("finalize", session_id)


def test_finalize_concurrent_requests_allow_only_one_start(client, monkeypatch):
  """Concurrent finalize starts should allow one start and reject the overlap."""
  from grading_web_ui.web_api.routes import finalize as finalize_routes

  session_id = create_test_session(client, "Finalize Concurrency Test")
  seed_submission_with_problem(session_id,
                               student_name="Student Concurrent",
                               canvas_user_id=9002,
                               graded=True,
                               score=5.0)

  async def slow_fake_run_finalization(target_session_id: int, stream_id: str,
                                       options=None):
    await asyncio.sleep(0.25)
    workflow_locks.release("finalize", target_session_id)

  monkeypatch.setattr(finalize_routes, "run_finalization",
                      slow_fake_run_finalization)

  def start_finalize() -> int:
    return client.post(f"/api/finalize/{session_id}/finalize").status_code

  with ThreadPoolExecutor(max_workers=2) as executor:
    statuses = list(executor.map(lambda _: start_finalize(), range(2)))

  assert sorted(statuses) == [200, 409]


def test_autograde_all_concurrent_requests_allow_only_one_start(client,
                                                                 monkeypatch):
  """Concurrent autograde-all starts should allow one start and reject overlap."""
  from grading_web_ui.web_api.routes import ai_grader as ai_routes

  session_id = create_test_session(client, "Autograde-All Concurrency Test")
  for doc_id in range(1, 4):
    seed_submission_with_problem(session_id,
                                 document_id=doc_id,
                                 student_name=f"Student Auto {doc_id}",
                                 file_hash=f"autograde-concurrency-{doc_id}",
                                 problem_number=doc_id,
                                 graded=False)

  async def slow_fake_run_autograding_all(target_session_id: int,
                                          problem_numbers: list,
                                          totals_by_problem: dict,
                                          settings: dict,
                                          stream_id: str, user_id: int):
    await asyncio.sleep(0.25)
    workflow_locks.release("autograde", target_session_id)

  monkeypatch.setattr(ai_routes, "run_autograding_all",
                      slow_fake_run_autograding_all)

  payload = {
    "mode": "image-only",
    "settings": {
      "batch_size": "small",
      "image_quality": "medium",
      "include_answer": False,
      "include_default_feedback": False,
      "auto_accept": False,
      "dry_run": True
    }
  }

  def start_autograde_all() -> int:
    return client.post(f"/api/ai-grader/{session_id}/autograde-all",
                       json=payload).status_code

  with ThreadPoolExecutor(max_workers=2) as executor:
    statuses = list(executor.map(lambda _: start_autograde_all(), range(2)))

  assert sorted(statuses) == [200, 409]


def test_concurrent_grade_submissions_do_not_fail_with_db_locked(client):
  """Concurrent grading requests should not fail with SQLite lock errors."""
  session_id = create_test_session(client, "Concurrent Grading Lock Test")
  problem_ids = []

  for doc_id in range(1, 9):
    _, problem_id = seed_submission_with_problem(session_id,
                                                 document_id=doc_id,
                                                 student_name=f"Student {doc_id}",
                                                 file_hash=f"grade-lock-{doc_id}",
                                                 graded=False,
                                                 problem_number=1)
    problem_ids.append(problem_id)

  def submit_grade(problem_id: int) -> tuple[int, str]:
    response = client.post(f"/api/problems/{problem_id}/grade",
                           json={
                             "score": 1.0,
                             "feedback": "ok"
                           })
    body = response.text if hasattr(response, "text") else ""
    return response.status_code, body

  with ThreadPoolExecutor(max_workers=6) as executor:
    results = list(executor.map(submit_grade, problem_ids))

  statuses = [status for status, _ in results]
  bodies = [body.lower() for _, body in results]

  assert all(status == 200 for status in statuses)
  assert all("database is locked" not in body for body in bodies)


def test_finalize_lifecycle_starts_and_completes_with_background_task(client,
                                                                      monkeypatch):
  """Finalize endpoint should start and background task should drive status completion."""
  from grading_web_ui.web_api.routes import finalize as finalize_routes
  from grading_web_ui.web_api.repositories.session_repository import SessionRepository
  from grading_web_ui.web_api.domain.common import SessionStatus as DomainSessionStatus

  session_id = create_test_session(client, "Finalize Lifecycle Test")
  seed_submission_with_problem(session_id,
                               student_name="Student Final",
                               canvas_user_id=9001,
                               graded=True,
                               score=4.0)

  async def fake_run_finalization(target_session_id: int, stream_id: str,
                                  options=None):
    repo = SessionRepository()
    repo.update_status(target_session_id, DomainSessionStatus.FINALIZED,
                       "Finalized in test")
    workflow_locks.release("finalize", target_session_id)

  monkeypatch.setattr(finalize_routes, "run_finalization", fake_run_finalization)

  response = client.post(f"/api/finalize/{session_id}/finalize")
  assert response.status_code == 200
  assert response.json()["status"] == "started"

  status_response = client.get(f"/api/finalize/{session_id}/finalization-status")
  assert status_response.status_code == 200
  assert status_response.json()["status"] in ("finalizing", "finalized")

  # In TestClient, background tasks should complete by response return.
  final_status = client.get(
    f"/api/finalize/{session_id}/finalization-status").json()["status"]
  assert final_status == "finalized"
  assert workflow_locks.is_active("finalize", session_id) is False


def test_finalize_accepts_options_payload(client, monkeypatch):
  """Finalize endpoint should forward finalize options to background worker."""
  from grading_web_ui.web_api.routes import finalize as finalize_routes

  session_id = create_test_session(client, "Finalize Options Test")
  submission_id, _ = seed_submission_with_problem(session_id,
                                                  student_name="Student Options",
                                                  canvas_user_id=9003,
                                                  graded=True,
                                                  score=4.0)
  captured = {}

  async def fake_run_finalization(target_session_id: int, stream_id: str,
                                  options=None):
    captured["session_id"] = target_session_id
    captured["stream_id"] = stream_id
    captured["keep_previous_best"] = options.keep_previous_best
    captured["clobber_feedback"] = options.clobber_feedback
    captured["suppress_feedback"] = options.suppress_feedback
    captured["submission_ids"] = options.submission_ids
    workflow_locks.release("finalize", target_session_id)

  monkeypatch.setattr(finalize_routes, "run_finalization", fake_run_finalization)

  response = client.post(f"/api/finalize/{session_id}/finalize",
                         json={
                           "keep_previous_best": False,
                           "clobber_feedback": True,
                           "suppress_feedback": True,
                           "submission_ids": [submission_id],
                         })

  assert response.status_code == 200
  assert captured == {
    "session_id": session_id,
    "stream_id": f"finalize_{session_id}",
    "keep_previous_best": False,
    "clobber_feedback": True,
    "suppress_feedback": True,
    "submission_ids": [submission_id],
  }
  assert workflow_locks.is_active("finalize", session_id) is False


def test_finalize_feedback_preview_returns_html(client):
  """Finalize preview endpoint should render HTML feedback for a submission."""
  session_id = create_test_session(client, "Finalize Preview Test")
  submission_id, _ = seed_submission_with_problem(session_id,
                                                  student_name="Student Preview",
                                                  canvas_user_id=9004,
                                                  graded=True,
                                                  score=4.0,
                                                  feedback="Nice work.",
                                                  max_points=5.0)

  response = client.get(
    f"/api/finalize/{session_id}/submissions/{submission_id}/feedback-preview")

  assert response.status_code == 200
  assert response.headers["content-type"].startswith("text/html")
  assert "Student Preview" not in response.text
  assert "Finalize Preview Test" in response.text
  assert "Nice work." in response.text


def test_export_blank_feedback_example_uses_default_feedback(client):
  """The feedback example contains ideal scores, not a student's feedback."""
  session_id = create_test_session(client, "Feedback Example Test")
  pdf = fitz.open()
  page = pdf.new_page()
  page.insert_text((72, 72), "Problem 1")
  pdf_data = base64.b64encode(pdf.tobytes()).decode("ascii")
  pdf.close()
  seed_submission_with_problem(
    session_id,
    student_name="Student Whose Work Must Not Be Included",
    exam_pdf_data=pdf_data,
    graded=True,
    score=1.0,
    feedback="Student-specific feedback must not be exported.",
    max_points=5.0,
    region_coords={
      "page_number": 0,
      "region_y_start": 0,
      "region_y_end": 120,
    },
  )
  default_response = client.put(
    f"/api/sessions/{session_id}/default-feedback",
    json={
      "problem_number": 1,
      "default_feedback": "Review the worked solution.",
      "default_feedback_threshold": 100.0,
    },
  )
  assert default_response.status_code == 200
  ProblemMetadataRepository().upsert_question_text(
    session_id, 1, "What is the value of x?")

  response = client.get(f"/api/finalize/{session_id}/blank-feedback-example")

  assert response.status_code == 200
  assert response.headers["content-type"].startswith("text/html")
  assert "attachment; filename=\"feedback-example-session-" in response.headers[
    "content-disposition"]
  assert "Feedback Example Test" in response.text
  assert "Total Score: 5.00 / 5.00" in response.text
  assert "What is the value of x?" in response.text
  assert "Review the worked solution." in response.text
  assert "Student-specific feedback must not be exported." not in response.text
  assert "Student Whose Work Must Not Be Included" not in response.text


def test_export_blank_feedback_example_requires_processed_exam(client):
  session_id = create_test_session(client)

  response = client.get(f"/api/finalize/{session_id}/blank-feedback-example")

  assert response.status_code == 400
  assert "processed exam" in response.json()["detail"]


def test_autograde_image_lifecycle_starts_job(client, monkeypatch):
  """Autograde image endpoint should start a background job when setup is valid."""
  from grading_web_ui.web_api.routes import ai_grader as ai_routes

  session_id = create_test_session(client, "Autograde Lifecycle Test")
  seed_submission_with_problem(session_id,
                               student_name="Student Auto",
                               file_hash="autograde-hash",
                               graded=False)

  async def fake_run_autograding_image(target_session_id: int, problem_number: int,
                                       settings: dict, stream_id: str,
                                       user_id: int):
    workflow_locks.release("autograde", target_session_id)

  monkeypatch.setattr(ai_routes, "run_autograding_image",
                      fake_run_autograding_image)

  response = client.post(f"/api/ai-grader/{session_id}/autograde",
                         json={
                           "mode": "image-only",
                           "problem_number": 1,
                           "settings": {
                             "batch_size": "small",
                             "image_quality": "medium",
                             "include_answer": False,
                             "include_default_feedback": False,
                             "auto_accept": False,
                             "dry_run": True
                           }
                         })
  assert response.status_code == 200
  assert response.json()["status"] == "started"
  assert workflow_locks.is_active("autograde", session_id) is False


def test_autograde_all_lifecycle_starts_job(client, monkeypatch):
  """Autograde-all endpoint should start a background job for valid sessions."""
  from grading_web_ui.web_api.routes import ai_grader as ai_routes

  session_id = create_test_session(client, "Autograde-All Lifecycle Test")
  seed_submission_with_problem(session_id,
                               student_name="Student Auto 1",
                               file_hash="autograde-all-hash-1",
                               problem_number=1,
                               graded=False)
  seed_submission_with_problem(session_id,
                               document_id=2,
                               student_name="Student Auto 2",
                               file_hash="autograde-all-hash-2",
                               problem_number=2,
                               graded=False)

  async def fake_run_autograding_all(target_session_id: int, problem_numbers: list,
                                     totals_by_problem: dict, settings: dict,
                                     stream_id: str, user_id: int):
    workflow_locks.release("autograde", target_session_id)

  monkeypatch.setattr(ai_routes, "run_autograding_all",
                      fake_run_autograding_all)

  response = client.post(f"/api/ai-grader/{session_id}/autograde-all",
                         json={
                           "mode": "image-only",
                           "settings": {
                             "batch_size": "small",
                             "image_quality": "medium",
                             "include_answer": False,
                             "include_default_feedback": False,
                             "auto_accept": False,
                             "dry_run": True
                           }
                         })
  assert response.status_code == 200
  assert response.json()["status"] == "started"
  assert workflow_locks.is_active("autograde", session_id) is False


def test_run_autograding_image_releases_lock_on_failure(monkeypatch):
  """AI autograde worker should release workflow lock and emit error event on exceptions."""
  from grading_web_ui.web_api.routes import ai_grader as ai_routes

  session_id = 9898
  assert workflow_locks.acquire("autograde", session_id) is True
  captured_events = []

  class FailingAIGrader:

    def autograde_problem_image_only(self, *args, **kwargs):
      raise RuntimeError("forced test failure")

  async def capture_event(stream_id: str, event_type: str, data: dict):
    captured_events.append((stream_id, event_type, data))

  monkeypatch.setattr(ai_routes, "AIGraderService",
                      lambda user_id: FailingAIGrader())
  monkeypatch.setattr(ai_routes.sse, "send_event", capture_event)

  asyncio.run(
    ai_routes.run_autograding_image(session_id, 1, {
      "auto_accept": False,
      "dry_run": True
    }, "test_stream", 1))

  assert workflow_locks.is_active("autograde", session_id) is False
  assert any(event_type == "error" for _, event_type, _ in captured_events)


def test_run_autograding_all_releases_lock_on_failure(monkeypatch):
  """Autograde-all worker should release lock and emit error event on exceptions."""
  from grading_web_ui.web_api.routes import ai_grader as ai_routes

  session_id = 9899
  assert workflow_locks.acquire("autograde", session_id) is True
  captured_events = []

  class FailingAIGrader:

    def autograde_problem_image_only(self, *args, **kwargs):
      raise RuntimeError("forced autograde-all failure")

  async def capture_event(stream_id: str, event_type: str, data: dict):
    captured_events.append((stream_id, event_type, data))

  monkeypatch.setattr(ai_routes, "AIGraderService",
                      lambda user_id: FailingAIGrader())
  monkeypatch.setattr(ai_routes.sse, "send_event", capture_event)

  asyncio.run(
    ai_routes.run_autograding_all(session_id, [1], {
      1: 1
    }, {
      "auto_accept": False,
      "dry_run": True
    }, "test_stream_all", 1))

  assert workflow_locks.is_active("autograde", session_id) is False
  assert any(event_type == "error" for _, event_type, _ in captured_events)


def test_run_finalization_sets_error_status_and_releases_lock(client,
                                                              monkeypatch):
  """Finalization worker should set ERROR status and release lock on failures."""
  from grading_web_ui.web_api.routes import finalize as finalize_routes
  session_repo = SessionRepository()

  session_id = create_test_session(client, "Finalize Failure Lifecycle Test")
  assert workflow_locks.acquire("finalize", session_id) is True
  captured_events = []

  class FailingFinalizer:

    def __init__(self, session_id, temp_dir, stream_id, loop, **_kwargs):
      self.session_id = session_id

    def finalize(self):
      raise RuntimeError("forced finalization failure")

  async def capture_event(stream_id: str, event_type: str, data: dict):
    captured_events.append((stream_id, event_type, data))

  monkeypatch.setattr(finalize_routes, "FinalizationService", FailingFinalizer)
  monkeypatch.setattr(finalize_routes.sse, "send_event", capture_event)

  asyncio.run(finalize_routes.run_finalization(session_id, "finalize_stream"))

  session = session_repo.get_by_id(session_id)
  assert session is not None
  assert session.status.value == "error"
  assert "finalization failed" in (session.processing_message or "").lower()
  assert workflow_locks.is_active("finalize", session_id) is False
  assert any(event_type == "error" for _, event_type, _ in captured_events)


@pytest.mark.parametrize("reveal_names", [True, False])
def test_matching_confirmation_uses_saved_roster(client, monkeypatch, reveal_names):
  """Confirm, retry, and correct matches without any Canvas requests."""
  from grading_web_ui.web_api.routes import matching as matching_routes
  from grading_web_ui.web_api.repositories import SubmissionRepository

  session_id = create_test_session(client)
  submission_id, _ = seed_submission_with_problem(session_id)
  SessionRepository().update_metadata(session_id, {
    "cached_canvas_students": [
      {"user_id": 101, "name": "Student One"},
      {"user_id": 102, "name": "Student Two"},
    ]
  })
  def unexpected_canvas(*args, **kwargs):
    pytest.fail("Confirmation must not contact Canvas when the roster is cached")
  monkeypatch.setattr(matching_routes, "_canvas_for_user", unexpected_canvas)

  url = f"/api/matching/{session_id}/match?reveal_names={str(reveal_names).lower()}"
  for user_id in (101, 101, 102):
    response = client.post(url, json={
      "submission_id": submission_id, "canvas_user_id": user_id
    })
    assert response.status_code == 200
    assert response.json()["remaining_unmatched"] == 0
    assert response.json()["student_name"] == (
      {101: "Student One", 102: "Student Two"}[user_id]
      if reveal_names else f"Student {user_id}"
    )

  # A failed correction leaves the previously saved match intact.
  response = client.post(url, json={
    "submission_id": submission_id, "canvas_user_id": 999
  })
  assert response.status_code == 404
  assert SubmissionRepository().get_by_id(submission_id).canvas_user_id == 102

  other_id, _ = seed_submission_with_problem(session_id, document_id=2)
  response = client.post(url, json={
    "submission_id": other_id, "canvas_user_id": 102
  })
  assert response.status_code == 409
  assert SubmissionRepository().get_by_id(submission_id).canvas_user_id == 102


def test_matching_missing_roster_never_contacts_canvas(client, monkeypatch):
  from grading_web_ui.web_api.routes import matching as matching_routes

  session_id = create_test_session(client)
  submission_id, _ = seed_submission_with_problem(session_id)
  def unexpected_canvas(*args, **kwargs):
    pytest.fail("Confirmation must never fetch Canvas, even without a cached roster")
  monkeypatch.setattr(matching_routes, "_canvas_for_user", unexpected_canvas)
  response = client.post(f"/api/matching/{session_id}/match", json={
    "submission_id": submission_id, "canvas_user_id": 101
  })
  assert response.status_code == 409
  assert "Refresh the matching list" in response.json()["detail"]


def test_matching_roster_can_be_reused_after_confirmation(client, monkeypatch):
  from grading_web_ui.web_api.routes import matching as matching_routes

  session_id = create_test_session(client)
  SessionRepository().update_metadata(session_id, {
    "cached_canvas_students": [{"user_id": 101, "name": "Student One"}]
  })
  def unexpected_canvas(*args, **kwargs):
    pytest.fail("Post-confirmation refresh must reuse the saved roster")
  monkeypatch.setattr(matching_routes, "_canvas_for_user", unexpected_canvas)
  response = client.get(f"/api/matching/{session_id}/students?use_cached_roster=true")
  assert response.status_code == 200
  assert response.json()["students"][0]["user_id"] == 101


def test_statistics_estimates_ai_blanks_in_remaining_work(client):
  session_id = create_test_session(client, "Blank workload estimates")
  SessionRepository().update_metadata(session_id, {"cached_canvas_students": [
    {"user_id": 101, "name": "One", "section": "01"},
    {"user_id": 202, "name": "Two", "section": "02"},
  ]})
  # Graded AI blanks contribute to the question estimate, not remaining work.
  # A heuristic-only blank is unknown to AI, rather than counted as an AI blank.
  rows = [(1, True, True, False, 101), (1, False, True, False, 101),
          (1, False, None, True, 101), (2, False, False, False, 101),
          (2, False, True, False, 202)]
  for index, (question, graded, ai_blank, heuristic_blank, user_id) in enumerate(rows):
    _, problem_id = seed_submission_with_problem(
      session_id, document_id=index, problem_number=question,
      canvas_user_id=user_id, graded=graded, score=0 if graded else None,
      is_blank=heuristic_blank,
    )
    with get_db_connection() as conn:
      conn.execute("UPDATE problems SET transcription_is_blank = ? WHERE id = ?",
                   (ai_blank, problem_id))

  response = client.get(f"/api/sessions/{session_id}/stats")
  assert response.status_code == 200
  stats = response.json()
  assert stats["num_ai_blank_remaining"] == 2
  assert stats["problems_remaining"] == 4
  assert stats["num_ai_analyzed_remaining"] == 3
  assert stats["pct_ai_blank_remaining"] == 50
  first, second = stats["problem_stats"]
  assert first["num_ai_blank"] == 2
  assert first["pct_ai_blank"] == pytest.approx(200 / 3)
  assert first["num_ai_analyzed"] == 2
  assert first["pct_ai_blank_remaining"] == 50
  assert second["pct_ai_blank"] == 50

  filtered = client.get(f"/api/sessions/{session_id}/stats?section=01").json()
  assert filtered["num_ai_blank_remaining"] == 1
  assert filtered["pct_ai_blank_remaining"] == pytest.approx(100 / 3)
  assert filtered["problem_stats"][1]["pct_ai_blank"] == 0

  # Completed work has no remaining percentage, rather than division by zero.
  with get_db_connection() as conn:
    conn.execute("UPDATE problems SET graded = 1, score = 0 WHERE session_id = ?", (session_id,))
  finished = client.get(f"/api/sessions/{session_id}/stats").json()
  assert finished["problems_remaining"] == 0
  assert finished["num_ai_blank_remaining"] == 0
  assert finished["pct_ai_blank_remaining"] is None


def test_statistics_without_ai_analysis_has_no_blank_estimate(client):
  session_id = create_test_session(client)
  SessionRepository().update_metadata(session_id, {"mock_roster": True})
  seed_submission_with_problem(session_id, is_blank=True)
  stats = client.get(f"/api/sessions/{session_id}/stats").json()
  assert stats["pct_ai_blank_remaining"] is None
  assert stats["num_ai_analyzed_remaining"] == 0
  assert stats["problem_stats"][0]["pct_ai_blank"] is None


def test_problem_counts_estimate_ungraded_responses_left_to_grade(client):
  """Likely-left count should not double-count blanks flagged by both detectors."""
  from grading_web_ui.web_api.repositories.problem_repository import ProblemRepository

  session_id = create_test_session(client, "Likely Left To Grade")
  # (heuristic is_blank, AI transcription_is_blank, graded)
  cases = [
    (True, True, False),    # AI says blank: not left to grade
    (True, None, False),    # heuristic only is ignored: left
    (False, True, False),   # AI says blank: not left
    (True, False, False),   # AI says not blank: left
    (False, None, False),   # nothing says blank: left
    (False, False, False),  # AI says not blank: left
    (False, False, True),   # already graded: not counted
  ]
  for index, (is_blank, ai_blank, graded) in enumerate(cases, start=1):
    _, problem_id = seed_submission_with_problem(
      session_id, document_id=index, student_name=f"Student {index}",
      is_blank=is_blank, graded=graded, score=1.0 if graded else None)
    with get_db_connection() as conn:
      conn.execute(
        "UPDATE problems SET transcription_is_blank = ? WHERE id = ?",
        (None if ai_blank is None else int(ai_blank), problem_id))

  counts = ProblemRepository().get_counts_for_problem_number(session_id, 1)
  assert counts["ungraded_likely_nonblank"] == 4
  assert counts["ungraded_ai_blank"] == 2
  assert "ungraded_heuristic_blank" not in counts


def test_session_stats_report_predicted_blank_remaining(client):
  """Progress bar needs predicted (not manual) blanks among ungraded responses."""
  session_id = create_test_session(client, "Predicted Blank Stats")
  cases = [(True, True), (True, None), (False, True), (True, False), (False, None)]
  for index, (is_blank, ai_blank) in enumerate(cases, start=1):
    _, problem_id = seed_submission_with_problem(
      session_id, document_id=index, student_name=f"Student {index}",
      is_blank=is_blank, max_points=4.0)
    with get_db_connection() as conn:
      conn.execute(
        "UPDATE problems SET transcription_is_blank = ? WHERE id = ?",
        (None if ai_blank is None else int(ai_blank), problem_id))

  response = client.get(f"/api/sessions/{session_id}/stats")
  assert response.status_code == 200
  row = next(ps for ps in response.json()["problem_stats"] if ps["problem_number"] == 1)
  # Only the two AI-blank responses count; heuristic-only flags are ignored.
  assert row["num_predicted_blank_remaining"] == 2
  assert row["num_blank_ungraded"] == 0


def test_upload_processing_no_longer_applies_heuristic_blank_detection(monkeypatch):
  """Template-diff blank detection must not run during exam processing."""
  from grading_web_ui.web_api.services.exam_processor import ExamProcessor

  def fail(*args, **kwargs):
    raise AssertionError("heuristic blank detection should not run")

  monkeypatch.setattr(ExamProcessor, "identify_blanks", staticmethod(fail))
  monkeypatch.setattr(ExamProcessor, "_detect_blanks_template_diff", staticmethod(fail))
  import inspect
  source = inspect.getsource(ExamProcessor)
  assert "[self.identify_blanks]" not in source


def test_autograder_rows_use_ai_blank_judgment_only(client):
  """Autograding must not shortcut heuristic-only blanks to a zero score."""
  from grading_web_ui.web_api.repositories.problem_repository import ProblemRepository

  session_id = create_test_session(client, "Autograder Blank Source")
  for index, (is_blank, ai_blank) in enumerate([(True, None), (False, True), (True, False)], start=1):
    _, problem_id = seed_submission_with_problem(
      session_id, document_id=index, student_name=f"Student {index}", is_blank=is_blank)
    with get_db_connection() as conn:
      conn.execute("UPDATE problems SET transcription_is_blank = ? WHERE id = ?",
                   (None if ai_blank is None else int(ai_blank), problem_id))

  rows = ProblemRepository().get_ungraded_for_problem_number(session_id, 1)
  assert [row["is_blank"] for row in rows] == [False, True, False]


def test_single_problem_endpoint_includes_blank_counts(client, monkeypatch):
  """Problems loaded by ID must carry the blank counts the local tally seeds from."""
  from grading_web_ui.web_api.routes import problems as problem_routes

  session_id = create_test_session(client, "Single Problem Counts")
  _, first_id = seed_submission_with_problem(session_id, document_id=1, student_name="A")
  _, blank_id = seed_submission_with_problem(session_id, document_id=2, student_name="B")
  with get_db_connection() as conn:
    conn.execute("UPDATE problems SET transcription_is_blank = 1 WHERE id = ?", (blank_id,))

  monkeypatch.setattr(problem_routes, "get_problem_image_data", lambda *args, **kwargs: "aW1n")
  response = client.get(f"/api/problems/{first_id}")
  assert response.status_code == 200
  payload = response.json()
  assert payload["current_index"] == 1
  assert payload["total_count"] == 2
  assert payload["ungraded_ai_blank"] == 1
  assert payload["ungraded_likely_nonblank"] == 1
