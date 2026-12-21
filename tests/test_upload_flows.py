"""
Upload/name/alignment flow tests.
"""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import fitz
import pytest
from fastapi.testclient import TestClient

from grading_web_ui.web_api.main import app
from grading_web_ui.web_api.repositories.session_repository import SessionRepository
from grading_web_ui.web_api.repositories.submission_repository import SubmissionRepository
from grading_web_ui.web_api.repositories.problem_repository import ProblemRepository
from grading_web_ui.web_api.repositories import with_transaction
from grading_web_ui.web_api.domain.submission import Submission


@pytest.fixture
def client(tmp_path, monkeypatch):
  """Create authenticated test client with isolated DB."""
  db_path = tmp_path / "test_upload_flows.db"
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
      },
    )
    assert login_response.status_code == 200
    yield test_client


def create_test_session(client, assignment_name: str = "Upload Flow Test") -> int:
  """Create session via API and return ID."""
  response = client.post("/api/sessions",
                         json={
                           "course_id": 12345,
                           "assignment_id": 67890,
                           "assignment_name": assignment_name
                         })
  assert response.status_code == 200
  return response.json()["id"]


def create_test_pdf_bytes(width: int = 300, height: int = 400) -> bytes:
  """Create a single-page PDF payload for upload tests."""
  doc = fitz.open()
  doc.new_page(width=width, height=height)
  pdf_bytes = doc.tobytes()
  doc.close()
  return pdf_bytes


def test_prepare_alignment_without_saved_splits_sets_awaiting_alignment(
    client, tmp_path, monkeypatch):
  """prepare-alignment should build composites and move session to awaiting_alignment."""
  from grading_web_ui.web_api.routes import uploads as uploads_routes
  from grading_web_ui.web_api.services import manual_alignment

  session_id = create_test_session(client, "Prepare Alignment Flow")
  pdf_path = tmp_path / "one.pdf"
  pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")

  session_repo = SessionRepository()
  session_repo.update_metadata(
    session_id, {
      "file_paths": [str(pdf_path)],
      "file_metadata": {
        str(pdf_path): {
          "hash": "align-hash-1",
          "original_filename": "one.pdf"
        }
      }
    })

  class FakeQRScanner:
    available = False

    def __init__(self):
      pass

  class FakeAlignmentService:

    def create_composite_images(self, *args, **kwargs):
      transforms = {
        pdf_path: {
          0: {
            "target_width": 100,
            "target_height": 200
          }
        }
      }
      return ({0: "ZmFrZQ=="}, {0: (100, 200)}, transforms)

    def suggest_split_points_from_composites(self, *args, **kwargs):
      return {0: [42]}

  monkeypatch.setattr(uploads_routes, "QRScanner", FakeQRScanner)
  monkeypatch.setattr(manual_alignment, "ManualAlignmentService",
                      FakeAlignmentService)

  response = client.post(f"/api/uploads/{session_id}/prepare-alignment")
  assert response.status_code == 200
  data = response.json()
  assert data["status"] == "awaiting_alignment"
  assert data["suggested_split_points"] == {"0": [42]}

  session = session_repo.get_by_id(session_id)
  assert session is not None
  assert session.status.value == "awaiting_alignment"
  metadata = session_repo.get_metadata(session_id) or {}
  assert metadata["composite_dimensions"]["0"] == [100, 200]
  assert "align-hash-1" in metadata["page_transforms"]


def test_prepare_alignment_with_saved_splits_starts_split_processing(
    client, tmp_path, monkeypatch):
  """prepare-alignment should auto-process when split_points already exist."""
  from grading_web_ui.web_api.routes import uploads as uploads_routes

  session_id = create_test_session(client, "Prepare Alignment Saved Splits")
  pdf_path = tmp_path / "two.pdf"
  pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")

  session_repo = SessionRepository()
  session_repo.update_metadata(
    session_id, {
      "file_paths": [str(pdf_path)],
      "file_metadata": {
        str(pdf_path): {
          "hash": "align-hash-2",
          "original_filename": "two.pdf"
        }
      },
      "split_points": {
        "0": [0.4]
      },
      "skip_first_region": False,
          "last_page_blank": True,
    })

  captured = {}

  async def fake_process_exam_splits(session_id, file_paths, file_metadata,
                                     stream_id, manual_split_points,
                                     skip_first_region, last_page_blank):
    captured["session_id"] = session_id
    captured["manual_split_points"] = manual_split_points
    captured["skip_first_region"] = skip_first_region
    captured["last_page_blank"] = last_page_blank

  monkeypatch.setattr(uploads_routes, "process_exam_splits",
                      fake_process_exam_splits)

  response = client.post(f"/api/uploads/{session_id}/prepare-alignment")
  assert response.status_code == 200
  data = response.json()
  assert data["status"] == "processing"
  assert data["auto_processed"] is True
  assert captured["session_id"] == session_id
  assert captured["manual_split_points"] == {0: [0.4]}
  assert captured["skip_first_region"] is False
  assert captured["last_page_blank"] is True

  session = session_repo.get_by_id(session_id)
  assert session is not None
  assert session.status.value == "preprocessing"


def test_prepare_alignment_skips_qr_scan_when_disabled(client, tmp_path,
                                                       monkeypatch):
  """prepare-alignment should skip QR scanning when session QR scan is disabled."""
  from grading_web_ui.web_api.routes import uploads as uploads_routes
  from grading_web_ui.web_api.services import manual_alignment

  session_id = create_test_session(client, "Prepare Alignment QR Disabled")
  pdf_path = tmp_path / "qr-disabled.pdf"
  pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")

  session_repo = SessionRepository()
  session_repo.update_metadata(
    session_id, {
      "file_paths": [str(pdf_path)],
      "file_metadata": {
        str(pdf_path): {
          "hash": "align-hash-qr-disabled",
          "original_filename": "qr-disabled.pdf"
        }
      },
      "qr_scan_enabled": False,
      "qr_scan_max_dpi": 300,
    })

  class FakeQRScanner:
    available = True

    def __init__(self):
      self.scan_called = False

    def scan_qr_positions_from_pdf(self, *args, **kwargs):
      self.scan_called = True
      raise AssertionError("QR scan should not run when qr_scan_enabled is false")

  class FakeAlignmentService:

    def create_composite_images(self, *args, **kwargs):
      transforms = {
        pdf_path: {
          0: {
            "target_width": 100,
            "target_height": 200
          }
        }
      }
      return ({0: "ZmFrZQ=="}, {0: (100, 200)}, transforms)

    def suggest_split_points_from_composites(self, *args, **kwargs):
      return {0: [40]}

  monkeypatch.setattr(uploads_routes, "QRScanner", FakeQRScanner)
  monkeypatch.setattr(manual_alignment, "ManualAlignmentService",
                      FakeAlignmentService)

  response = client.post(f"/api/uploads/{session_id}/prepare-alignment")
  assert response.status_code == 200
  data = response.json()
  assert data["status"] == "awaiting_alignment"
  assert data["suggested_split_points"] == {"0": [40]}


def test_resolve_qr_scan_settings_treats_false_string_as_disabled():
  """QR setting parser should treat string false values as disabled."""
  from grading_web_ui.web_api.routes.uploads import _resolve_qr_scan_settings

  enabled, max_dpi, steps = _resolve_qr_scan_settings({
    "qr_scan_enabled": "false",
    "qr_scan_max_dpi": "300",
  })

  assert enabled is False
  assert max_dpi == 300
  assert steps == []


def test_submit_alignment_converts_pixel_splits_to_percentages(client, tmp_path,
                                                               monkeypatch):
  """submit-alignment should store percentage split points and dispatch split worker."""
  from grading_web_ui.web_api.routes import uploads as uploads_routes

  session_id = create_test_session(client, "Submit Alignment Flow")
  pdf_path = tmp_path / "three.pdf"
  pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")

  session_repo = SessionRepository()
  session_repo.update_metadata(
    session_id, {
      "file_paths": [str(pdf_path)],
      "file_metadata": {
        str(pdf_path): {
          "hash": "align-hash-3",
          "original_filename": "three.pdf"
        }
      },
      "composite_dimensions": {
        "0": [200, 400]
      },
    })

  captured = {}

  async def fake_process_exam_splits(session_id, file_paths, file_metadata,
                                     stream_id, manual_split_points,
                                     skip_first_region, last_page_blank):
    captured["manual_split_points"] = manual_split_points
    captured["skip_first_region"] = skip_first_region
    captured["last_page_blank"] = last_page_blank

  monkeypatch.setattr(uploads_routes, "process_exam_splits",
                      fake_process_exam_splits)

  response = client.post(f"/api/uploads/{session_id}/submit-alignment",
                         json={
                           "split_points": {
                             "0": [100, 200]
                           },
                           "skip_first_region": False,
                           "last_page_blank": True
                         })
  assert response.status_code == 200
  assert response.json()["status"] == "processing"
  assert captured["manual_split_points"] == {0: [0.25, 0.5]}
  assert captured["skip_first_region"] is False
  assert captured["last_page_blank"] is True

  metadata = session_repo.get_metadata(session_id) or {}
  assert metadata["split_points"]["0"] == [0.25, 0.5]
  assert metadata["skip_first_region"] is False
  assert metadata["last_page_blank"] is True


def test_upload_manual_name_mode_waits_for_name_box_selection(
    client, monkeypatch):
  """Manual name mode should pause after upload until a name box is selected."""
  from grading_web_ui.web_api.routes import uploads as uploads_routes

  response = client.post("/api/sessions",
                         json={
                           "course_id": 12345,
                           "assignment_id": 67890,
                           "assignment_name": "Manual Name Box Session",
                           "use_ai_name_extraction": False
                         })
  assert response.status_code == 200
  session_id = response.json()["id"]

  worker_called = {"value": False}

  async def fake_process_exam_names(*args, **kwargs):
    worker_called["value"] = True

  monkeypatch.setattr(uploads_routes, "process_exam_names", fake_process_exam_names)

  pdf_bytes = create_test_pdf_bytes()
  upload_response = client.post(
    f"/api/uploads/{session_id}/upload",
    files=[("files", ("manual-name.pdf", pdf_bytes, "application/pdf"))])

  assert upload_response.status_code == 200
  payload = upload_response.json()
  assert payload["status"] == "awaiting_name_box"
  assert worker_called["value"] is False

  session_repo = SessionRepository()
  session = session_repo.get_by_id(session_id)
  assert session is not None
  assert session.status.value == "preprocessing"
  metadata = session_repo.get_metadata(session_id) or {}
  assert metadata["ai_name_extraction"] is False
  assert "file_paths" in metadata and len(metadata["file_paths"]) == 1
  assert "name_rect" not in metadata


def test_upload_ai_name_mode_also_waits_for_name_box_selection(
    client, monkeypatch):
  """AI name mode should still pause after upload until a name box is selected."""
  from grading_web_ui.web_api.routes import uploads as uploads_routes

  session_id = create_test_session(client, "AI Name Box Session")

  worker_called = {"value": False}

  async def fake_process_exam_names(*args, **kwargs):
    worker_called["value"] = True

  monkeypatch.setattr(uploads_routes, "process_exam_names", fake_process_exam_names)

  pdf_bytes = create_test_pdf_bytes()
  upload_response = client.post(
    f"/api/uploads/{session_id}/upload",
    files=[("files", ("ai-name.pdf", pdf_bytes, "application/pdf"))])

  assert upload_response.status_code == 200
  payload = upload_response.json()
  assert payload["status"] == "awaiting_name_box"
  assert worker_called["value"] is False

  session_repo = SessionRepository()
  metadata = session_repo.get_metadata(session_id) or {}
  assert metadata["ai_name_extraction"] is True
  assert "name_rect" not in metadata


def test_saved_name_box_is_reused_for_later_uploads():
  """Additional exams should not require selecting the already-saved box."""
  from grading_web_ui.web_api.routes.uploads import _session_requires_manual_name_box

  assert _session_requires_manual_name_box({
    "mock_roster": False,
    "name_rect": {"x": 10, "y": 20, "width": 100, "height": 40}
  }) is False


def test_upload_preserves_existing_session_qr_scan_settings(client, monkeypatch):
  """Upload endpoint should preserve session-level QR scan settings."""
  from grading_web_ui.web_api.routes import uploads as uploads_routes

  session_id = create_test_session(client, "Upload QR Settings")
  SessionRepository().update_metadata(
    session_id, {
      "qr_scan_enabled": True,
      "qr_scan_max_dpi": 150
    })
  worker_called = {"value": False}

  async def fake_process_exam_names(*args, **kwargs):
    worker_called["value"] = True

  monkeypatch.setattr(uploads_routes, "process_exam_names", fake_process_exam_names)

  pdf_bytes = create_test_pdf_bytes()
  upload_response = client.post(
    f"/api/uploads/{session_id}/upload",
    files=[("files", ("no-qr.pdf", pdf_bytes, "application/pdf"))]
  )

  assert upload_response.status_code == 200
  payload = upload_response.json()
  assert payload["status"] == "awaiting_name_box"
  assert worker_called["value"] is False

  metadata = SessionRepository().get_metadata(session_id) or {}
  assert metadata["qr_scan_enabled"] is True
  assert metadata["qr_scan_max_dpi"] == 150


def test_upload_defaults_qr_scan_disabled_when_flag_omitted(client, monkeypatch):
  """Upload endpoint should preserve default session-level QR settings."""
  from grading_web_ui.web_api.routes import uploads as uploads_routes

  session_id = create_test_session(client, "Upload QR Default Disabled")
  worker_called = {"value": False}

  async def fake_process_exam_names(*args, **kwargs):
    worker_called["value"] = True

  monkeypatch.setattr(uploads_routes, "process_exam_names", fake_process_exam_names)

  pdf_bytes = create_test_pdf_bytes()
  upload_response = client.post(
    f"/api/uploads/{session_id}/upload",
    files=[("files", ("default-no-qr.pdf", pdf_bytes, "application/pdf"))]
  )

  assert upload_response.status_code == 200
  payload = upload_response.json()
  assert payload["status"] == "awaiting_name_box"
  assert worker_called["value"] is False

  metadata = SessionRepository().get_metadata(session_id) or {}
  assert metadata["qr_scan_enabled"] is False
  assert metadata["qr_scan_max_dpi"] == 300


def test_name_box_preview_and_submit_starts_name_processing(client, tmp_path,
                                                            monkeypatch):
  """Preview + submit-name-box should persist rect and dispatch name extraction."""
  from grading_web_ui.web_api.routes import uploads as uploads_routes

  session_id = create_test_session(client, "Manual Name Box Submit")
  pdf_path = tmp_path / "manual-name-preview.pdf"
  pdf_path.write_bytes(create_test_pdf_bytes(width=400, height=500))

  session_repo = SessionRepository()
  session_repo.update_metadata(
    session_id, {
      "file_paths": [str(pdf_path)],
      "file_metadata": {
        str(pdf_path): {
          "hash": "name-box-hash-1",
          "original_filename": "manual-name-preview.pdf"
        }
      },
      "ai_name_extraction": False
    })

  preview_response = client.get(f"/api/uploads/{session_id}/name-box-preview")
  assert preview_response.status_code == 200
  preview_payload = preview_response.json()
  assert preview_payload["page_image"]
  assert preview_payload["image_dimensions"]["width"] > 0
  assert preview_payload["image_dimensions"]["height"] > 0
  assert preview_payload["pdf_dimensions"]["width"] > 0
  assert preview_payload["pdf_dimensions"]["height"] > 0

  captured = {}

  async def fake_process_exam_names(session_id, file_paths, file_metadata,
                                    stream_id):
    captured["session_id"] = session_id
    captured["file_paths"] = file_paths
    captured["file_metadata"] = file_metadata
    captured["stream_id"] = stream_id

  monkeypatch.setattr(uploads_routes, "process_exam_names", fake_process_exam_names)

  submit_response = client.post(
    f"/api/uploads/{session_id}/submit-name-box",
    json={
      "x": 0.15,
      "y": 0.05,
      "width": 0.35,
      "height": 0.2
    })
  assert submit_response.status_code == 200
  submit_payload = submit_response.json()
  assert submit_payload["status"] == "processing"

  metadata = session_repo.get_metadata(session_id) or {}
  assert "name_rect" in metadata
  assert metadata["name_rect"]["x"] > 0
  assert metadata["name_rect"]["y"] >= 0
  assert metadata["name_rect"]["width"] > 0
  assert metadata["name_rect"]["height"] > 0

  assert captured["session_id"] == session_id
  assert len(captured["file_paths"]) == 1
  assert captured["file_paths"][0] == pdf_path


def test_process_exam_names_mock_roster_sets_awaiting_alignment(
    client, tmp_path, monkeypatch):
  """Name extraction worker should create submissions and move mock-roster sessions to alignment."""
  from grading_web_ui.web_api.routes import uploads as uploads_routes

  session_id = create_test_session(client, "Name Extraction Worker Flow")
  session_repo = SessionRepository()
  session_repo.update_metadata(session_id, {"mock_roster": True})

  pdf_path = tmp_path / "four.pdf"
  pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")
  file_metadata = {pdf_path: {"hash": "name-hash-1", "original_filename": "four.pdf"}}

  class FakeProcessor:

    def __init__(self, name_rect=None, **kwargs):
      pass

    def extract_name_image(self, pdf_path):
      return "name-image-base64"

  async def noop_event(stream_id: str, event_type: str, data: dict):
    return None

  monkeypatch.setattr(uploads_routes, "ExamProcessor", FakeProcessor)
  monkeypatch.setattr(uploads_routes.sse, "send_event", noop_event)

  asyncio.run(
    uploads_routes.process_exam_names(session_id, [pdf_path], file_metadata,
                                      "name_stream"))

  submissions = SubmissionRepository().get_by_session(session_id)
  assert len(submissions) == 1
  assert submissions[0].name_image_data == "name-image-base64"
  assert submissions[0].canvas_user_id is not None

  session = session_repo.get_by_id(session_id)
  assert session is not None
  assert session.status.value == "awaiting_alignment"


def test_process_exam_names_keeps_high_confidence_names_as_suggestions(
    client, tmp_path, monkeypatch):
  """Name extraction worker should persist high-confidence auto-matches."""
  from grading_web_ui.web_api.routes import uploads as uploads_routes

  session_id = create_test_session(client, "Name Extraction Auto Match")
  session_repo = SessionRepository()

  pdf_path = tmp_path / "auto-match.pdf"
  pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")
  file_metadata = {
    pdf_path: {
      "hash": "name-auto-hash-1",
      "original_filename": "auto-match.pdf"
    }
  }

  class FakeProcessor:

    def __init__(self, name_rect=None, **kwargs):
      pass

    def extract_name_image(self, pdf_path):
      return "name-image-base64"

    def extract_name(self, pdf_path, student_names=None):
      return "Ethan Peregoy", "name-image-base64"

    def _find_suggested_match(self, approximate_name, unmatched_students):
      if unmatched_students:
        return unmatched_students[0], 99
      return None, 0

  class FakeStudent:

    def __init__(self, user_id, name):
      self.user_id = user_id
      self.name = name

  class FakeAssignment:

    def get_students(self, include_names=True):
      return [FakeStudent(101, "Ethan Peregoy")]

  class FakeCourse:

    def get_assignment(self, assignment_id):
      return FakeAssignment()

  class FakeCanvasInterface:

    def __init__(self, prod=False, privacy_mode="none"):
      pass

    def get_course(self, course_id):
      return FakeCourse()

  async def noop_event(stream_id: str, event_type: str, data: dict):
    return None

  monkeypatch.setattr(uploads_routes, "ExamProcessor", FakeProcessor)
  monkeypatch.setattr(uploads_routes, "CanvasInterface", FakeCanvasInterface)
  monkeypatch.setattr(uploads_routes.sse, "send_event", noop_event)

  asyncio.run(
    uploads_routes.process_exam_names(session_id, [pdf_path], file_metadata,
                                      "name_stream"))

  submissions = SubmissionRepository().get_by_session(session_id)
  assert len(submissions) == 1
  assert submissions[0].canvas_user_id is None
  assert submissions[0].student_name is None
  assert submissions[0].suggested_canvas_user_id == 101

  session = session_repo.get_by_id(session_id)
  assert session is not None
  assert session.status.value == "name_matching_needed"


def test_process_exam_names_continues_when_canvas_roster_lookup_fails(
    client, tmp_path, monkeypatch):
  """Name extraction should not fail hard if Canvas roster fetch is unavailable."""
  from grading_web_ui.web_api.routes import uploads as uploads_routes

  session_id = create_test_session(client, "Name Extraction Canvas Failure")
  session_repo = SessionRepository()

  pdf_path = tmp_path / "roster-failure.pdf"
  pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")
  file_metadata = {
    pdf_path: {
      "hash": "name-roster-failure-hash-1",
      "original_filename": "roster-failure.pdf"
    }
  }

  class FakeProcessor:

    def __init__(self, name_rect=None, **kwargs):
      pass

    def extract_name_image(self, pdf_path):
      return "name-image-base64"

    def extract_name(self, pdf_path, student_names=None):
      return "Unreadable Name", "name-image-base64"

    def _find_suggested_match(self, approximate_name, unmatched_students):
      return None, 0

  class FakeCanvasInterface:

    def __init__(self, prod=False, privacy_mode="none"):
      pass

    def get_course(self, course_id):
      raise RuntimeError("simulated canvas DNS failure")

  async def noop_event(stream_id: str, event_type: str, data: dict):
    return None

  monkeypatch.setattr(uploads_routes, "ExamProcessor", FakeProcessor)
  monkeypatch.setattr(uploads_routes, "CanvasInterface", FakeCanvasInterface)
  monkeypatch.setattr(uploads_routes.sse, "send_event", noop_event)

  asyncio.run(
    uploads_routes.process_exam_names(
      session_id,
      [pdf_path],
      file_metadata,
      "name_stream"
    ))

  submissions = SubmissionRepository().get_by_session(session_id)
  assert len(submissions) == 1
  assert submissions[0].canvas_user_id is None
  assert submissions[0].student_name is None
  assert submissions[0].name_image_data == "name-image-base64"

  session = session_repo.get_by_id(session_id)
  assert session is not None
  assert session.status.value == "name_matching_needed"

  metadata = session_repo.get_metadata(session_id) or {}
  assert "canvas_roster_error" in metadata


def test_process_exam_names_auto_match_does_not_reuse_student(
    client, tmp_path, monkeypatch):
  """Auto-matching should not assign one student to multiple new exams."""
  from grading_web_ui.web_api.routes import uploads as uploads_routes

  session_id = create_test_session(client, "Name Extraction Unique Auto Match")

  pdf_path_1 = tmp_path / "auto-1.pdf"
  pdf_path_1.write_bytes(b"%PDF-1.4\n%%EOF\n")
  pdf_path_2 = tmp_path / "auto-2.pdf"
  pdf_path_2.write_bytes(b"%PDF-1.4\n%%EOF\n")
  file_metadata = {
    pdf_path_1: {
      "hash": "name-auto-hash-2",
      "original_filename": "auto-1.pdf"
    },
    pdf_path_2: {
      "hash": "name-auto-hash-3",
      "original_filename": "auto-2.pdf"
    }
  }

  class FakeProcessor:

    def __init__(self, name_rect=None, **kwargs):
      pass

    def extract_name_image(self, pdf_path):
      return "name-image-base64"

    def extract_name(self, pdf_path, student_names=None):
      return "Ethan Peregoy", "name-image-base64"

    def _find_suggested_match(self, approximate_name, unmatched_students):
      if unmatched_students:
        return unmatched_students[0], 99
      return None, 0

  class FakeStudent:

    def __init__(self, user_id, name):
      self.user_id = user_id
      self.name = name

  class FakeAssignment:

    def get_students(self, include_names=True):
      return [FakeStudent(101, "Ethan Peregoy")]

  class FakeCourse:

    def get_assignment(self, assignment_id):
      return FakeAssignment()

  class FakeCanvasInterface:

    def __init__(self, prod=False, privacy_mode="none"):
      pass

    def get_course(self, course_id):
      return FakeCourse()

  async def noop_event(stream_id: str, event_type: str, data: dict):
    return None

  monkeypatch.setattr(uploads_routes, "ExamProcessor", FakeProcessor)
  monkeypatch.setattr(uploads_routes, "CanvasInterface", FakeCanvasInterface)
  monkeypatch.setattr(uploads_routes.sse, "send_event", noop_event)

  asyncio.run(
    uploads_routes.process_exam_names(
      session_id,
      [pdf_path_1, pdf_path_2],
      file_metadata,
      "name_stream"
    ))

  submissions = SubmissionRepository().get_by_session(session_id)
  assert len(submissions) == 2
  assert all(s.canvas_user_id is None for s in submissions)
  assert submissions[0].suggested_canvas_user_id == 101
  assert submissions[1].suggested_canvas_user_id is None


def test_process_exam_splits_creates_problems_and_marks_session_ready(
    client, tmp_path, monkeypatch):
  """Split worker should attach problems to existing submissions and mark session ready."""
  from grading_web_ui.web_api.routes import uploads as uploads_routes

  session_id = create_test_session(client, "Split Worker Flow")
  session_repo = SessionRepository()
  session_repo.update_metadata(session_id, {
    "page_transforms": {
      "split-hash-1": {
        "0": {
          "target_width": 300,
          "target_height": 400,
        }
      }
    }
  })

  pdf_path = tmp_path / "five.pdf"
  doc = fitz.open()
  doc.new_page(width=300, height=400)
  doc.save(str(pdf_path))
  doc.close()

  file_hash = "split-hash-1"
  with with_transaction() as repos:
    repos.submissions.create(
      Submission(
        id=0,
        session_id=session_id,
        document_id=1,
        approximate_name="Student Split",
        name_image_data="x",
        student_name="Student Split",
        display_name="Student Split",
        canvas_user_id=101,
        page_mappings={},
        file_hash=file_hash,
        original_filename="five.pdf",
        exam_pdf_data=None,
      ))

  class FakeProcessor:

    def __init__(self, name_rect=None, **kwargs):
      pass

    def process_exams(self, **kwargs):
      assert kwargs["page_transforms_by_file"] == {
        pdf_path: {
          "0": {
            "target_width": 300,
            "target_height": 400,
          }
        }
      }
      problem_dto = SimpleNamespace(
        problem_number=1,
        is_blank=False,
        blank_confidence=0.0,
        blank_method=None,
        blank_reasoning=None,
        max_points=8.0,
        region_coords={
          "page_number": 0,
          "region_y_start": 10,
          "region_y_end": 50
        },
        qr_encrypted_data=None,
      )
      sub_dto = SimpleNamespace(
        file_hash=file_hash,
        page_mappings={"1": [0]},
        pdf_data="pdf-base64",
        problems=[problem_dto],
      )
      return [sub_dto], []

  async def noop_event(stream_id: str, event_type: str, data: dict):
    return None

  monkeypatch.setattr(uploads_routes, "ExamProcessor", FakeProcessor)
  monkeypatch.setattr(uploads_routes.sse, "send_event", noop_event)

  asyncio.run(
    uploads_routes.process_exam_splits(
      session_id,
      [pdf_path],
      {pdf_path: {"hash": file_hash, "original_filename": "five.pdf"}},
      "split_stream",
      manual_split_points={0: [0.2]},
      skip_first_region=False,
      last_page_blank=False,
    ))

  problems = ProblemRepository().get_by_session_batch(session_id)
  assert len(problems) == 1
  assert problems[0].problem_number == 1

  session = session_repo.get_by_id(session_id)
  assert session is not None
  assert session.status.value == "ready"


def test_prepare_alignment_reads_layout_spots_before_whole_pages(
    client, tmp_path, monkeypatch):
  """With a scan layout, whole-page QR scans run only on pages whose printed
  codes could not be read at their spots."""
  from grading_web_ui.web_api.routes import uploads as uploads_routes
  from grading_web_ui.web_api.services import manual_alignment

  session_id = create_test_session(client, "Prepare Alignment Layout Spots")
  pdf_path = tmp_path / "layout.pdf"
  document = fitz.open()
  for _ in range(3):
    document.new_page()
  document.save(pdf_path)
  document.close()
  layout_boxes = {
    1: [{"page": 1, "left": 0.8, "top": 0.1, "right": 0.9, "bottom": 0.15}],
    2: [{"page": 2, "left": 0.8, "top": 0.1, "right": 0.9, "bottom": 0.15}],
  }
  monkeypatch.setattr(uploads_routes, "_session_layout_yaml", lambda data: "yaml")
  monkeypatch.setattr(uploads_routes, "qr_regions_by_question",
                      lambda text: layout_boxes)
  monkeypatch.setattr(uploads_routes, "question_layouts", lambda text: {
    2: {"regions": [
      {"page": 2, "left": 0.07, "top": 0.05, "right": 0.93, "bottom": 0.9},
      {"page": 3, "left": 0.07, "top": 0.05, "right": 0.93, "bottom": 0.95}],
      "qr_regions": [], "allocated": True}})
  SessionRepository().update_metadata(session_id, {
    "file_paths": [str(pdf_path)],
    "file_metadata": {str(pdf_path): {"hash": "layout-hash",
                                      "original_filename": "layout.pdf"}},
    "qr_scan_enabled": True,
    "qr_scan_max_dpi": 300,
  })
  scanned_pages = []
  captured = {}

  class FakeQRScanner:
    available = True

    def fill_missing_positions_from_layout(self, path, positions, layout):
      # Page 1's code reads at its spot; page 2's does not.
      positions[0] = [{"question_number": 1, "x": 1, "y": 1,
                       "width": 5, "height": 5, "angle": 0.0}]
      return 1

    def scan_qr_positions_from_pdf(self, *args, pages=None, **kwargs):
      scanned_pages.append(pages)
      return {1: [{"question_number": 2, "x": 2, "y": 2,
                   "width": 5, "height": 5, "angle": 0.0}]}

  class FakeAlignmentService:
    def create_composite_images(self, files, qr_positions_by_file=None, **kwargs):
      captured["positions"] = qr_positions_by_file
      return ({p: "ZmFrZQ==" for p in range(3)}, {p: (100, 200) for p in range(3)},
              {pdf_path: {p: {} for p in range(3)}})

    def suggest_split_points_from_layout(self, splits, dims, transforms):
      return {}

    def suggest_split_points_from_composites(self, *args, **kwargs):
      return {0: [40]}

  monkeypatch.setattr(uploads_routes, "QRScanner", FakeQRScanner)
  monkeypatch.setattr(manual_alignment, "ManualAlignmentService",
                      FakeAlignmentService)

  response = client.post(f"/api/uploads/{session_id}/prepare-alignment")
  assert response.status_code == 200
  # Page 2 (index 1) had an unread printed code; page 3 has none to read.
  assert scanned_pages == [[1]]
  # The layout's page-break plan must survive the response model: break
  # before Q2 on page 2, not inside it.
  assert response.json()["suggested_page_breaks"] == {"0": True, "1": False}
  positions = next(iter(captured["positions"].values()))
  assert {p["question_number"] for p in positions[0]} == {1}
  assert {p["question_number"] for p in positions[1]} == {2}
