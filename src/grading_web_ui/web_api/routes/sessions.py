"""
Session management endpoints.
"""
from fastapi import APIRouter, HTTPException, Response, UploadFile, File, Depends, Request
from fastapi.responses import StreamingResponse
from typing import List, Optional
import json
import io
from datetime import datetime
import yaml

import logging
import base64
import fitz
from pathlib import Path
from ..services.qr_scanner import QRScanner, qr_matches_problem_number
from ..services.exam_processor import ExamProcessor, PRESCAN_DPI_STEPS
from ..services.quiz_encryption import (
  set_runtime_encryption_key,
  get_question_qrcode_class,
)
from ..services.feedback_text import (
  merge_general_feedback,
  join_feedback_parts,
  extract_response_specific_feedback,
)

from ..models import (
  SessionCreate,
  SessionResponse,
  SessionStatsResponse,
  ProblemStatsResponse,
  SessionStatusUpdate,
  SessionStatusChange,
  SessionCloneRequest,
  SessionCompareExportRequest,
  SubjectiveSettingsUpdate,
  SubjectiveFinalizeRequest,
  SubjectiveReopenRequest,
)
from ..repositories import (SessionRepository, SubmissionRepository,
                            ProblemRepository, ProblemMetadataRepository,
                            FeedbackTagRepository, ProblemStatsRepository,
                            SubjectiveTriageRepository, with_transaction)
from ..domain.common import SessionStatus as DomainSessionStatus
from ..domain.session import GradingSession
from ..database import update_problem_stats
from lms_interface.canvas_interface import CanvasInterface
from ..services.canvas_credentials import (
  canvas_error_message,
  canvas_key_problem,
  configured_canvas_url,
  create_canvas_interface,
)
from ..auth import get_current_user, require_instructor, require_session_access
import os

router = APIRouter()
log = logging.getLogger(__name__)
_DEFAULT_CANVAS_INTERFACE = CanvasInterface
MOCK_ROSTER_ENV = "ALLOW_MOCK_ROSTER"
QUIZ_YAML_TEXT_KEY = "quiz_yaml_text"
QUIZ_YAML_FILENAME_KEY = "quiz_yaml_filename"
QUIZ_YAML_IDS_KEY = "quiz_yaml_ids"
QUIZ_YAML_DOC_COUNT_KEY = "quiz_yaml_doc_count"
QUIZ_YAML_UPLOADED_AT_KEY = "quiz_yaml_uploaded_at"
QR_SCAN_ENABLED_KEY = "qr_scan_enabled"
QR_SCAN_MAX_DPI_KEY = "qr_scan_max_dpi"
LLM_BLANK_DETECTION_ENABLED_KEY = "llm_blank_detection_enabled"
DEFAULT_QR_SCAN_ENABLED = False
DEFAULT_QR_SCAN_MAX_DPI = 300

DEFAULT_SUBJECTIVE_BUCKETS = [
  {"id": "above_beyond", "label": "Above and beyond", "color": "#16a34a"},
  {"id": "has_everything", "label": "Has everything", "color": "#2563eb"},
  {"id": "missing_little", "label": "Missing a little", "color": "#f59e0b"},
  {"id": "missing_lot", "label": "Missing a lot", "color": "#ef4444"},
  {"id": "off_topic", "label": "Off topic", "color": "#6b7280"},
  {"id": "blank", "label": "Blank", "color": "#9ca3af"},
]
TAG_SIGNATURE_DELIMITER = "|"


def _canvas_for_user(user_id: int, *, use_prod: bool,
                     privacy_mode: str | None = None):
  """Use the per-user client; retain the module seam used by route tests."""
  if CanvasInterface is not _DEFAULT_CANVAS_INTERFACE:
    kwargs = {"prod": use_prod}
    if privacy_mode is not None:
      kwargs["privacy_mode"] = privacy_mode
    return CanvasInterface(**kwargs)
  return create_canvas_interface(user_id, use_prod=use_prod,
                                 privacy_mode=privacy_mode)


def _display_feedback(problem) -> Optional[str]:
  metadata_repo = ProblemMetadataRepository()
  default_feedback_row = metadata_repo.get_default_feedback(
    problem.session_id,
    problem.problem_number,
  )
  default_feedback = default_feedback_row[0] if default_feedback_row else None
  return merge_general_feedback(default_feedback, problem.feedback)


def _stored_feedback(problem, default_feedback: Optional[str]) -> Optional[str]:
  return extract_response_specific_feedback(default_feedback, problem.feedback)


def _normalize_section_label(raw_section) -> Optional[str]:
  if raw_section is None:
    return None
  if isinstance(raw_section, str):
    section = raw_section.strip()
  else:
    section = str(raw_section).strip()
  return section or None


def _normalize_cached_students(raw_students) -> list[dict]:
  if not isinstance(raw_students, list):
    return []

  students = []
  for entry in raw_students:
    if not isinstance(entry, dict):
      continue
    name = str(entry.get("name") or "").strip()
    try:
      user_id = int(entry.get("user_id"))
    except (TypeError, ValueError):
      continue
    if not name:
      continue
    students.append({
      "user_id": user_id,
      "name": name,
      "section": _normalize_section_label(entry.get("section")),
    })
  return students


def _collect_student_sections(course) -> dict[int, str]:
  """Build a user_id -> section label mapping from Canvas enrollments."""
  section_names_by_id: dict[int, str] = {}
  user_sections_by_id: dict[int, str] = {}

  try:
    for section in course.get_sections():
      section_name = _normalize_section_label(getattr(section, "name", None))
      section_id = getattr(section, "id", None)
      if section_name is None or section_id is None:
        continue
      try:
        section_names_by_id[int(section_id)] = section_name
      except (TypeError, ValueError):
        continue
  except Exception as exc:
    log.debug("Could not load Canvas sections for roster labeling: %s", exc)

  try:
    for enrollment in course.get_enrollments(type=["StudentEnrollment"],
                                             state=["active"]):
      user_id = getattr(enrollment, "user_id", None)
      section_id = getattr(enrollment, "course_section_id", None)
      if user_id is None or section_id is None:
        continue
      try:
        user_id_int = int(user_id)
        section_id_int = int(section_id)
      except (TypeError, ValueError):
        continue
      section_name = section_names_by_id.get(section_id_int)
      if section_name:
        user_sections_by_id[user_id_int] = section_name
  except Exception as exc:
    log.debug("Could not load Canvas enrollments for roster labeling: %s", exc)

  return user_sections_by_id


def _load_canvas_students_with_sections(session_id: int,
                                        session, user_id: int) -> list[dict]:
  """Fetch Canvas students and section labels, caching the result on success."""
  session_repo = SessionRepository()
  canvas_interface = _canvas_for_user(
    user_id,
    use_prod=session.use_prod_canvas,
    privacy_mode="none",
  )
  course = canvas_interface.get_course(session.course_id)
  assignment = course.get_assignment(session.assignment_id)
  students = assignment.get_students(include_names=True)
  student_sections_by_id = _collect_student_sections(course)

  normalized = [{
    "user_id": s.user_id,
    "name": s.name,
    "section": student_sections_by_id.get(s.user_id),
  } for s in students]

  metadata = session_repo.get_metadata(session_id) or {}
  metadata["cached_canvas_students"] = normalized
  metadata.pop("canvas_roster_error", None)
  session_repo.update_metadata(session_id, metadata)
  return normalized


def _cached_canvas_section_lookup(session_id: int,
                                  user_id: int) -> tuple[dict[int, str], list[str]]:
  """
  Load cached Canvas student section data for a session.

  Returns:
    Tuple of (user_id -> section label, sorted unique section labels).
  """
  session_repo = SessionRepository()
  metadata = session_repo.get_metadata(session_id) or {}
  raw_students = metadata.get("cached_canvas_students")
  section_lookup: dict[int, str] = {}
  section_values: set[str] = set()
  if isinstance(raw_students, list):
    for entry in raw_students:
      if not isinstance(entry, dict):
        continue
      section = _normalize_section_label(entry.get("section"))
      if section is None:
        continue
      try:
        user_id = int(entry.get("user_id"))
      except (TypeError, ValueError):
        continue
      section_lookup[user_id] = section
      section_values.add(section)

  if section_lookup:
    return section_lookup, sorted(section_values)

  session = session_repo.get_by_id(session_id)
  if not session or session.metadata and session.metadata.get("mock_roster"):
    return {}, []

  try:
    live_students = _load_canvas_students_with_sections(session_id, session, user_id)
  except Exception as exc:
    metadata = session_repo.get_metadata(session_id) or {}
    metadata["canvas_roster_error"] = canvas_error_message(exc, user_id)
    session_repo.update_metadata(session_id, metadata)
    return {}, []

  for entry in live_students:
    try:
      user_id = int(entry.get("user_id"))
    except (TypeError, ValueError):
      continue
    section = _normalize_section_label(entry.get("section"))
    if section is None:
      continue
    section_lookup[user_id] = section
    section_values.add(section)

  return section_lookup, sorted(section_values)


def _canvas_user_ids_for_section(section_lookup: dict[int, str],
                                 section: Optional[str]) -> Optional[list[int]]:
  normalized_section = _normalize_section_label(section)
  if normalized_section is None:
    return None
  return [
    user_id for user_id, user_section in section_lookup.items()
    if user_section == normalized_section
  ]


def mock_roster_enabled() -> bool:
  return os.getenv(MOCK_ROSTER_ENV, "").lower() in ("1", "true", "yes")


def _parse_quiz_yaml_text(yaml_text: str) -> tuple[int, List[str]]:
  try:
    docs = list(yaml.safe_load_all(yaml_text))
  except yaml.YAMLError as exc:
    raise HTTPException(status_code=400, detail=f"Invalid YAML file: {exc}")

  yaml_ids: List[str] = []
  for doc in docs:
    if isinstance(doc, dict):
      yaml_id = doc.get("yaml_id")
      if isinstance(yaml_id, str) and yaml_id.strip():
        yaml_ids.append(yaml_id.strip())

  # Preserve order while de-duplicating
  seen = set()
  ordered_ids = []
  for yaml_id in yaml_ids:
    if yaml_id not in seen:
      seen.add(yaml_id)
      ordered_ids.append(yaml_id)

  return len(docs), ordered_ids


def _normalized_subjective_buckets(raw_buckets: Optional[List[dict]]) -> List[dict]:
  if not raw_buckets:
    return [dict(bucket) for bucket in DEFAULT_SUBJECTIVE_BUCKETS]

  normalized: List[dict] = []
  seen_ids = set()
  for raw in raw_buckets:
    if not isinstance(raw, dict):
      continue
    bucket_id = str(raw.get("id") or "").strip()
    label = str(raw.get("label") or "").strip()
    color = raw.get("color")
    if not bucket_id or not label:
      continue
    if TAG_SIGNATURE_DELIMITER in bucket_id:
      raise HTTPException(
        status_code=400,
        detail=(
          f"Bucket id '{bucket_id}' cannot contain '{TAG_SIGNATURE_DELIMITER}' "
          "because that character is reserved for tag signatures"
        )
      )
    if bucket_id in seen_ids:
      raise HTTPException(
        status_code=400,
        detail=f"Duplicate bucket id '{bucket_id}' is not allowed"
      )
    seen_ids.add(bucket_id)
    normalized.append({
      "id": bucket_id,
      "label": label,
      "color": str(color).strip() if color is not None else None
    })

  if not normalized:
    raise HTTPException(
      status_code=400,
      detail="At least one valid bucket is required for subjective mode"
    )
  return normalized


def _is_grouping_mode(grading_mode: Optional[str]) -> bool:
  return grading_mode in ("subjective", "tag")


def _signature_tag_ids(signature: str) -> set[str]:
  return {
    value.strip() for value in (signature or "").split(TAG_SIGNATURE_DELIMITER)
    if value and value.strip()
  }


def _remove_submission_upload_metadata(
  session_repo: SessionRepository,
  session_id: int,
  submission
) -> bool:
  """Remove the submission's source file from stored upload metadata."""
  session_data = session_repo.get_metadata(session_id) or {}
  file_paths = session_data.get("file_paths")
  file_metadata = session_data.get("file_metadata")

  if not isinstance(file_paths, list) or not isinstance(file_metadata, dict):
    return False

  removed_path: Path | None = None
  removed_index: int | None = None

  def matches_submission(path_str: str) -> bool:
    metadata = file_metadata.get(path_str)
    if not isinstance(metadata, dict):
      return False
    if submission.file_hash and metadata.get("hash") == submission.file_hash:
      return True
    if submission.original_filename and metadata.get(
      "original_filename") == submission.original_filename:
      return True
    return False

  for index, path_str in enumerate(file_paths):
    if not isinstance(path_str, str):
      continue
    if matches_submission(path_str):
      removed_path = Path(path_str)
      removed_index = index
      break

  if removed_path is None or removed_index is None:
    return False

  del file_paths[removed_index]
  file_metadata.pop(str(removed_path), None)

  temp_dir_raw = session_data.get("temp_dir")
  if isinstance(temp_dir_raw, str) and temp_dir_raw.strip():
    temp_dir = Path(temp_dir_raw)
    try:
      if removed_path.exists() and removed_path.is_relative_to(temp_dir):
        removed_path.unlink()
    except AttributeError:
      try:
        removed_path.resolve().relative_to(temp_dir.resolve())
        if removed_path.exists():
          removed_path.unlink()
      except Exception:
        pass
    except Exception:
      log.warning(
        "Failed to remove uploaded file for deleted submission %s",
        submission.id,
        exc_info=True
      )

  session_repo.update_metadata(session_id, session_data)
  return True


def _parse_bool_metadata_value(raw_value: object, *, default: bool) -> bool:
  if raw_value is None:
    return default
  if isinstance(raw_value, bool):
    return raw_value
  if isinstance(raw_value, str):
    normalized = raw_value.strip().lower()
    if normalized in ("1", "true", "t", "yes", "y", "on"):
      return True
    if normalized in ("0", "false", "f", "no", "n", "off", ""):
      return False
    return default
  return bool(raw_value)


def session_to_response(session: GradingSession) -> SessionResponse:
  response = SessionResponse.model_validate(session)
  is_mock = bool(session.metadata and session.metadata.get("mock_roster"))
  ai_enabled = True
  if session.metadata and "ai_name_extraction" in session.metadata:
    ai_enabled = bool(session.metadata.get("ai_name_extraction"))
  qr_scan_enabled = DEFAULT_QR_SCAN_ENABLED
  qr_scan_max_dpi = DEFAULT_QR_SCAN_MAX_DPI
  llm_blank_detection_enabled = False
  if session.metadata:
    if QR_SCAN_ENABLED_KEY in session.metadata:
      qr_scan_enabled = _parse_bool_metadata_value(
        session.metadata.get(QR_SCAN_ENABLED_KEY),
        default=DEFAULT_QR_SCAN_ENABLED
      )
    raw_qr_scan_max_dpi = session.metadata.get(QR_SCAN_MAX_DPI_KEY)
    if isinstance(raw_qr_scan_max_dpi, int):
      qr_scan_max_dpi = raw_qr_scan_max_dpi
    llm_blank_detection_enabled = _parse_bool_metadata_value(
      session.metadata.get(LLM_BLANK_DETECTION_ENABLED_KEY), default=False)
  session_name = None
  if session.metadata and session.metadata.get("session_name"):
    session_name = session.metadata.get("session_name")
  return response.model_copy(update={
    "mock_roster": is_mock,
    "ai_name_extraction": ai_enabled,
    "session_name": session_name,
    "qr_scan_enabled": qr_scan_enabled,
    "qr_scan_max_dpi": qr_scan_max_dpi,
    "llm_blank_detection_enabled": llm_blank_detection_enabled
  })


@router.get("/mock-roster-enabled")
async def get_mock_roster_enabled(
  current_user: dict = Depends(get_current_user)
):
  return {"enabled": mock_roster_enabled()}


@router.post("", response_model=SessionResponse)
async def create_session(
  session: SessionCreate,
  current_user: dict = Depends(require_instructor)
):
  """Create a new grading session (instructor only)"""
  repo = SessionRepository()

  if session.use_mock_roster and not mock_roster_enabled():
    raise HTTPException(
      status_code=400,
      detail=f"Mock roster sessions are disabled. Set {MOCK_ROSTER_ENV}=true to enable."
    )
  if session.qr_scan_max_dpi not in PRESCAN_DPI_STEPS:
    valid = ", ".join(str(dpi) for dpi in PRESCAN_DPI_STEPS)
    raise HTTPException(
      status_code=400,
      detail=f"qr_scan_max_dpi must be one of: {valid}"
    )

  # Create domain object
  metadata = {
    QR_SCAN_ENABLED_KEY: bool(session.qr_scan_enabled),
    QR_SCAN_MAX_DPI_KEY: int(session.qr_scan_max_dpi),
    LLM_BLANK_DETECTION_ENABLED_KEY: bool(session.llm_blank_detection_enabled),
  }
  if not session.use_mock_roster:
    metadata["canvas_target_url"] = configured_canvas_url()
  if session.use_mock_roster or not session.use_ai_name_extraction:
    metadata["mock_roster"] = bool(session.use_mock_roster)
    metadata["ai_name_extraction"] = bool(session.use_ai_name_extraction)
  if session.session_name:
    metadata["session_name"] = session.session_name
  new_session = GradingSession(
    id=0,  # Will be set by DB
    assignment_id=session.assignment_id,
    assignment_name=session.assignment_name,
    course_id=session.course_id,
    course_name=session.course_name,
    status=DomainSessionStatus.PREPROCESSING,
    canvas_points=session.canvas_points,
    use_prod_canvas=session.use_prod_canvas,
    metadata=metadata,
    created_at=datetime.now(),
    updated_at=datetime.now(),
    total_exams=0,
    processed_exams=0,
    matched_exams=0,
    processing_message=None
  )

  created_session = repo.create(new_session)
  return session_to_response(created_session)


@router.get("/{session_id}", response_model=SessionResponse)
async def get_session(
  session_id: int,
  current_user: dict = Depends(require_session_access())
):
  """Get session details (requires session access)"""
  from ..repositories import SessionRepository

  repo = SessionRepository()
  session = repo.get_by_id(session_id)

  if not session:
    raise HTTPException(status_code=404, detail="Session not found")

  # Convert domain model to API response model
  return session_to_response(session)


@router.get("/{session_id}/quiz-yaml")
async def get_quiz_yaml_status(
  session_id: int,
  current_user: dict = Depends(require_session_access())
):
  """Get quiz YAML status for a session (requires session access)."""
  session_repo = SessionRepository()
  if not session_repo.exists(session_id):
    raise HTTPException(status_code=404, detail="Session not found")

  metadata = session_repo.get_metadata(session_id) or {}
  yaml_text = metadata.get(QUIZ_YAML_TEXT_KEY)
  has_yaml = isinstance(yaml_text, str) and bool(yaml_text.strip())

  yaml_ids = metadata.get(QUIZ_YAML_IDS_KEY) or []
  doc_count = metadata.get(QUIZ_YAML_DOC_COUNT_KEY)
  if has_yaml and (not isinstance(yaml_ids, list) or doc_count is None):
    parsed_doc_count, parsed_yaml_ids = _parse_quiz_yaml_text(yaml_text)
    yaml_ids = parsed_yaml_ids
    doc_count = parsed_doc_count

  return {
    "has_quiz_yaml": has_yaml,
    "filename": metadata.get(QUIZ_YAML_FILENAME_KEY),
    "yaml_ids": yaml_ids if isinstance(yaml_ids, list) else [],
    "doc_count": doc_count,
    "uploaded_at": metadata.get(QUIZ_YAML_UPLOADED_AT_KEY)
  }


@router.post("/{session_id}/quiz-yaml")
async def upload_quiz_yaml(
  session_id: int,
  yaml_file: UploadFile = File(...),
  current_user: dict = Depends(require_instructor)
):
  """Upload quiz YAML used for regenerating YAML-based QR questions (instructor only)."""
  session_repo = SessionRepository()
  if not session_repo.exists(session_id):
    raise HTTPException(status_code=404, detail="Session not found")

  filename = (yaml_file.filename or "").strip()
  if not filename.lower().endswith((".yaml", ".yml")):
    raise HTTPException(status_code=400,
                        detail="Quiz YAML must be a .yaml or .yml file")

  raw_bytes = await yaml_file.read()
  if not raw_bytes:
    raise HTTPException(status_code=400, detail="Uploaded YAML file is empty")

  try:
    yaml_text = raw_bytes.decode("utf-8")
  except UnicodeDecodeError:
    raise HTTPException(status_code=400,
                        detail="Quiz YAML must be UTF-8 encoded text")

  doc_count, yaml_ids = _parse_quiz_yaml_text(yaml_text)

  metadata = session_repo.get_metadata(session_id) or {}
  metadata[QUIZ_YAML_TEXT_KEY] = yaml_text
  metadata[QUIZ_YAML_FILENAME_KEY] = filename
  metadata[QUIZ_YAML_IDS_KEY] = yaml_ids
  metadata[QUIZ_YAML_DOC_COUNT_KEY] = doc_count
  metadata[QUIZ_YAML_UPLOADED_AT_KEY] = datetime.now().isoformat(timespec="seconds")
  session_repo.update_metadata(session_id, metadata)

  return {
    "status": "uploaded",
    "session_id": session_id,
    "filename": filename,
    "yaml_ids": yaml_ids,
    "doc_count": doc_count
  }


@router.delete("/{session_id}/quiz-yaml")
async def delete_quiz_yaml(
  session_id: int,
  current_user: dict = Depends(require_instructor)
):
  """Delete stored quiz YAML for a session (instructor only)."""
  session_repo = SessionRepository()
  if not session_repo.exists(session_id):
    raise HTTPException(status_code=404, detail="Session not found")

  metadata = session_repo.get_metadata(session_id) or {}
  removed = False
  for key in (
    QUIZ_YAML_TEXT_KEY,
    QUIZ_YAML_FILENAME_KEY,
    QUIZ_YAML_IDS_KEY,
    QUIZ_YAML_DOC_COUNT_KEY,
    QUIZ_YAML_UPLOADED_AT_KEY,
  ):
    if key in metadata:
      removed = True
      metadata.pop(key, None)

  session_repo.update_metadata(session_id, metadata)

  return {
    "status": "deleted" if removed else "not_found",
    "session_id": session_id
  }


@router.patch("/{session_id}/status")
async def update_session_status(
  session_id: int,
  status_update: SessionStatusChange,
  current_user: dict = Depends(require_session_access())
):
  """Update session status (requires session access)"""
  from ..repositories import SessionRepository, ProblemRepository, FeedbackTagRepository
  from ..domain.common import SessionStatus as DomainSessionStatus

  repo = SessionRepository()

  # Verify session exists
  if not repo.exists(session_id):
    raise HTTPException(status_code=404, detail="Session not found")

  # Update status using repository
  # Convert API enum to domain enum
  domain_status = DomainSessionStatus(status_update.status.value)
  repo.update_status(session_id, domain_status)

  # If transitioning to 'ready', create default feedback tags for all problems
  if domain_status == DomainSessionStatus.READY:
    problem_repo = ProblemRepository()
    tag_repo = FeedbackTagRepository()

    # Get all distinct problem numbers in this session
    problem_numbers = problem_repo.get_distinct_problem_numbers(session_id)

    # Create default "Show work" tag for each problem
    for problem_num in problem_numbers:
      try:
        tag_repo.create(
          session_id=session_id,
          problem_number=problem_num,
          short_name="Show work",
          comment_text="Please show your work, it helps me find partial credit."
        )
      except Exception as e:
        # Tag might already exist (e.g., if re-importing session) - that's okay, skip it
        import logging
        log = logging.getLogger(__name__)
        log.debug(f"Skipped creating default tag for problem {problem_num}: {e}")

  return {
    "status": "updated",
    "session_id": session_id,
    "new_status": status_update.status
  }


@router.get("", response_model=List[SessionResponse])
async def list_sessions(current_user: dict = Depends(get_current_user)):
  """List grading sessions (instructors see all, TAs see only assigned)"""
  repo = SessionRepository()

  # Instructors see all sessions
  if current_user["role"] == "instructor":
    sessions = repo.list_all()
  else:
    # TAs only see sessions they're assigned to
    from ..repositories.session_assignment_repository import SessionAssignmentRepository
    assignment_repo = SessionAssignmentRepository()
    assigned_session_ids = assignment_repo.get_assigned_sessions(current_user["user_id"])
    sessions = [repo.get_by_id(sid) for sid in assigned_session_ids]
    sessions = [s for s in sessions if s is not None]  # Filter out None values

  return [session_to_response(session) for session in sessions]


@router.get("/{session_id}/stats", response_model=SessionStatsResponse)
async def get_session_stats(
  session_id: int,
  section: Optional[str] = None,
  current_user: dict = Depends(require_session_access())
):
  """Get grading statistics for a session (requires session access)"""
  import statistics
  import logging

  problem_repo = ProblemRepository()
  metadata_repo = ProblemMetadataRepository()
  section_lookup, _ = _cached_canvas_section_lookup(session_id, current_user["user_id"])
  section_user_ids = _canvas_user_ids_for_section(section_lookup, section)
  log = logging.getLogger(__name__)

  # Get overall stats
  overall_stats = problem_repo.get_session_overall_stats(
    session_id,
    canvas_user_ids=section_user_ids,
  )
  if overall_stats["total_problems"] == 0:
    session_repo = SessionRepository()
    if not session_repo.exists(session_id):
      raise HTTPException(status_code=404, detail="Session not found")
    return SessionStatsResponse(
      session_id=session_id,
      total_submissions=0,
      total_problems=0,
      problems_graded=0,
      problems_remaining=0,
      progress_percentage=0,
      problem_stats=[],
    )

  total_submissions = overall_stats["total_submissions"]
  total_problems = overall_stats["total_problems"]
  problems_graded = overall_stats["problems_graded"]
  problems_remaining = total_problems - problems_graded
  progress = (problems_graded / total_problems * 100) if total_problems > 0 else 0

  # Get per-problem stats
  problem_numbers = problem_repo.get_distinct_problem_numbers(
    session_id,
    canvas_user_ids=section_user_ids,
  )
  problem_stats = []

  for problem_num in problem_numbers:
    # Get scores and blank count
    scores, num_blank = problem_repo.get_problem_scores_and_blanks(
      session_id,
      problem_num,
      canvas_user_ids=section_user_ids,
    )

    # Get max_points for this problem (default to 8 if not set)
    max_points = metadata_repo.get_max_points(session_id, problem_num)
    if max_points is None:
      max_points = 8.0

    # Get counts
    counts = problem_repo.get_counts_for_problem_number(
      session_id,
      problem_num,
      canvas_user_ids=section_user_ids,
    )
    manual_blank_counts = problem_repo.get_manual_blank_counts_for_problem_number(
      session_id,
      problem_num,
      canvas_user_ids=section_user_ids,
    )
    num_total = counts["total"]
    num_graded = counts["graded"]
    num_blank_ungraded = manual_blank_counts["ungraded_manual_blank"]
    num_blank_total = num_blank + num_blank_ungraded

    # Keep detailed per-problem stats at DEBUG to avoid INFO log noise.
    log.debug(
      f"[STATS] Problem {problem_num}: total={num_total}, graded={num_graded}, "
      f"manual_blank_ungraded={num_blank_ungraded}, manual_blank_total={num_blank_total}"
    )

    # Calculate statistics
    avg_score = statistics.mean(scores) if scores else None
    min_score = min(scores) if scores else None
    max_score = max(scores) if scores else None
    median_score = statistics.median(scores) if scores else None
    stddev_score = statistics.stdev(scores) if len(scores) > 1 else None

    # Calculate normalized mean and stddev (0-1 scale based on max_points)
    mean_normalized = None
    stddev_normalized = None
    if avg_score is not None and max_points is not None and max_points > 0:
      mean_normalized = avg_score / max_points
    if stddev_score is not None and max_points is not None and max_points > 0:
      stddev_normalized = stddev_score / max_points

    # Calculate percentage blank
    pct_blank = (num_blank / num_graded * 100) if num_graded > 0 else None

    problem_stats.append(
      ProblemStatsResponse(
        problem_number=problem_num,
        avg_score=avg_score,
        min_score=min_score,
        max_score=max_score,
        median_score=median_score,
        stddev_score=stddev_score,
        mean_normalized=mean_normalized,
        stddev_normalized=stddev_normalized,
        pct_blank=pct_blank,
        num_blank=num_blank,
        num_blank_ungraded=num_blank_ungraded,
        num_predicted_blank_remaining=max(
          (num_total - num_graded) - counts["ungraded_likely_nonblank"], 0),
        num_ai_blank=counts["ai_blank"],
        num_ai_analyzed=counts["ai_analyzed"],
        num_ai_blank_remaining=counts["ungraded_ai_blank"],
        num_ai_analyzed_remaining=counts["ungraded_ai_analyzed"],
        pct_ai_blank=(counts["ai_blank"] / num_total * 100
                      if counts["ai_analyzed"] and num_total else None),
        pct_ai_blank_remaining=(counts["ungraded_ai_blank"] / (num_total - num_graded) * 100
                                if counts["ungraded_ai_analyzed"] and num_total > num_graded else None),
        num_graded=num_graded,
        num_total=num_total,
        max_points=max_points,
      ))

  ai_blank = sum(ps.num_ai_blank for ps in problem_stats)
  ai_analyzed = sum(ps.num_ai_analyzed for ps in problem_stats)
  ai_blank_remaining = sum(ps.num_ai_blank_remaining for ps in problem_stats)
  ai_analyzed_remaining = sum(ps.num_ai_analyzed_remaining for ps in problem_stats)
  return SessionStatsResponse(
    num_ai_blank=ai_blank,
    num_ai_analyzed=ai_analyzed,
    num_ai_blank_remaining=ai_blank_remaining,
    num_ai_analyzed_remaining=ai_analyzed_remaining,
    pct_ai_blank=ai_blank / total_problems * 100 if ai_analyzed else None,
    pct_ai_blank_remaining=(ai_blank_remaining / problems_remaining * 100
                            if ai_analyzed_remaining and problems_remaining else None),
    session_id=session_id,
    total_submissions=total_submissions,
    total_problems=total_problems,
    problems_graded=problems_graded,
    problems_remaining=problems_remaining,
    progress_percentage=progress,
    problem_stats=problem_stats,
  )


@router.get("/{session_id}/problem-numbers")
async def get_problem_numbers(
  session_id: int,
  current_user: dict = Depends(require_session_access())
):
  """Get list of distinct problem numbers for a session (requires session access)"""
  repo = ProblemRepository()
  problem_numbers = repo.get_distinct_problem_numbers(session_id)
  return {"problem_numbers": problem_numbers}


@router.get("/{session_id}/student-scores")
async def get_student_scores(
  session_id: int,
  section: Optional[str] = None,
  current_user: dict = Depends(require_session_access())
):
  """Get aggregated scores for all students in a session (requires session access)"""
  submission_repo = SubmissionRepository()
  section_lookup, section_values = _cached_canvas_section_lookup(session_id, current_user["user_id"])
  section_user_ids = _canvas_user_ids_for_section(section_lookup, section)
  students = submission_repo.get_student_scores(
    session_id,
    canvas_user_ids=section_user_ids,
    section_lookup=section_lookup,
  )
  return {
    "students": students,
    "available_sections": section_values,
  }


@router.get("/{session_id}/submissions/{submission_id}/exam-pdf")
async def get_submission_exam_pdf(
  session_id: int,
  submission_id: int,
  current_user: dict = Depends(require_session_access())
):
  """Stream the full exam PDF for one submission (requires session access)."""
  submission_repo = SubmissionRepository()
  submission = submission_repo.get_by_id(submission_id)

  if not submission or submission.session_id != session_id:
    raise HTTPException(status_code=404,
                        detail="Submission not found in this session")

  if not submission.exam_pdf_data:
    raise HTTPException(status_code=404, detail="Exam PDF not available")

  try:
    pdf_bytes = base64.b64decode(submission.exam_pdf_data)
  except Exception as exc:
    raise HTTPException(status_code=500,
                        detail="Stored exam PDF could not be decoded") from exc

  filename = submission.original_filename or f"submission-{submission_id}.pdf"
  safe_filename = filename.replace('"', "")

  return StreamingResponse(
    io.BytesIO(pdf_bytes),
    media_type="application/pdf",
    headers={
      "Content-Disposition": f'inline; filename="{safe_filename}"'
    })


@router.delete("/{session_id}/submissions/{submission_id}")
async def delete_submission(
  session_id: int,
  submission_id: int,
  current_user: dict = Depends(require_instructor)
):
  """Delete one submission and its problems from a session (instructor only)."""
  with with_transaction() as repos:
    submission = repos.submissions.get_by_id(submission_id)
    if not submission or submission.session_id != session_id:
      raise HTTPException(status_code=404,
                          detail="Submission not found in this session")

    _remove_submission_upload_metadata(repos.sessions, session_id, submission)
    repos.problems.delete_by_submission(submission_id)
    deleted_count = repos.submissions.delete_by_id(submission_id)

    if deleted_count == 0:
      raise HTTPException(status_code=404,
                          detail="Submission not found in this session")

    remaining_submissions = repos.submissions.get_by_session_lightweight(session_id)
    matched_count = sum(1 for sub in remaining_submissions
                        if sub.canvas_user_id is not None)
    repos.sessions.update_progress(session_id,
                                   total=len(remaining_submissions),
                                   processed=len(remaining_submissions),
                                   matched=matched_count)
    repos.problem_stats.delete_by_session(session_id)

  update_problem_stats(session_id)

  return {
    "status": "deleted",
    "session_id": session_id,
    "submission_id": submission_id,
  }


@router.get("/{session_id}/submissions/{submission_id}/problems")
async def get_submission_problems(
  session_id: int,
  submission_id: int,
  current_user: dict = Depends(require_session_access())
):
  """Get all problems for a specific submission (requires session access)"""
  from ..models import ProblemResponse

  submission_repo = SubmissionRepository()
  submission = submission_repo.get_by_id(submission_id)

  if not submission or submission.session_id != session_id:
    raise HTTPException(status_code=404,
                        detail="Submission not found in this session")

  pdf_base64 = submission.exam_pdf_data

  # Get all problems for this submission
  problem_repo = ProblemRepository()
  problems_list = problem_repo.get_by_submission(submission_id)

  problems = []
  from ..services.problem_service import ProblemService
  problem_service = ProblemService()

  for problem in problems_list:
    # Extract image from PDF using region coords
    region_coords = problem.region_coords
    start_page = region_coords["page_number"]
    start_y = region_coords["region_y_start"]
    end_page = region_coords.get("end_page_number", start_page)
    end_y = region_coords["region_y_end"]

    try:
      problem_image_base64 = problem_service.extract_image_from_pdf_data(
        pdf_base64,
        start_page,
        start_y,
        end_y,
        end_page,
        end_y,
        region_y_start_pct=region_coords.get("region_y_start_pct"),
        region_y_end_pct=region_coords.get("region_y_end_pct"),
        end_region_y_pct=region_coords.get("end_region_y_pct"),
        page_transforms=region_coords.get("page_transforms"),
        dpi=150)
    except Exception as e:
      import logging
      log = logging.getLogger(__name__)
      log.error(f"Failed to extract image for problem {problem.id}: {e}")
      problem_image_base64 = ""

    problems.append(
      ProblemResponse(
        id=problem.id,
        problem_number=problem.problem_number,
        submission_id=problem.submission_id,
        image_data=problem_image_base64,
        score=problem.score,
        feedback=_display_feedback(problem),
        response_specific_feedback=problem.feedback,
        graded=problem.graded,
        is_blank=problem.is_blank,
        blank_confidence=problem.blank_confidence,
        blank_method=problem.blank_method,
        blank_reasoning=problem.blank_reasoning,
        current_index=0,  # Not applicable for this endpoint
        total_count=0,  # Not applicable for this endpoint
        ungraded_blank=0,  # Not applicable for this endpoint
        ungraded_nonblank=0,  # Not applicable for this endpoint
        has_qr_data=False  # Not needed for debug view
      ))

  return problems


@router.get("/{session_id}/canvas-info")
async def get_canvas_info(
  session_id: int,
  current_user: dict = Depends(require_session_access())
):
  """Get Canvas course and assignment information (requires session access)"""
  repo = SessionRepository()
  session = repo.get_by_id(session_id)

  if not session:
    raise HTTPException(status_code=404, detail="Session not found")

  if session.metadata and session.metadata.get("mock_roster"):
    return {
      "course_id": session.course_id,
      "course_name": session.course_name,
      "assignment_id": session.assignment_id,
      "assignment_name": session.assignment_name,
      "canvas_url": "",
      "environment": "mock"
    }

  use_prod = session.use_prod_canvas
  try:
    canvas = _canvas_for_user(current_user["user_id"], use_prod=use_prod)

    # Confirm the saved credential can access the session's Canvas target.
    course = canvas.get_course(session.course_id)
    assignment = course.get_assignment(session.assignment_id)

    # Get base URL from Canvas interface
    # Remove trailing slash and /api/v1 if present
    base_url = str(canvas.canvas._Canvas__requester.base_url)
    if base_url.endswith('/api/v1'):
      base_url = base_url[:-7]
    base_url = base_url.rstrip('/')

    # Construct Canvas URL
    canvas_url = f"{base_url}/courses/{session.course_id}/assignments/{session.assignment_id}"
  except Exception as exc:
    log.warning("Canvas target validation failed for session %s: %s",
                session_id, exc, exc_info=True)
    if (session.metadata or {}).get("canvas_target_url") == configured_canvas_url():
      problem = canvas_key_problem(exc, current_user["user_id"])
      if problem:
        raise HTTPException(status_code=problem.status_code, detail=problem.message) from exc
      raise HTTPException(status_code=502, detail=(
        "Could not access this Canvas target. Check that your Canvas API key is correct and has access to the course and assignment."
      )) from exc
    canvas_url = ""

  return {
    "course_id": session.course_id,
    "course_name": session.course_name,
    "assignment_id": session.assignment_id,
    "assignment_name": session.assignment_name,
    "canvas_url": canvas_url,
    "environment": "configured",
    "configured_canvas_url": configured_canvas_url(),
    "target_confirmed": (session.metadata or {}).get("canvas_target_url") == configured_canvas_url(),
  }


@router.put("/{session_id}/canvas-config")
async def update_canvas_config(
  session_id: int,
  course_id: int,
  assignment_id: int,
  use_prod: bool = False,
  confirmed_canvas_url: str = "",
  current_user: dict = Depends(require_instructor)
):
  """Update Canvas configuration for a session (instructor only)"""
  session_repo = SessionRepository()
  session = session_repo.get_by_id(session_id)
  if not session:
    raise HTTPException(status_code=404, detail="Session not found")
  if session.metadata and session.metadata.get("mock_roster"):
    raise HTTPException(
      status_code=400,
      detail="Mock roster sessions cannot update Canvas configuration."
    )

  if confirmed_canvas_url.rstrip("/") != configured_canvas_url():
    raise HTTPException(status_code=409, detail="Confirm the current Canvas URL before saving the target.")

  try:
    # Get course and assignment details from Canvas
    canvas_interface = _canvas_for_user(current_user["user_id"], use_prod=use_prod)
    course = canvas_interface.get_course(course_id)
    assignment = course.get_assignment(assignment_id)

    repo = SessionRepository()
    session = repo.get_by_id(session_id)
    if not session:
      raise HTTPException(status_code=404, detail="Session not found")

    # Update session fields
    session.course_id = course_id
    session.course_name = course.name
    session.assignment_id = assignment_id
    session.assignment_name = assignment.name
    session.use_prod_canvas = use_prod
    session.metadata = session.metadata or {}
    session.metadata["canvas_target_url"] = configured_canvas_url()
    repo.update(session)

    return {
      "status": "updated",
      "course_id": course_id,
      "course_name": course.name,
      "assignment_id": assignment_id,
      "assignment_name": assignment.name,
      "environment": "configured"
    }

  except HTTPException:
    raise
  except Exception as exc:
    log.warning("Canvas target update failed for session %s: %s",
                session_id, exc, exc_info=True)
    problem = canvas_key_problem(exc, current_user["user_id"])
    if problem:
      raise HTTPException(status_code=problem.status_code, detail=problem.message) from exc
    environment = "production" if use_prod else "development"
    raise HTTPException(
      status_code=502,
      detail=(
        f"Could not access the selected {environment} Canvas target. "
        "Check that your Canvas API key is correct and has access to the course and assignment."
      ),
    ) from exc


@router.get("/{session_id}/problem-max-points-all")
async def get_all_problem_max_points(
  session_id: int,
  current_user: dict = Depends(require_session_access())
):
  """Get max points for all problems in a session (requires session access)"""
  session_repo = SessionRepository()
  if not session_repo.exists(session_id):
    raise HTTPException(status_code=404, detail="Session not found")

  metadata_repo = ProblemMetadataRepository()
  max_points = metadata_repo.get_all_max_points(session_id)

  return {"max_points": max_points}


@router.put("/{session_id}/problem-max-points")
async def update_problem_max_points(
  session_id: int,
  problem_number: int,
  max_points: float,
  current_user: dict = Depends(require_session_access())
):
  """Update max points for a specific problem number in a session (requires session access)"""
  session_repo = SessionRepository()
  if not session_repo.exists(session_id):
    raise HTTPException(status_code=404, detail="Session not found")
  if max_points < 0 or max_points > 100:
    raise HTTPException(status_code=400,
                        detail="max_points must be between 0 and 100")

  # Update metadata
  metadata_repo = ProblemMetadataRepository()
  metadata_repo.upsert_max_points(session_id, problem_number, max_points)

  # Update all existing problems with this number
  problem_repo = ProblemRepository()
  problems_updated = problem_repo.update_max_points_bulk(
    session_id, problem_number, max_points)

  return {
    "status": "updated",
    "session_id": session_id,
    "problem_number": problem_number,
    "max_points": max_points,
    "problems_updated": problems_updated
  }


@router.get("/{session_id}/subjective-settings/{problem_number}")
async def get_subjective_settings(
  session_id: int,
  problem_number: int,
  current_user: dict = Depends(require_session_access())
):
  """Get per-problem subjective grading settings and current triage counts."""
  session_repo = SessionRepository()
  if not session_repo.exists(session_id):
    raise HTTPException(status_code=404, detail="Session not found")

  metadata_repo = ProblemMetadataRepository()
  triage_repo = SubjectiveTriageRepository()
  problem_repo = ProblemRepository()

  grading_mode = metadata_repo.get_grading_mode(session_id, problem_number)
  buckets = _normalized_subjective_buckets(
    metadata_repo.get_subjective_buckets(session_id, problem_number)
  )

  counts = problem_repo.get_counts_for_problem_number(session_id, problem_number)
  triaged_count = triage_repo.count_ungraded_for_problem_number(
    session_id, problem_number
  )
  finalized_count = triage_repo.count_graded_for_problem_number(
    session_id, problem_number
  )
  untriaged_count = max((counts["total"] - counts["graded"]) - triaged_count, 0)
  bucket_usage = triage_repo.get_bucket_counts(session_id, problem_number)

  return {
    "problem_number": problem_number,
    "grading_mode": grading_mode,
    "buckets": buckets,
    "total_count": counts["total"],
    "graded_count": counts["graded"],
    "triaged_count": triaged_count,
    "finalized_count": finalized_count,
    "untriaged_count": untriaged_count,
    "bucket_usage": bucket_usage
  }


@router.put("/{session_id}/subjective-settings")
async def update_subjective_settings(
  session_id: int,
  request: SubjectiveSettingsUpdate,
  current_user: dict = Depends(require_session_access())
):
  """Update per-problem subjective grading mode and bucket configuration."""
  session_repo = SessionRepository()
  if not session_repo.exists(session_id):
    raise HTTPException(status_code=404, detail="Session not found")

  metadata_repo = ProblemMetadataRepository()
  triage_repo = SubjectiveTriageRepository()
  problem_repo = ProblemRepository()

  grading_mode = request.grading_mode
  buckets = _normalized_subjective_buckets(
    [bucket.model_dump() for bucket in request.buckets]
  )

  used_bucket_ids = set(
    triage_repo.get_used_bucket_ids(session_id, request.problem_number)
  )
  configured_bucket_ids = {bucket["id"] for bucket in buckets}
  if grading_mode == "tag":
    used_tag_ids = set()
    for signature in used_bucket_ids:
      used_tag_ids.update(_signature_tag_ids(signature))
    missing_used_ids = sorted(used_tag_ids - configured_bucket_ids)
  else:
    missing_used_ids = sorted(used_bucket_ids - configured_bucket_ids)
  if missing_used_ids:
    missing_label = "tags" if grading_mode == "tag" else "buckets"
    raise HTTPException(
      status_code=400,
      detail=(
        f"Cannot remove {missing_label} with active triaged responses. "
        f"Still in use: {', '.join(missing_used_ids)}"
      )
    )

  metadata_repo.upsert_subjective_settings(
    session_id,
    request.problem_number,
    grading_mode,
    buckets
  )

  counts = problem_repo.get_counts_for_problem_number(session_id, request.problem_number)
  triaged_count = triage_repo.count_ungraded_for_problem_number(
    session_id, request.problem_number
  )
  finalized_count = triage_repo.count_graded_for_problem_number(
    session_id, request.problem_number
  )
  untriaged_count = max((counts["total"] - counts["graded"]) - triaged_count, 0)
  bucket_usage = triage_repo.get_bucket_counts(session_id, request.problem_number)

  return {
    "status": "updated",
    "session_id": session_id,
    "problem_number": request.problem_number,
    "grading_mode": grading_mode,
    "buckets": buckets,
    "total_count": counts["total"],
    "graded_count": counts["graded"],
    "triaged_count": triaged_count,
    "finalized_count": finalized_count,
    "untriaged_count": untriaged_count,
    "bucket_usage": bucket_usage
  }


@router.post("/{session_id}/subjective-finalize")
async def finalize_subjective_scores(
  session_id: int,
  request: SubjectiveFinalizeRequest,
  current_user: dict = Depends(require_session_access())
):
  """Apply numeric scores to all triaged responses for one subjective problem."""
  session_repo = SessionRepository()
  if not session_repo.exists(session_id):
    raise HTTPException(status_code=404, detail="Session not found")

  problem_repo = ProblemRepository()
  metadata_repo = ProblemMetadataRepository()
  triage_repo = SubjectiveTriageRepository()

  grading_mode = metadata_repo.get_grading_mode(session_id, request.problem_number)
  if not _is_grouping_mode(grading_mode):
    raise HTTPException(
      status_code=400,
      detail="Finalize is only available when grading mode is subjective or tag"
    )

  counts = problem_repo.get_counts_for_problem_number(session_id, request.problem_number)
  default_feedback_row = metadata_repo.get_default_feedback(
    session_id, request.problem_number
  )
  default_feedback = default_feedback_row[0] if default_feedback_row else None
  triaged_count = triage_repo.count_ungraded_for_problem_number(
    session_id, request.problem_number
  )
  untriaged_count = max((counts["total"] - counts["graded"]) - triaged_count, 0)
  if untriaged_count > 0:
    raise HTTPException(
      status_code=400,
      detail=(
        "Cannot finalize grouping until all responses are bucketed/tagged. "
        f"{untriaged_count} responses remain untriaged."
      )
    )

  bucket_problem_ids = triage_repo.get_ungraded_problem_ids_by_bucket(
    session_id, request.problem_number
  )
  active_bucket_ids = sorted(
    [bucket_id for bucket_id, ids in bucket_problem_ids.items() if ids]
  )
  if not active_bucket_ids:
    raise HTTPException(
      status_code=400,
      detail="No triaged responses remain to finalize for this problem."
    )

  provided_scores = {
    score.bucket_id: score for score in request.bucket_scores
  }
  missing_bucket_scores = sorted(
    [bucket_id for bucket_id in active_bucket_ids if bucket_id not in provided_scores]
  )
  if missing_bucket_scores:
    raise HTTPException(
      status_code=400,
      detail=(
        "Missing score assignments for active buckets: "
        f"{', '.join(missing_bucket_scores)}"
      )
    )

  graded_updates = []
  total_graded_now = 0
  with with_transaction() as repos:
    for bucket_id in active_bucket_ids:
      problem_ids = bucket_problem_ids.get(bucket_id, [])
      if not problem_ids:
        continue
      bucket_score = provided_scores[bucket_id]
      raw_score = bucket_score.score
      is_dash_blank = isinstance(raw_score, str) and raw_score.strip() == "-"

      if is_dash_blank:
        score_value = 0.0
      else:
        try:
          score_value = float(raw_score)
        except (TypeError, ValueError):
          raise HTTPException(
            status_code=400,
            detail=(
              f"Invalid score value for bucket '{bucket_id}': "
              f"{raw_score}. Use a number or '-' for blank."
            )
          )

      stored_feedback = join_feedback_parts(bucket_score.feedback)
      visible_feedback = merge_general_feedback(default_feedback, stored_feedback)
      notes_by_problem_id = triage_repo.get_notes_for_problem_ids(problem_ids)
      has_response_specific_notes = any(
        (notes or "").strip() for notes in notes_by_problem_id.values()
      )
      if has_response_specific_notes:
        updated_rows = 0
        for problem_id in problem_ids:
          response_specific_notes = (notes_by_problem_id.get(problem_id) or "").strip()
          per_problem_feedback = join_feedback_parts(
            stored_feedback,
            response_specific_notes
          )
          if is_dash_blank:
            repos.problems.mark_as_blank(problem_id, per_problem_feedback)
          else:
            repos.problems.update_grade(problem_id, score_value, per_problem_feedback)
          updated_rows += 1
      elif is_dash_blank:
        updated_rows = repos.problems.bulk_mark_as_blank(
          problem_ids,
          stored_feedback
        )
      else:
        updated_rows = repos.problems.bulk_grade(
          problem_ids,
          score_value,
          stored_feedback
        )
      total_graded_now += updated_rows
      graded_updates.append({
        "bucket_id": bucket_id,
        "score": "-" if is_dash_blank else score_value,
        "is_blank": is_dash_blank,
        "feedback": visible_feedback,
        "has_response_specific_notes": has_response_specific_notes,
        "count": updated_rows
      })

  update_problem_stats(session_id)

  updated_counts = problem_repo.get_counts_for_problem_number(
    session_id, request.problem_number
  )
  remaining_triaged = triage_repo.count_ungraded_for_problem_number(
    session_id, request.problem_number
  )
  finalized_count = triage_repo.count_graded_for_problem_number(
    session_id, request.problem_number
  )

  return {
    "status": "finalized",
    "session_id": session_id,
    "problem_number": request.problem_number,
    "graded_count": total_graded_now,
    "bucket_updates": graded_updates,
    "problem_counts": updated_counts,
    "remaining_triaged": remaining_triaged,
    "finalized_count": finalized_count
  }


@router.post("/{session_id}/subjective-reopen")
async def reopen_subjective_scores(
  session_id: int,
  request: SubjectiveReopenRequest,
  current_user: dict = Depends(require_session_access())
):
  """Reopen previously finalized subjective scores for one problem number."""
  session_repo = SessionRepository()
  if not session_repo.exists(session_id):
    raise HTTPException(status_code=404, detail="Session not found")

  problem_repo = ProblemRepository()
  metadata_repo = ProblemMetadataRepository()
  triage_repo = SubjectiveTriageRepository()

  grading_mode = metadata_repo.get_grading_mode(session_id, request.problem_number)
  if not _is_grouping_mode(grading_mode):
    raise HTTPException(
      status_code=400,
      detail="Reopen is only available when grading mode is subjective or tag"
    )

  finalized_problem_ids = triage_repo.get_graded_problem_ids_for_problem_number(
    session_id, request.problem_number
  )
  if not finalized_problem_ids:
    raise HTTPException(
      status_code=400,
      detail="No finalized subjective responses were found to reopen."
    )

  with with_transaction() as repos:
    reopened_count = repos.problems.bulk_ungrade(finalized_problem_ids)

  update_problem_stats(session_id)

  counts = problem_repo.get_counts_for_problem_number(session_id, request.problem_number)
  triaged_count = triage_repo.count_ungraded_for_problem_number(
    session_id, request.problem_number
  )
  finalized_count = triage_repo.count_graded_for_problem_number(
    session_id, request.problem_number
  )
  untriaged_count = max((counts["total"] - counts["graded"]) - triaged_count, 0)
  bucket_usage = triage_repo.get_bucket_counts(session_id, request.problem_number)

  return {
    "status": "reopened",
    "session_id": session_id,
    "problem_number": request.problem_number,
    "reopened_count": reopened_count,
    "total_count": counts["total"],
    "graded_count": counts["graded"],
    "triaged_count": triaged_count,
    "finalized_count": finalized_count,
    "untriaged_count": untriaged_count,
    "bucket_usage": bucket_usage
  }


@router.post("/{session_id}/problems/{problem_number}/clear-grades")
async def clear_problem_grades(
  session_id: int,
  problem_number: int,
  current_user: dict = Depends(require_instructor)
):
  """Remove all submitted grades for one problem so it can be regraded."""
  session_repo = SessionRepository()
  if not session_repo.exists(session_id):
    raise HTTPException(status_code=404, detail="Session not found")

  problem_repo = ProblemRepository()
  cleared_count = problem_repo.clear_grades_for_problem_number(
    session_id, problem_number
  )
  update_problem_stats(session_id)

  counts = problem_repo.get_counts_for_problem_number(session_id, problem_number)
  return {
    "status": "grades_cleared",
    "session_id": session_id,
    "problem_number": problem_number,
    "cleared_count": cleared_count,
    "problem_counts": counts
  }


@router.get("/{session_id}/default-feedback/{problem_number}")
async def get_default_feedback(
  session_id: int,
  problem_number: int,
  current_user: dict = Depends(require_session_access())
):
  """Get default feedback for a specific problem number (requires session access)"""
  metadata_repo = ProblemMetadataRepository()
  result = metadata_repo.get_default_feedback(session_id, problem_number)
  if result:
    feedback, threshold = result
  else:
    feedback, threshold = None, None

  return {
    "default_feedback": feedback,
    "default_feedback_threshold": threshold if threshold is not None else 100.0
  }


@router.get("/{session_id}/ai-grading-notes/{problem_number}")
async def get_ai_grading_notes(
  session_id: int,
  problem_number: int,
  current_user: dict = Depends(require_session_access())
):
  """Get AI grading notes for a problem (requires session access)"""
  metadata_repo = ProblemMetadataRepository()
  notes = metadata_repo.get_ai_grading_notes(session_id, problem_number)
  return {"ai_grading_notes": notes}


@router.put("/{session_id}/ai-grading-notes")
async def update_ai_grading_notes(
  session_id: int,
  problem_number: int,
  ai_grading_notes: str = None,
  current_user: dict = Depends(require_instructor)
):
  """Update AI grading notes (instructor only)"""
  metadata_repo = ProblemMetadataRepository()
  notes = ai_grading_notes or ""
  metadata_repo.upsert_ai_grading_notes(session_id, problem_number, notes)
  return {
    "ai_grading_notes": notes
  }


@router.put("/{session_id}/default-feedback")
async def update_default_feedback(
  session_id: int,
  request: Request,
  problem_number: int = None,
  default_feedback: str = None,
  threshold: float = 100.0,
  current_user: dict = Depends(require_session_access())
):
  """Update default feedback for a specific problem number (requires session access)"""
  session_repo = SessionRepository()
  if not session_repo.exists(session_id):
    raise HTTPException(status_code=404, detail="Session not found")

  body_problem_number = None
  body_default_feedback = None
  body_threshold = None
  content_type = request.headers.get("content-type", "")
  if content_type.startswith("application/json"):
    try:
      payload = await request.json()
    except Exception:
      payload = None
    if isinstance(payload, dict):
      body_problem_number = payload.get("problem_number")
      body_default_feedback = payload.get("default_feedback")
      body_threshold = payload.get("threshold")

  if body_problem_number is not None:
    try:
      problem_number = int(body_problem_number)
    except (TypeError, ValueError):
      raise HTTPException(status_code=400, detail="Invalid problem_number")
  if problem_number is None:
    raise HTTPException(status_code=400, detail="problem_number is required")

  if body_default_feedback is not None:
    default_feedback = body_default_feedback
  if body_threshold is not None:
    try:
      threshold = float(body_threshold)
    except (TypeError, ValueError):
      raise HTTPException(status_code=400, detail="Invalid threshold")

  metadata_repo = ProblemMetadataRepository()
  metadata_repo.upsert_default_feedback(session_id, problem_number,
                                        default_feedback, threshold)

  return {
    "status": "updated",
    "session_id": session_id,
    "problem_number": problem_number,
    "default_feedback": default_feedback,
    "threshold": threshold
  }


@router.delete("/{session_id}")
async def delete_session(
  session_id: int,
  current_user: dict = Depends(require_instructor)
):
  """Delete a grading session and all associated data (instructor only)"""
  session_repo = SessionRepository()
  deleted_count = session_repo.delete(session_id)

  if deleted_count == 0:
    raise HTTPException(status_code=404, detail="Session not found")

  return {"status": "deleted", "session_id": session_id}


@router.post("/{session_id}/clone", response_model=SessionResponse)
async def clone_session(
  session_id: int,
  request: SessionCloneRequest,
  current_user: dict = Depends(require_instructor)
):
  """Clone a grading session with optional data clearing (instructor only)"""
  from ..repositories import with_transaction
  from ..domain.submission import Submission
  from ..domain.problem import Problem
  from ..domain.common import SessionStatus as DomainSessionStatus

  with with_transaction() as repos:
    source_session = repos.sessions.get_by_id(session_id)
    if not source_session:
      raise HTTPException(status_code=404, detail="Session not found")

    metadata = dict(source_session.metadata) if source_session.metadata else {}
    metadata["session_name"] = request.new_name

    new_session = GradingSession(
      id=0,
      assignment_id=source_session.assignment_id,
      assignment_name=source_session.assignment_name,
      course_id=source_session.course_id,
      course_name=source_session.course_name,
      status=DomainSessionStatus.READY,
      created_at=datetime.now(),
      updated_at=datetime.now(),
      canvas_points=source_session.canvas_points,
      metadata=metadata,
      total_exams=0,
      processed_exams=0,
      matched_exams=0,
      processing_message="Cloned session",
      use_prod_canvas=source_session.use_prod_canvas
    )

    created_session = repos.sessions.create(new_session)

    submissions_list = repos.submissions.get_by_session(session_id)
    submission_map = {}
    new_submissions = []
    matched_count = 0

    for sub in submissions_list:
      if sub.canvas_user_id is not None:
        matched_count += 1
      new_submissions.append(
        Submission(
          id=0,
          session_id=created_session.id,
          document_id=sub.document_id,
          approximate_name=sub.approximate_name,
          name_image_data=sub.name_image_data,
          student_name=sub.student_name,
          display_name=sub.display_name,
          canvas_user_id=sub.canvas_user_id,
          page_mappings=sub.page_mappings,
          total_score=None if request.clear_scores else sub.total_score,
          graded_at=None if request.clear_scores else sub.graded_at,
          file_hash=sub.file_hash,
          original_filename=sub.original_filename,
          exam_pdf_data=sub.exam_pdf_data
        ))

    created_subs = repos.submissions.bulk_create(new_submissions)
    for old_sub, new_sub in zip(submissions_list, created_subs):
      submission_map[old_sub.id] = new_sub.id

    source_metadata = repos.metadata.list_by_session(session_id)
    source_default_feedback_by_problem = {
      row["problem_number"]: row.get("default_feedback")
      for row in source_metadata
      if isinstance(row, dict)
    }

    new_problems = []
    for old_sub in submissions_list:
      problems_list = repos.problems.get_by_submission(old_sub.id)
      for prob in problems_list:
        new_problems.append(
          Problem(
            id=0,
            session_id=created_session.id,
            submission_id=submission_map[old_sub.id],
            problem_number=prob.problem_number,
            score=None if request.clear_scores else prob.score,
            feedback=(
              None if request.clear_scores else
              _stored_feedback(
                prob,
                source_default_feedback_by_problem.get(prob.problem_number)
              )
            ),
            graded=False if request.clear_scores else prob.graded,
            graded_at=None if request.clear_scores else prob.graded_at,
            is_blank=prob.is_blank,
            blank_confidence=prob.blank_confidence,
            blank_method=prob.blank_method,
            blank_reasoning=prob.blank_reasoning,
            max_points=prob.max_points,
            ai_reasoning=None if request.clear_scores else prob.ai_reasoning,
            region_coords=prob.region_coords,
            qr_encrypted_data=prob.qr_encrypted_data,
            transcription=prob.transcription,
            transcription_model=prob.transcription_model,
            transcription_cached_at=prob.transcription_cached_at
          ))

    if new_problems:
      repos.problems.bulk_create(new_problems)

    repos.metadata.bulk_insert_for_session(
      created_session.id,
      source_metadata,
      clear_default_feedback=request.clear_default_feedback,
      clear_ai_grading_notes=request.clear_ai_grading_notes,
    )

    source_tags = repos.feedback_tags.get_by_session(session_id)
    repos.feedback_tags.bulk_insert_for_session(created_session.id, source_tags)

    # Update counts
    created_session.total_exams = len(submissions_list)
    created_session.processed_exams = len(submissions_list)
    created_session.matched_exams = matched_count
    repos.sessions.update(created_session)

    return session_to_response(created_session)


@router.get("/{session_id}/export")
async def export_session(
  session_id: int,
  current_user: dict = Depends(require_instructor)
):
  """Export complete session data as JSON for checkpointing (instructor only)"""
  from dataclasses import asdict

  session_repo = SessionRepository()
  submission_repo = SubmissionRepository()
  problem_repo = ProblemRepository()
  metadata_repo = ProblemMetadataRepository()
  feedback_tag_repo = FeedbackTagRepository()
  problem_stats_repo = ProblemStatsRepository()

  # Get session metadata
  session = session_repo.get_by_id(session_id)
  if not session:
    raise HTTPException(status_code=404, detail="Session not found")

  session_data = asdict(session)
  session_data['status'] = session.status.value  # Convert enum to string

  # Get all submissions
  submissions_list = submission_repo.get_by_session(session_id)
  metadata_rows = metadata_repo.list_by_session(session_id)
  default_feedback_by_problem = {
    row["problem_number"]: row.get("default_feedback")
    for row in metadata_rows
    if isinstance(row, dict)
  }
  submissions = []
  for sub in submissions_list:
    sub_dict = asdict(sub)
    # Get all problems for this submission
    problems_list = problem_repo.get_by_submission(sub.id)
    sub_dict["problems"] = []
    for problem in problems_list:
      problem_dict = asdict(problem)
      problem_dict["feedback"] = _stored_feedback(
        problem,
        default_feedback_by_problem.get(problem.problem_number)
      )
      sub_dict["problems"].append(problem_dict)
    submissions.append(sub_dict)

  problem_stats = problem_stats_repo.list_by_session(session_id)
  problem_metadata = metadata_rows
  feedback_tags = [asdict(tag) for tag in feedback_tag_repo.get_by_session(session_id)]

  # Build export structure
  export_data = {
    "export_version": 1,
    "exported_at": datetime.now().isoformat(),
    "session": session_data,
    "submissions": submissions,
    "problem_stats": problem_stats,
    "problem_metadata": problem_metadata,
    "feedback_tags": feedback_tags
  }

  # Create JSON response
  json_str = json.dumps(export_data, indent=2, default=str)

  # Generate filename
  assignment_name = session.assignment_name.replace(" ", "_")
  filename = f"grading_session_{session_id}_{assignment_name}.json"

  # Return as downloadable file
  return StreamingResponse(
    io.BytesIO(json_str.encode()),
    media_type="application/json",
    headers={"Content-Disposition": f"attachment; filename={filename}"})


@router.post("/compare-export")
async def export_session_comparison(
  request: SessionCompareExportRequest,
  current_user: dict = Depends(require_instructor)
):
  """Export per-problem comparison CSV for multiple sessions (instructor only)"""
  import csv
  from collections import defaultdict

  session_ids = [sid for sid in request.session_ids if isinstance(sid, int)]
  if not session_ids or len(session_ids) < 2:
    raise HTTPException(status_code=400,
                        detail="At least two session_ids are required")

  repo = SessionRepository()
  problem_repo = ProblemRepository()
  sessions = []
  missing = []
  for session_id in session_ids:
    session = repo.get_by_id(session_id)
    if session is None:
      missing.append(session_id)
    else:
      sessions.append(session)
  if missing:
    raise HTTPException(status_code=404,
                        detail=f"Session(s) not found: {missing}")

  session_names = {}
  for session in sessions:
    metadata_name = None
    if session.metadata:
      metadata_name = session.metadata.get("session_name")
    session_names[session.id] = metadata_name or session.assignment_name or f"Session {session.id}"

  data = defaultdict(lambda: defaultdict(dict))
  for session_id in session_ids:
    rows = problem_repo.get_comparison_rows_for_session(session_id)
    for row in rows:
      file_hash = row["file_hash"]
      problem_number = row["problem_number"]
      data[file_hash][problem_number][session_id] = {
        "submission_id": row["submission_id"],
        "score": row["score"],
        "feedback": row["feedback"],
        "graded": row["graded"],
        "is_blank": row["is_blank"],
      }

  # Build CSV
  output = io.StringIO()
  writer = csv.writer(output)

  header_top = ["file_hash", "problem_number"]
  header_bottom = ["", ""]
  for session_id in session_ids:
    label = f"{session_id} : {session_names.get(session_id, f'Session {session_id}')}"
    header_top.extend([label] * 5)
    header_bottom.extend([
      "submission_id",
      "score",
      "feedback",
      "graded",
      "is_blank",
    ])
  writer.writerow(header_top)
  writer.writerow(header_bottom)

  for file_hash in sorted(data.keys()):
    for problem_number in sorted(data[file_hash].keys()):
      row = [file_hash, problem_number]
      for session_id in session_ids:
        entry = data[file_hash][problem_number].get(session_id, {})
        row.extend([
          entry.get("submission_id"),
          entry.get("score"),
          entry.get("feedback"),
          entry.get("graded"),
          entry.get("is_blank"),
        ])
      writer.writerow(row)

  filename = f"session_comparison_{'_'.join(str(s) for s in session_ids)}.csv"
  return StreamingResponse(
    io.BytesIO(output.getvalue().encode()),
    media_type="text/csv",
    headers={"Content-Disposition": f"attachment; filename={filename}"})


@router.post("/import")
async def import_session(
  file: UploadFile = File(...),
  current_user: dict = Depends(require_instructor)
):
  """Import session data from JSON checkpoint file (instructor only)"""
  import logging
  from ..repositories import with_transaction
  from ..domain.submission import Submission
  from ..domain.problem import Problem

  log = logging.getLogger(__name__)

  try:
    # Read file content
    content = await file.read()

    # Parse JSON
    import_data = json.loads(content.decode())

    # Validate structure
    if import_data.get("export_version") != 1:
      raise HTTPException(status_code=400, detail="Unsupported export version")

    session_data = import_data["session"]
    submissions = import_data["submissions"]
    problem_stats = import_data.get("problem_stats", [])
    problem_metadata = import_data.get("problem_metadata", [])
    feedback_tags = import_data.get("feedback_tags", [])

    # Use transaction for atomic import
    with with_transaction() as repos:
      # Create new session
      new_session = GradingSession(
        id=0,  # Will be set by DB
        assignment_id=session_data["assignment_id"],
        assignment_name=session_data["assignment_name"],
        course_id=session_data["course_id"],
        course_name=session_data.get("course_name"),
        status=DomainSessionStatus(session_data["status"]),
        canvas_points=session_data.get("canvas_points"),
        use_prod_canvas=session_data.get("use_prod_canvas", False),
        created_at=datetime.fromisoformat(session_data.get("created_at")) if session_data.get("created_at") else datetime.now(),
        updated_at=datetime.now(),  # Use current time for updated_at
        total_exams=session_data.get("total_exams", 0),
        processed_exams=session_data.get("processed_exams", 0),
        matched_exams=session_data.get("matched_exams", 0),
        processing_message=session_data.get("processing_message"),
        metadata=session_data.get("metadata")
      )
      created_session = repos.sessions.create(new_session)
      new_session_id = created_session.id
      log.info(f"Created new session {new_session_id} from import")

      # Import submissions and problems
      for submission_data in submissions:
        # Create submission domain object
        new_submission = Submission(
          id=0,  # Will be set by DB
          session_id=new_session_id,
          document_id=submission_data["document_id"],
          approximate_name=submission_data.get("approximate_name"),
          name_image_data=submission_data.get("name_image_data"),
          student_name=submission_data.get("student_name"),
          display_name=submission_data.get("display_name"),
          canvas_user_id=submission_data.get("canvas_user_id"),
          page_mappings=submission_data["page_mappings"],
          total_score=submission_data.get("total_score"),
          graded_at=datetime.fromisoformat(submission_data.get("graded_at")) if submission_data.get("graded_at") else None,
          file_hash=submission_data.get("file_hash"),
          original_filename=submission_data.get("original_filename"),
          exam_pdf_data=submission_data.get("exam_pdf_data")
        )
        created_submission = repos.submissions.create(new_submission)

        # Import problems for this submission
        problems_to_create = []
        for problem_data in submission_data.get("problems", []):
          new_problem = Problem(
            id=0,  # Will be set by DB
            session_id=new_session_id,
            submission_id=created_submission.id,
            problem_number=problem_data["problem_number"],
            score=problem_data.get("score"),
            feedback=problem_data.get("feedback"),
            graded=bool(problem_data.get("graded", 0)),
            graded_at=datetime.fromisoformat(problem_data.get("graded_at")) if problem_data.get("graded_at") else None,
            is_blank=bool(problem_data.get("is_blank", 0)),
            blank_confidence=problem_data.get("blank_confidence", 0.0),
            blank_method=problem_data.get("blank_method"),
            blank_reasoning=problem_data.get("blank_reasoning"),
            max_points=problem_data.get("max_points"),
            ai_reasoning=problem_data.get("ai_reasoning"),
            region_coords=problem_data.get("region_coords"),
            qr_encrypted_data=problem_data.get("qr_encrypted_data"),
            transcription=problem_data.get("transcription"),
            transcription_model=problem_data.get("transcription_model"),
            transcription_cached_at=datetime.fromisoformat(problem_data.get("transcription_cached_at")) if problem_data.get("transcription_cached_at") else None
          )
          problems_to_create.append(new_problem)

        # Bulk create all problems for this submission
        if problems_to_create:
          repos.problems.bulk_create(problems_to_create)

      repos.problem_stats.bulk_insert_for_session(new_session_id, problem_stats)
      repos.metadata.bulk_insert_for_session(new_session_id, problem_metadata)
      repos.feedback_tags.bulk_insert_for_session(new_session_id, feedback_tags)

      log.info(
        f"Imported {len(submissions)} submissions, {sum(len(s.get('problems', [])) for s in submissions)} problems, {len(problem_metadata)} metadata entries, and {len(feedback_tags)} feedback tags"
      )

    return {
      "status": "imported",
      "session_id": new_session_id,
      "assignment_name": session_data["assignment_name"],
      "submissions_imported": len(submissions)
    }

  except json.JSONDecodeError as e:
    raise HTTPException(status_code=400, detail=f"Invalid JSON: {str(e)}")
  except Exception as e:
    log.error(f"Import failed: {e}", exc_info=True)
    raise HTTPException(status_code=500, detail=f"Import failed: {str(e)}")


@router.post("/encryption-key/test")
async def test_encryption_key(
  encrypted_data: str,
  encryption_key: str,
  current_user: dict = Depends(require_instructor)
):
  """Test if an encryption key can decrypt sample QR code data (instructor only)"""
  try:
    QuestionQRCode = get_question_qrcode_class()
  except ImportError:
    raise HTTPException(
      status_code=500,
      detail=
      "QuizGenerator module not available. Please install QuizGenerator to test encryption keys."
    )

  try:
    # Try to decrypt with the provided key
    metadata = QuestionQRCode.decrypt_question_data(
      encrypted_data, encryption_key.encode())

    return {
      "status": "success",
      "message": "Encryption key is valid",
      "metadata": metadata
    }
  except Exception as e:
    log.warning(f"Failed to decrypt with provided key: {e}")
    return {
      "status": "failed",
      "message": f"Encryption key failed to decrypt: {str(e)}"
    }


@router.post("/encryption-key/set")
async def set_encryption_key(
  encryption_key: str,
  current_user: dict = Depends(require_instructor)
):
  """
    Set an in-memory encryption key for this process (instructor only).
    The key is not persisted and is lost when the server restarts.
    """
  try:
    set_runtime_encryption_key(encryption_key)
  except ValueError as exc:
    raise HTTPException(status_code=400, detail=str(exc))

  log.info("Runtime encryption key updated for current process (in-memory)")

  return {
    "status":
    "success",
    "message":
    "Runtime encryption key set for this process. It will be lost when the server restarts."
  }


@router.post("/{session_id}/rescan-qr")
async def rescan_qr_codes(
  session_id: int,
  current_user: dict = Depends(require_session_access())
):
  """
    Re-scan QR codes for all problems in a session using progressive DPI (requires session access).
    This is useful when the initial scan fails to detect QR codes.

    Uses progressive DPI escalation (150, 300, 600, 900) - tries low DPI first
    for speed, then increases only if needed for complex QR codes.
    This matches the logic used during initial exam upload.

    Args:
        session_id: The session ID to re-scan

    Returns:
        Statistics about QR codes found and updated
    """
  log = logging.getLogger(__name__)
  log.info(f"Re-scanning QR codes for session {session_id} with progressive DPI")

  # Initialize QR scanner
  qr_scanner = QRScanner()
  if not qr_scanner.available:
    raise HTTPException(
      status_code=400,
      detail="QR scanner not available (opencv-python or pyzbar not installed)"
    )

  session_repo = SessionRepository()
  submission_repo = SubmissionRepository()
  problem_repo = ProblemRepository()
  metadata_repo = ProblemMetadataRepository()

  # Verify session exists
  if not session_repo.exists(session_id):
    raise HTTPException(status_code=404, detail="Session not found")

  # Get all submissions with their PDF data
  submissions = submission_repo.get_by_session(session_id)
  submissions_with_pdf = [s for s in submissions if s.exam_pdf_data]

  if not submissions_with_pdf:
    raise HTTPException(
      status_code=400,
      detail="No submissions with PDF data found in this session")

  total_submissions = len(submissions_with_pdf)
  total_problems_scanned = 0
  total_qr_codes_found = 0
  problems_updated = 0
  dpi_stats = {150: 0, 300: 0, 600: 0, 900: 0}  # Track which DPI found QR codes

  for submission in submissions_with_pdf:
    pdf_base64 = submission.exam_pdf_data

    # Decode PDF
    pdf_bytes = base64.b64decode(pdf_base64)
    pdf_document = fitz.open("pdf", pdf_bytes)

    # Get all problems for this submission
    problems = problem_repo.get_by_submission(submission.id)

    for problem in problems:
      if not problem.region_coords:
        log.warning(
          f"Problem {problem.id} (number {problem.problem_number}) has no region coordinates, skipping"
        )
        continue

      # Parse region coordinates
      region_coords = problem.region_coords
      start_page = region_coords["page_number"]
      start_y = region_coords["region_y_start"]
      end_page = region_coords.get("end_page_number", start_page)
      end_y = region_coords["region_y_end"]

      total_problems_scanned += 1

      # Use progressive DPI: start low (fast), increase only if needed
      # This matches the logic in exam_processor.py
      from ..services.problem_service import ProblemService
      problem_service = ProblemService()

      qr_data = None
      for dpi in [150, 300, 600, 900]:
        problem_image_base64, _ = problem_service.extract_image_from_document(
          pdf_document,
          start_page,
          start_y,
          end_page,
          end_y,
          page_transforms=region_coords.get("page_transforms"),
          dpi=dpi)

        # Try scanning at this resolution
        qr_data = qr_scanner.scan_qr_from_image(problem_image_base64)
        if qr_data:
          if not qr_matches_problem_number(qr_data, problem.problem_number):
            log.warning(
              "Problem %s (ID %s): ignoring QR payload for question %s during session re-scan",
              problem.problem_number,
              problem.id,
              qr_data.get("question_number")
            )
            qr_data = None
            continue
          if dpi > 150:
            log.info(
              f"Problem {problem.problem_number} (ID {problem.id}): Found QR code at {dpi} DPI (after trying lower resolutions)"
            )
          else:
            log.info(
              f"Problem {problem.problem_number} (ID {problem.id}): Found QR code at {dpi} DPI"
            )
          dpi_stats[dpi] += 1
          break  # Found it, no need to try higher DPI

      if qr_data:
        total_qr_codes_found += 1

        # Update problem with QR data
        problem_repo.update_qr_data(problem.id, qr_data["max_points"],
                                     qr_data.get("encrypted_data"))

        # Also update problem_metadata for this session
        metadata_repo.upsert_max_points(session_id, problem.problem_number,
                                        qr_data["max_points"])

        problems_updated += 1
      else:
        log.debug(
          f"Problem {problem.problem_number} (ID {problem.id}): No QR code found at any DPI")

    pdf_document.close()

  log.info(
    f"QR re-scan complete: {total_qr_codes_found} codes found in {total_problems_scanned} problems across {total_submissions} submissions"
  )
  log.info(f"DPI breakdown: 150={dpi_stats[150]}, 300={dpi_stats[300]}, 600={dpi_stats[600]}, 900={dpi_stats[900]}")

  return {
      "status":
      "success",
      "total_submissions":
      total_submissions,
      "total_problems_scanned":
      total_problems_scanned,
      "qr_codes_found":
      total_qr_codes_found,
      "problems_updated":
      problems_updated,
      "dpi_stats":
      dpi_stats,
      "message":
      f"Re-scanned {total_problems_scanned} problems with progressive DPI. Found {total_qr_codes_found} QR codes and updated {problems_updated} problems."
    }


@router.get("/{session_id}/feedback-format")
async def get_feedback_format(
  session_id: int,
  current_user: dict = Depends(require_session_access())
):
  from grading_web_ui.web_api.repositories import SessionRepository
  repo = SessionRepository()
  if not repo.exists(session_id):
    raise HTTPException(status_code=404, detail="Session not found")
  return {"markdown": (repo.get_metadata(session_id) or {}).get("feedback_markdown", False)}


@router.put("/{session_id}/feedback-format")
async def set_feedback_format(
  session_id: int,
  markdown: bool,
  current_user: dict = Depends(require_instructor)
):
  from grading_web_ui.web_api.repositories import SessionRepository
  repo = SessionRepository()
  if not repo.exists(session_id):
    raise HTTPException(status_code=404, detail="Session not found")
  metadata = repo.get_metadata(session_id) or {}
  metadata["feedback_markdown"] = markdown
  repo.update_metadata(session_id, metadata)
  return {"markdown": markdown}
