"""
Name matching endpoints for unmatched submissions.
"""
from fastapi import APIRouter, HTTPException, Depends
from typing import List
import json
from pathlib import Path
import base64
import fitz  # PyMuPDF
import logging
from time import perf_counter
from lms_interface.canvas_interface import CanvasInterface

from ..models import NameMatchRequest, NameUnmatchRequest
from ..database import get_db_connection
from ..repositories import SessionRepository, SubmissionRepository
from ..auth import require_session_access
from ..services.canvas_credentials import (
  canvas_key_problem,
  create_canvas_interface,
)

router = APIRouter()
log = logging.getLogger(__name__)
_DEFAULT_CANVAS_INTERFACE = CanvasInterface


def _canvas_for_user(user_id: int, *, use_prod: bool, privacy_mode: str):
  """Use the per-user client; retain the module seam used by route tests."""
  if CanvasInterface is not _DEFAULT_CANVAS_INTERFACE:
    return CanvasInterface(prod=use_prod, privacy_mode=privacy_mode)
  return create_canvas_interface(user_id, use_prod=use_prod,
                                 privacy_mode=privacy_mode)


def _normalize_section_label(raw_section) -> str | None:
  if raw_section is None:
    return None
  if isinstance(raw_section, str):
    section = raw_section.strip()
  else:
    section = str(raw_section).strip()
  return section or None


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


def _resolve_submission_pdf_path(session_data: dict,
                                 file_hash: str | None,
                                 original_filename: str | None,
                                 document_id: int | None = None) -> Path | None:
  """Resolve submission PDF path from session metadata."""
  file_metadata = session_data.get("file_metadata") if session_data else None

  if isinstance(file_metadata, dict):
    if file_hash:
      for path_str, metadata in file_metadata.items():
        if isinstance(metadata, dict) and metadata.get("hash") == file_hash:
          return Path(path_str)

    if original_filename:
      for path_str, metadata in file_metadata.items():
        if isinstance(metadata, dict) and metadata.get("original_filename") == original_filename:
          return Path(path_str)

  file_paths = session_data.get("file_paths") if session_data else None
  if isinstance(file_paths, list) and document_id is not None:
    if 0 <= document_id < len(file_paths):
      return Path(file_paths[document_id])

  return None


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


def _load_canvas_students_with_fallback(session_id: int,
                                        session,
                                        reveal_names: bool,
                                        user_id: int,
                                        *, prefer_cache: bool = False) -> list[dict]:
  session_repo = SessionRepository()
  privacy_mode = "none" if reveal_names else "id_only"
  if prefer_cache:
    metadata = session_repo.get_metadata(session_id) or {}
    cached_students = _normalize_cached_students(metadata.get("cached_canvas_students"))
    if cached_students:
      if reveal_names:
        return cached_students
      return [{**s, "name": f"Student {s['user_id']}"} for s in cached_students]

  log.info("Loading Canvas matching roster for session %s", session_id)

  try:
    canvas_interface = _canvas_for_user(
      user_id, use_prod=session.use_prod_canvas, privacy_mode=privacy_mode)
    course = canvas_interface.get_course(session.course_id)
    assignment = course.get_assignment(session.assignment_id)
    students = assignment.get_students(include_names=True)
    student_sections_by_id = _collect_student_sections(course)
    normalized = [{
      "user_id": s.user_id,
      "name": s.name,
      "section": student_sections_by_id.get(s.user_id)
    } for s in students]

    # Cache the real roster when available so matching can survive transient
    # Canvas outages during the same session.
    metadata = session_repo.get_metadata(session_id) or {}
    metadata["cached_canvas_students"] = [{
      "user_id": s.user_id,
      "name": s.name,
      "section": student_sections_by_id.get(s.user_id)
    } for s in students]
    metadata.pop("canvas_roster_error", None)
    session_repo.update_metadata(session_id, metadata)
    return normalized
  except Exception as exc:
    metadata = session_repo.get_metadata(session_id) or {}
    cached_students = _normalize_cached_students(metadata.get("cached_canvas_students"))
    if cached_students:
      log.warning(
        "Canvas roster lookup failed for session %s; using cached roster (%s students). Error: %s",
        session_id,
        len(cached_students),
        exc
      )
      if reveal_names:
        return cached_students
      return [{
        "user_id": s["user_id"],
        "name": f"Student {s['user_id']}",
        "section": s.get("section")
      } for s in cached_students]
    problem = canvas_key_problem(exc, user_id)
    if problem:
      log.warning("Canvas roster unavailable for session %s: %s", session_id, exc)
      raise HTTPException(status_code=problem.status_code, detail=problem.message) from exc
    log.exception("Canvas matching roster unavailable for session %s; no cached roster", session_id)
    raise HTTPException(
      status_code=503,
      detail=(
        "Canvas roster is unavailable right now and no cached roster is available. "
        "Check Canvas connectivity and retry."
      )
    ) from exc


@router.get("/{session_id}/submissions")
async def get_all_submissions(
  session_id: int,
  current_user: dict = Depends(require_session_access())
):
  """Get all submissions for a session (requires session access)"""
  submission_repo = SubmissionRepository()

  # Get all submissions, ordered by match status
  all_submissions = submission_repo.get_by_session(session_id)

  # Sort: unmatched first, then by document_id
  all_submissions.sort(key=lambda s: (s.is_matched(), s.document_id))

  submissions = []
  for sub in all_submissions:
    submissions.append({
      "id": sub.id,
      "document_id": sub.document_id,
      "approximate_name": sub.approximate_name or "(no name detected)",
      "name_image_data": sub.name_image_data,
      "student_name": sub.student_name,
      "canvas_user_id": sub.canvas_user_id,
      "suggested_canvas_user_id": sub.suggested_canvas_user_id,
      "suggestion_confidence": sub.suggestion_confidence,
      "is_matched": sub.is_matched()
    })

  return {"submissions": submissions}


@router.get("/{session_id}/submissions/{submission_id}/page-preview")
async def get_submission_page_preview(
  session_id: int,
  submission_id: int,
  current_user: dict = Depends(require_session_access())
):
  """Get full first page preview for a submission."""
  submission_repo = SubmissionRepository()
  session_repo = SessionRepository()

  submission = submission_repo.get_by_id(submission_id)
  if not submission or submission.session_id != session_id:
    raise HTTPException(status_code=404, detail="Submission not found")

  page_image_base64 = None
  page_number = 0

  if submission.exam_pdf_data:
    try:
      pdf_bytes = base64.b64decode(submission.exam_pdf_data)
      with fitz.open("pdf", pdf_bytes) as pdf_document:
        if pdf_document.page_count == 0:
          raise HTTPException(status_code=400, detail="Submission PDF has no pages")
        pix = pdf_document[page_number].get_pixmap(dpi=150)
        page_image_base64 = base64.b64encode(pix.tobytes("png")).decode("utf-8")
    except HTTPException:
      raise
    except Exception as exc:
      raise HTTPException(
        status_code=500,
        detail=f"Failed to render stored submission PDF: {str(exc)}"
      ) from exc

  if not page_image_base64:
    session_data = session_repo.get_metadata(session_id) or {}
    pdf_path = _resolve_submission_pdf_path(
      session_data=session_data,
      file_hash=submission.file_hash,
      original_filename=submission.original_filename,
      document_id=submission.document_id
    )

    if not pdf_path:
      raise HTTPException(
        status_code=404,
        detail="Original PDF path not found for submission"
      )
    if not pdf_path.exists():
      raise HTTPException(
        status_code=404,
        detail=f"Original PDF file not found: {pdf_path}"
      )

    try:
      with fitz.open(str(pdf_path)) as pdf_document:
        if pdf_document.page_count == 0:
          raise HTTPException(status_code=400, detail="Submission PDF has no pages")
        pix = pdf_document[page_number].get_pixmap(dpi=150)
        page_image_base64 = base64.b64encode(pix.tobytes("png")).decode("utf-8")
    except HTTPException:
      raise
    except Exception as exc:
      raise HTTPException(
        status_code=500,
        detail=f"Failed to render submission PDF: {str(exc)}"
      ) from exc

  return {
    "submission_id": submission_id,
    "page_number": page_number,
    "page_image": page_image_base64
  }


@router.get("/{session_id}/students")
def get_all_students(
  session_id: int,
  reveal_names: bool = True,
  use_cached_roster: bool = False,
  current_user: dict = Depends(require_session_access())
):
  """Get all Canvas students with match status (requires session access)."""
  session_repo = SessionRepository()
  submission_repo = SubmissionRepository()

  # Get session info
  session = session_repo.get_by_id(session_id)
  if not session:
    raise HTTPException(status_code=404, detail="Session not found")

  all_students = _load_canvas_students_with_fallback(
    session_id=session_id,
    session=session,
    reveal_names=reveal_names,
    user_id=current_user["user_id"],
    prefer_cache=use_cached_roster,
  )

  # Get already matched user IDs
  matched_ids = submission_repo.get_existing_canvas_users(session_id)

  # Create list with all students, marked as matched or not
  students = [{
    "user_id": s["user_id"],
    "name": s["name"],
    "section": s.get("section"),
    "is_matched": s["user_id"] in matched_ids
  } for s in all_students]

  # Sort: unmatched first, then by section, then alphabetically within each group
  students.sort(key=lambda s: (
    s["is_matched"],
    s.get("section") or "",
    s["name"]
  ))

  return {"students": students}


@router.post("/{session_id}/match")
async def match_submission(
  session_id: int,
  match: NameMatchRequest,
  reveal_names: bool = True,
  current_user: dict = Depends(require_session_access())
):
  """Manually match a submission to a Canvas student (requires session access)"""
  started = perf_counter()
  session_repo = SessionRepository()
  submission_repo = SubmissionRepository()

  # Verify the submission exists and belongs to this session
  submission = submission_repo.get_by_id(match.submission_id)
  if not submission or submission.session_id != session_id:
    raise HTTPException(status_code=404, detail="Submission not found")

  # Get session info for Canvas access
  session = session_repo.get_by_id(session_id)
  if not session:
    raise HTTPException(status_code=404, detail="Session not found")

  log.info("Confirming match for session %s submission %s", session_id, match.submission_id)

  # Confirmation must never wait on Canvas. The roster is loaded by /students
  # before review; if it is missing, let the user reload it explicitly.
  metadata = session_repo.get_metadata(session_id) or {}
  students = _normalize_cached_students(metadata.get("cached_canvas_students"))
  if not students:
    log.warning("Matching roster missing for session %s", session_id)
    raise HTTPException(
      status_code=409,
      detail="The saved matching roster is unavailable. Refresh the matching list to reload it, then retry. Previously saved matches are retained."
    )
  if not reveal_names:
    students = [{**s, "name": f"Student {s['user_id']}"} for s in students]

  student = next((s for s in students if s["user_id"] == match.canvas_user_id), None)
  if not student:
    raise HTTPException(status_code=404, detail="Student not found in Canvas")

  # A roster entry can belong to only one physical exam in a session.  This
  # used to clear the other exam and silently move the match, which made a
  # burst of browser requests appear to shuffle later rows.
  previous_submission = submission_repo.get_by_canvas_user(session_id, match.canvas_user_id)
  if previous_submission and previous_submission.id != match.submission_id:
    raise HTTPException(
      status_code=409,
      detail=(
        f"This student is already matched to Exam #{previous_submission.document_id + 1}. "
        "Clear that match before assigning the student to another exam."
      )
    )

  # Update submission with new match
  submission_repo.update_match(match.submission_id, match.canvas_user_id, student["name"])

  # Check if all submissions are now matched
  unmatched_count = submission_repo.count_unmatched(session_id)

  log.info("Saved match for session %s submission %s duration_ms=%.2f",
           session_id, match.submission_id, (perf_counter() - started) * 1000)

  # DON'T auto-update status to 'ready' - wait for user to click "Confirm All Matches"
  # This allows the user to review all matches before proceeding

  return {
    "status": "matched",
    "student_name": student["name"],
    "remaining_unmatched": unmatched_count,
    "reassigned_from": None
  }


@router.post("/{session_id}/unmatch")
async def unmatch_submission(
  session_id: int,
  match: NameUnmatchRequest,
  current_user: dict = Depends(require_session_access())
):
  """Clear a confirmed match; optionally dismiss its AI suggestion too."""
  submission_repo = SubmissionRepository()
  submission = submission_repo.get_by_id(match.submission_id)
  if not submission or submission.session_id != session_id:
    raise HTTPException(status_code=404, detail="Submission not found")

  submission_repo.clear_match(match.submission_id)
  if match.dismiss_suggestion:
    submission_repo.clear_suggestion(match.submission_id)
  return {"status": "unmatched"}
