"""
File upload and processing endpoints.
"""
from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks, Depends
from fastapi.responses import StreamingResponse
from typing import List, Dict, Optional, Any
from pydantic import BaseModel
import tempfile
import time
import zipfile
import hashlib
import os
import logging
import re
import shutil
from datetime import datetime
from pathlib import Path
import yaml
import base64
import fitz  # PyMuPDF
import io
import numpy as np
from PIL import Image

from ..models import UploadResponse
from .. import sse
from ..auth import require_instructor, require_session_access

# Store in database using repositories
from ..repositories import with_transaction
from ..domain.submission import Submission
from ..domain.problem import Problem

import logging
import asyncio
import concurrent.futures
import threading
from ..services.scan_layout import (
  qr_regions_by_question, question_layouts, layout_split_plan,
  has_scan_layout, regenerate_scan_layout)
from ..services.exam_processor import (
  ExamProcessor, PRESCAN_DPI_STEPS, NAME_SIMILARITY_THRESHOLD, name_box_is_empty)
from ..services.qr_scanner import QRScanner
from ..services import name_matching, stage_timing
from lms_interface.canvas_interface import CanvasInterface
from ..services.canvas_credentials import canvas_error_message, create_canvas_interface
from ..repositories import SessionRepository, SubmissionRepository, ProblemMetadataRepository, ProblemRepository
from ..domain.common import SessionStatus

router = APIRouter()
log = logging.getLogger(__name__)
_DEFAULT_CANVAS_INTERFACE = CanvasInterface


def _canvas_for_user(user_id: int, *, use_prod: bool, privacy_mode: str):
  """Use per-user credentials while preserving the established test seam."""
  if CanvasInterface is not _DEFAULT_CANVAS_INTERFACE:
    return CanvasInterface(prod=use_prod, privacy_mode=privacy_mode)
  return create_canvas_interface(user_id, use_prod=use_prod,
                                 privacy_mode=privacy_mode)
QUIZ_YAML_TEXT_KEY = "quiz_yaml_text"
QUIZ_YAML_FILENAME_KEY = "quiz_yaml_filename"
QUIZ_YAML_IDS_KEY = "quiz_yaml_ids"
QUIZ_YAML_DOC_COUNT_KEY = "quiz_yaml_doc_count"
QUIZ_YAML_UPLOADED_AT_KEY = "quiz_yaml_uploaded_at"
NAME_RECT_KEY = "name_rect"
QR_SCAN_ENABLED_KEY = "qr_scan_enabled"
QR_SCAN_MAX_DPI_KEY = "qr_scan_max_dpi"
LLM_BLANK_DETECTION_ENABLED_KEY = "llm_blank_detection_enabled"
DEFAULT_QR_SCAN_MAX_DPI = 300
DEFAULT_QR_SCAN_ENABLED = False


class SplitPointsSubmission(BaseModel):
  """Model for manual split points submission"""
  split_points: Dict[str, List[int]]
  skip_first_region: bool = True  # Default to skipping first region (header/title)
  last_page_blank: bool = False  # Default to not skipping last page


class NameBoxSelectionSubmission(BaseModel):
  """Model for manual name-box selection (normalized to page bounds)."""
  x: float
  y: float
  width: float
  height: float


def _sanitize_name_rect(raw_rect: Optional[dict]) -> Optional[Dict[str, float]]:
  """Validate and normalize a stored name rectangle."""
  if not isinstance(raw_rect, dict):
    return None

  required_keys = ("x", "y", "width", "height")
  if any(key not in raw_rect for key in required_keys):
    return None

  try:
    rect = {
      "x": float(raw_rect["x"]),
      "y": float(raw_rect["y"]),
      "width": float(raw_rect["width"]),
      "height": float(raw_rect["height"])
    }
  except (TypeError, ValueError):
    return None

  if rect["width"] <= 0 or rect["height"] <= 0:
    return None

  return rect


def _get_name_rect_from_session_data(
    session_data: Optional[dict]) -> Optional[Dict[str, float]]:
  """Fetch the validated name rect from session metadata."""
  if not session_data:
    return None
  return _sanitize_name_rect(session_data.get(NAME_RECT_KEY))


# Minimum seconds between progress writes to the DB during splitting.
PROGRESS_DB_WRITE_INTERVAL = 1.0
SCAN_LAYOUT_YAML_KEY = "scan_layout_yaml_text"
SCAN_LAYOUT_ATTEMPTED_KEY = "scan_layout_regeneration_attempted"


def _session_layout_yaml(session_data: dict) -> Optional[str]:
  """Quiz YAML carrying scan_layout, regenerating it with Typst once if needed.

  Mutates session_data to cache the result (caller persists it). Returns
  None when there is no YAML or the layout cannot be produced.
  """
  yaml_text = session_data.get(QUIZ_YAML_TEXT_KEY)
  if not yaml_text:
    return None
  if has_scan_layout(yaml_text):
    return yaml_text
  cached = session_data.get(SCAN_LAYOUT_YAML_KEY)
  if cached:
    return cached
  if session_data.get(SCAN_LAYOUT_ATTEMPTED_KEY):
    return None
  session_data[SCAN_LAYOUT_ATTEMPTED_KEY] = True
  regenerated = regenerate_scan_layout(yaml_text)
  if regenerated:
    session_data[SCAN_LAYOUT_YAML_KEY] = regenerated
    log.info("Regenerated quiz scan layout with Typst")
  return regenerated


def _session_requires_manual_name_box(session_data: Optional[dict]) -> bool:
  """True only when a non-mock session has no saved name-box layout."""
  if not session_data:
    return False

  mock_roster = bool(session_data.get("mock_roster", False))
  return not mock_roster and _get_name_rect_from_session_data(session_data) is None


def _normalize_qr_scan_max_dpi(raw_value: Any) -> int:
  try:
    parsed = int(raw_value)
  except (TypeError, ValueError):
    parsed = DEFAULT_QR_SCAN_MAX_DPI

  if parsed in PRESCAN_DPI_STEPS:
    return parsed

  if parsed <= PRESCAN_DPI_STEPS[0]:
    return PRESCAN_DPI_STEPS[0]

  supported = [dpi for dpi in PRESCAN_DPI_STEPS if dpi <= parsed]
  if supported:
    return supported[-1]
  return DEFAULT_QR_SCAN_MAX_DPI


def _parse_bool_value(raw_value: Any, *, default: bool) -> bool:
  if raw_value is None:
    return default

  if isinstance(raw_value, bool):
    return raw_value

  if isinstance(raw_value, (int, float)):
    return raw_value != 0

  if isinstance(raw_value, str):
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
      return True
    if normalized in {"0", "false", "f", "no", "n", "off", ""}:
      return False
    return default

  return bool(raw_value)


def _resolve_qr_scan_settings(session_data: Optional[dict]) -> tuple[bool, int, List[int]]:
  metadata = session_data or {}
  enabled = _parse_bool_value(
    metadata.get(QR_SCAN_ENABLED_KEY), default=DEFAULT_QR_SCAN_ENABLED
  )
  max_dpi = _normalize_qr_scan_max_dpi(
    metadata.get(QR_SCAN_MAX_DPI_KEY, DEFAULT_QR_SCAN_MAX_DPI)
  )

  if not enabled:
    return False, max_dpi, []

  dpi_steps = [dpi for dpi in PRESCAN_DPI_STEPS if dpi <= max_dpi]
  if not dpi_steps:
    dpi_steps = [PRESCAN_DPI_STEPS[0]]
  return True, max_dpi, dpi_steps


def _create_merged_first_page_preview(file_paths: List[Path],
                                      dpi: int = 150) -> tuple[str, dict, dict, int]:
  """Create an averaged first-page preview across all uploaded exams."""
  valid_paths = [path for path in file_paths if path.exists()]
  if not valid_paths:
    raise HTTPException(status_code=404, detail="Uploaded PDF files are not available on disk")

  preview_paths: List[Path] = []
  max_pdf_width = 0.0
  max_pdf_height = 0.0

  for path in valid_paths:
    try:
      with fitz.open(str(path)) as doc:
        if doc.page_count == 0:
          continue
        page = doc[0]
        preview_paths.append(path)
        max_pdf_width = max(max_pdf_width, float(page.rect.width))
        max_pdf_height = max(max_pdf_height, float(page.rect.height))
    except Exception:
      continue

  if not preview_paths:
    raise HTTPException(status_code=400, detail="No first-page data available in uploaded PDFs")

  target_width = max(1, int(round(max_pdf_width * dpi / 72.0)))
  target_height = max(1, int(round(max_pdf_height * dpi / 72.0)))
  accumulator = np.zeros((target_height, target_width, 3), dtype=np.uint64)

  merged_count = 0
  for path in preview_paths:
    try:
      with fitz.open(str(path)) as doc:
        if doc.page_count == 0:
          continue
        pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
    except Exception:
      continue

    image_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
      pix.height, pix.width, pix.n)[:, :, :3]
    canvas = np.full((target_height, target_width, 3), 255, dtype=np.uint8)

    paste_width = min(target_width, image_array.shape[1])
    paste_height = min(target_height, image_array.shape[0])
    x_offset = max(0, (target_width - paste_width) // 2)
    y_offset = max(0, (target_height - paste_height) // 2)

    canvas[y_offset:y_offset + paste_height, x_offset:x_offset + paste_width] = (
      image_array[:paste_height, :paste_width]
    )

    accumulator += canvas
    merged_count += 1

  if merged_count == 0:
    raise HTTPException(status_code=500, detail="Failed to render merged name-box preview")

  averaged = (accumulator / merged_count).astype(np.uint8)
  output = io.BytesIO()
  Image.fromarray(averaged, mode="RGB").save(output, format="PNG")
  preview_image = base64.b64encode(output.getvalue()).decode("utf-8")

  return preview_image, {
    "width": target_width,
    "height": target_height
  }, {
    "width": max_pdf_width,
    "height": max_pdf_height
  }, merged_count


def compute_file_hash(file_path: Path) -> str:
  """Compute SHA256 hash of a file"""
  sha256_hash = hashlib.sha256()
  with open(file_path, "rb") as f:
    for byte_block in iter(lambda: f.read(4096), b""):
      sha256_hash.update(byte_block)
  return sha256_hash.hexdigest()


def sanitize_uploaded_filename(raw_filename: str) -> str:
  """
  Return a safe filename for local filesystem writes.

  Removes path separators and normalizes suspicious characters so uploaded
  names cannot escape the target directory.
  """
  trimmed = (raw_filename or "").strip()
  if not trimmed:
    raise HTTPException(status_code=400, detail="Uploaded file name is empty")

  normalized = trimmed.replace("\\", "/")
  candidate = Path(normalized).name.strip()
  if not candidate or candidate in (".", ".."):
    raise HTTPException(status_code=400,
                        detail=f"Invalid uploaded filename '{raw_filename}'")

  safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", candidate)
  safe_name = safe_name.strip(". ")
  if not safe_name:
    raise HTTPException(status_code=400,
                        detail=f"Invalid uploaded filename '{raw_filename}'")

  return safe_name


def extract_pdf_files_safely(zip_path: Path, extract_dir: Path) -> List[Path]:
  """
  Extract only PDF files from zip archive after traversal checks.
  """
  extracted_pdfs: List[Path] = []
  extract_root = extract_dir.resolve()

  with zipfile.ZipFile(zip_path, "r") as zip_ref:
    for member in zip_ref.infolist():
      member_name = member.filename.replace("\\", "/")
      if not member_name or member_name.endswith("/"):
        continue
      if "\x00" in member_name:
        raise HTTPException(status_code=400,
                            detail="Zip archive contains invalid file paths")

      member_path = Path(member_name)
      if member_path.is_absolute() or ".." in member_path.parts:
        raise HTTPException(status_code=400,
                            detail="Zip archive contains unsafe file paths")

      destination = (extract_root / member_path).resolve()
      if extract_root not in destination.parents:
        raise HTTPException(status_code=400,
                            detail="Zip archive contains unsafe file paths")

      if destination.suffix.lower() != ".pdf":
        continue

      destination.parent.mkdir(parents=True, exist_ok=True)
      with zip_ref.open(member, "r") as src_file, open(destination, "wb") as out_file:
        shutil.copyfileobj(src_file, out_file)
      extracted_pdfs.append(destination)

  return extracted_pdfs


def parse_uploaded_quiz_yaml(content: bytes, filename: str) -> Dict[str, Any]:
  """Validate and parse uploaded YAML content."""
  if not content:
    raise HTTPException(status_code=400,
                        detail=f"Quiz YAML file '{filename}' is empty")

  try:
    yaml_text = content.decode("utf-8")
  except UnicodeDecodeError:
    raise HTTPException(status_code=400,
                        detail=f"Quiz YAML file '{filename}' must be UTF-8 encoded")

  try:
    docs = list(yaml.safe_load_all(yaml_text))
  except yaml.YAMLError as exc:
    raise HTTPException(status_code=400,
                        detail=f"Invalid quiz YAML '{filename}': {exc}")

  yaml_ids = []
  for doc in docs:
    if isinstance(doc, dict):
      yaml_id = doc.get("yaml_id")
      if isinstance(yaml_id, str) and yaml_id.strip():
        yaml_ids.append(yaml_id.strip())

  # Preserve insertion order while removing duplicates
  seen = set()
  ordered_ids = []
  for yaml_id in yaml_ids:
    if yaml_id not in seen:
      seen.add(yaml_id)
      ordered_ids.append(yaml_id)

  return {
    "text": yaml_text,
    "filename": filename,
    "yaml_ids": ordered_ids,
    "doc_count": len(docs),
    "uploaded_at": datetime.now().isoformat(timespec="seconds")
  }


def apply_uploaded_quiz_yaml_metadata(session_data: Dict[str, Any],
                                      uploaded_yaml: Optional[Dict[str, Any]]) -> None:
  """Write parsed YAML metadata into session metadata."""
  if not uploaded_yaml:
    return
  session_data[QUIZ_YAML_TEXT_KEY] = uploaded_yaml["text"]
  session_data[QUIZ_YAML_FILENAME_KEY] = uploaded_yaml["filename"]
  session_data[QUIZ_YAML_IDS_KEY] = uploaded_yaml["yaml_ids"]
  session_data[QUIZ_YAML_DOC_COUNT_KEY] = uploaded_yaml["doc_count"]
  session_data[QUIZ_YAML_UPLOADED_AT_KEY] = uploaded_yaml["uploaded_at"]


@router.get("/timings")
async def get_upload_timings(
  session_id: Optional[int] = None,
  limit: int = 5,
  current_user: dict = Depends(require_instructor)
):
  """Where recent alignment and splitting runs spent their time.

  Each stage reports busy seconds summed across worker threads, call count,
  mean and max. Phase stages (wall_seconds set) are elapsed time. Compare a
  stage's busy time against its phase's wall time times its worker count to
  see whether it is what the phase waits on. In memory only: restarting the
  server clears it.
  """
  return {"runs": stage_timing.snapshot(session_id=session_id,
                                        limit=max(1, min(limit, 20)))}


@router.get("/{session_id}/upload-stream")
async def upload_progress_stream(
  session_id: int,
  current_user: dict = Depends(require_session_access())
):
  """SSE stream for upload/processing progress (requires session access)"""
  stream_id = sse.make_stream_id("upload", session_id)

  # Create stream if it doesn't exist
  if not sse.get_stream(stream_id):
    sse.create_stream(stream_id)

  return StreamingResponse(sse.event_generator(stream_id),
                           media_type="text/event-stream",
                           headers={
                             "Cache-Control": "no-cache",
                             "Connection": "keep-alive",
                           })


@router.post("/{session_id}/upload", response_model=UploadResponse)
async def upload_exams(
  session_id: int,
  background_tasks: BackgroundTasks,
  files: List[UploadFile] = File(...),
  current_user: dict = Depends(require_instructor)
):
  """
    Upload exam PDFs or a zip file containing exams (instructor only).
    Starts name extraction before alignment.
    """

  # Verify session exists
  session_repo = SessionRepository()
  if not session_repo.exists(session_id):
    raise HTTPException(status_code=404, detail="Session not found")

  # Save uploaded files temporarily and compute hashes
  temp_dir = Path(tempfile.mkdtemp())
  saved_files = []
  file_metadata = {}  # Map: file_path -> {hash, original_filename}
  filename_counter = {}  # Track filename usage to handle duplicates
  uploaded_yaml = None

  for file in files:
    # Handle duplicate filenames by appending a counter
    # This can happen when dragging folders with same filenames in different subdirectories
    original_filename = (file.filename or "").strip()
    if not original_filename:
      continue
    base_filename = sanitize_uploaded_filename(original_filename)
    if base_filename in filename_counter:
      filename_counter[base_filename] += 1
      # Insert counter before extension: "file.pdf" -> "file_1.pdf"
      stem = Path(base_filename).stem
      suffix = Path(base_filename).suffix
      unique_filename = f"{stem}_{filename_counter[base_filename]}{suffix}"
    else:
      filename_counter[base_filename] = 0
      unique_filename = base_filename

    file_path = temp_dir / unique_filename
    with open(file_path, "wb") as f:
      content = await file.read()
      f.write(content)

    suffix = file_path.suffix.lower()
    if suffix in (".yaml", ".yml"):
      if uploaded_yaml is not None:
        raise HTTPException(
          status_code=400,
          detail="Upload exactly one quiz YAML file (.yaml/.yml) at a time")
      uploaded_yaml = parse_uploaded_quiz_yaml(content, base_filename)
      continue

    if suffix not in (".pdf", ".zip"):
      raise HTTPException(
        status_code=400,
        detail=
        f"Unsupported file type '{base_filename}'. Upload .pdf, .zip, .yaml, or .yml files.")

    # Compute hash for duplicate detection
    file_hash = compute_file_hash(file_path)
    file_metadata[file_path] = {
      "hash": file_hash,
      "original_filename": base_filename  # Store original name for display
    }

    saved_files.append(file_path)

  # If it's a zip file, extract it
  if len(saved_files) == 1 and saved_files[0].suffix == ".zip":
    zip_path = saved_files[0]
    extract_dir = temp_dir / "extracted"
    extract_dir.mkdir()

    # Find all PDFs in extracted directory and compute their hashes
    saved_files = extract_pdf_files_safely(zip_path, extract_dir)
    file_metadata = {}
    for pdf_path in saved_files:
      file_hash = compute_file_hash(pdf_path)
      file_metadata[pdf_path] = {
        "hash": file_hash,
        "original_filename": pdf_path.name
      }

  # Store file paths and metadata in session for later processing
  # Append to existing uploads if any (support multiple upload batches)

  session_repo = SessionRepository()

  # Get existing session data
  existing_data = session_repo.get_metadata(session_id) or {}

  if not saved_files:
    if uploaded_yaml:
      session_data = dict(existing_data)
      apply_uploaded_quiz_yaml_metadata(session_data, uploaded_yaml)
      session_repo.update_metadata(session_id, session_data)
      return {
        "session_id": session_id,
        "files_uploaded": 0,
        "status": "yaml_uploaded",
        "message":
        f"Uploaded quiz YAML '{uploaded_yaml['filename']}' for this session.",
        "num_exams": len(existing_data.get("file_paths", [])),
        "auto_processed": False
      }
    raise HTTPException(
      status_code=400,
      detail="No exam files found. Upload at least one PDF/ZIP exam file.")

  # Check if we have existing split points from a previous upload
  has_existing_split_points = (existing_data
                               and "split_points" in existing_data
                               and existing_data["split_points"])

  resolved_qr_scan_enabled = _parse_bool_value(
    existing_data.get(QR_SCAN_ENABLED_KEY), default=DEFAULT_QR_SCAN_ENABLED
  )
  resolved_qr_scan_max_dpi = _normalize_qr_scan_max_dpi(
    existing_data.get(QR_SCAN_MAX_DPI_KEY, DEFAULT_QR_SCAN_MAX_DPI)
  )
  log.info(
    "Upload QR settings resolved: enabled=%s, max_dpi=%s",
    resolved_qr_scan_enabled,
    resolved_qr_scan_max_dpi
  )

  if has_existing_split_points:
    log.info(f"Found existing split points - will auto-process new uploads")
  else:
    log.info(f"No existing split points found - will show alignment UI")

  if existing_data and "file_paths" in existing_data:
    # Append to existing files
    log.info(
      f"Appending {len(saved_files)} files to existing {len(existing_data['file_paths'])} files"
    )

    existing_files = [Path(p) for p in existing_data["file_paths"]]
    existing_metadata = {
      Path(k): v
      for k, v in existing_data["file_metadata"].items()
    }

    # Combine with new files (avoiding duplicates by hash)
    existing_hashes = {meta["hash"] for meta in existing_metadata.values()}
    new_files_added = 0

    for new_file in saved_files:
      new_hash = file_metadata[new_file]["hash"]
      if new_hash not in existing_hashes:
        existing_files.append(new_file)
        existing_metadata[new_file] = file_metadata[new_file]
        new_files_added += 1
      else:
        log.info(f"Skipping duplicate file: {new_file.name}")

    log.info(
      f"Added {new_files_added} new files (skipped {len(saved_files) - new_files_added} duplicates)"
    )

    # Use the first temp_dir or create new one
    temp_dir_to_use = existing_data.get("temp_dir", str(temp_dir))

    # Preserve existing split points and settings if they exist
    session_data = {
      "temp_dir": temp_dir_to_use,
      "file_paths": [str(f) for f in existing_files],
      "file_metadata": {
        str(k): v
        for k, v in existing_metadata.items()
      },
      "mock_roster": existing_data.get("mock_roster", False),
      "ai_name_extraction": existing_data.get("ai_name_extraction", True)
    }
    apply_uploaded_quiz_yaml_metadata(session_data, uploaded_yaml)
    if not uploaded_yaml:
      # Preserve existing quiz YAML when not replaced.
      for key in (QUIZ_YAML_TEXT_KEY, QUIZ_YAML_FILENAME_KEY, QUIZ_YAML_IDS_KEY,
                  QUIZ_YAML_DOC_COUNT_KEY, QUIZ_YAML_UPLOADED_AT_KEY,
                  SCAN_LAYOUT_YAML_KEY, SCAN_LAYOUT_ATTEMPTED_KEY):
        if key in existing_data:
          session_data[key] = existing_data[key]

    # Preserve split points and other settings from previous upload
    if has_existing_split_points:
      # Convert string keys back to integers (JSON serialization converts int keys to strings)
      raw_split_points = existing_data["split_points"]
      session_data["split_points"] = {
        int(k): v
        for k, v in raw_split_points.items()
      }
      session_data["skip_first_region"] = existing_data.get(
        "skip_first_region", True)
      session_data["last_page_blank"] = existing_data.get(
        "last_page_blank", False)
      session_data["composite_dimensions"] = existing_data.get(
        "composite_dimensions", {})
      log.info(
        f"Reusing existing split points from previous upload: {session_data['split_points']}"
      )
    if NAME_RECT_KEY in existing_data:
      session_data[NAME_RECT_KEY] = existing_data[NAME_RECT_KEY]

    total_files = len(existing_files)
  else:
    # First upload for this session
    log.info(f"First upload: {len(saved_files)} files")
    session_data = {
      "temp_dir": str(temp_dir),
      "file_paths": [str(f) for f in saved_files],
      "file_metadata": {
        str(k): v
        for k, v in file_metadata.items()
      },
      "mock_roster": existing_data.get("mock_roster", False),
      "ai_name_extraction": existing_data.get("ai_name_extraction", True)
    }
    apply_uploaded_quiz_yaml_metadata(session_data, uploaded_yaml)
    if not uploaded_yaml:
      for key in (QUIZ_YAML_TEXT_KEY, QUIZ_YAML_FILENAME_KEY, QUIZ_YAML_IDS_KEY,
                  QUIZ_YAML_DOC_COUNT_KEY, QUIZ_YAML_UPLOADED_AT_KEY,
                  SCAN_LAYOUT_YAML_KEY, SCAN_LAYOUT_ATTEMPTED_KEY):
        if key in existing_data:
          session_data[key] = existing_data[key]
    if NAME_RECT_KEY in existing_data:
      session_data[NAME_RECT_KEY] = existing_data[NAME_RECT_KEY]
    total_files = len(saved_files)

  session_data[QR_SCAN_ENABLED_KEY] = resolved_qr_scan_enabled
  session_data[QR_SCAN_MAX_DPI_KEY] = resolved_qr_scan_max_dpi
  session_data[LLM_BLANK_DETECTION_ENABLED_KEY] = _parse_bool_value(
    existing_data.get(LLM_BLANK_DETECTION_ENABLED_KEY), default=True)
  # Background name extraction has no request context. Retain only the user ID,
  # never the key itself, so it can resolve that user's encrypted credential.
  session_data["canvas_credential_user_id"] = current_user["user_id"]

  # Update session with file metadata and status
  session_repo.update_metadata(session_id, session_data)
  session_repo.update_status(
    session_id,
    SessionStatus.PREPROCESSING,
    "Uploaded. Extracting names..."
  )

  # Also update total_exams count
  session = session_repo.get_by_id(session_id)
  session.total_exams = total_files
  session_repo.update(session)
  yaml_note = ""
  if uploaded_yaml:
    yaml_note = f" Quiz YAML '{uploaded_yaml['filename']}' attached."

  if _session_requires_manual_name_box(session_data):
    session_repo.update_status(
      session_id,
      SessionStatus.PREPROCESSING,
      "Uploaded. Select the name box on page 1 to continue."
    )
    return {
      "session_id": session_id,
      "files_uploaded": len(saved_files),
      "status": "awaiting_name_box",
      "message":
      f"Uploaded {len(saved_files)} exam(s). Select the name box on page 1, then continue.{yaml_note}",
      "num_exams": total_files,
      "auto_processed": False
    }

  # If we already have split points from a previous upload, auto-submit and skip alignment UI
  if has_existing_split_points:
    log.info(f"Auto-processing new files with existing split points")

    # Create SSE stream for progress
    stream_id = sse.make_stream_id("upload", session_id)
    sse.create_stream(stream_id)

    # Get file paths and metadata
    file_paths = [Path(p) for p in session_data["file_paths"]]
    file_metadata_dict = {
      Path(k): v
      for k, v in session_data["file_metadata"].items()
    }

    # Start background name extraction (no splitting yet)
    from fastapi import BackgroundTasks
    background_tasks = BackgroundTasks()
    background_tasks.add_task(process_exam_names, session_id, file_paths,
                              file_metadata_dict, stream_id)

    # Execute background tasks (they run after response is sent)
    import asyncio
    asyncio.create_task(background_tasks())

    return {
      "session_id": session_id,
      "files_uploaded": len(saved_files),
      "status": "processing",
      "message":
      f"Uploaded {len(saved_files)} exam(s). Extracting names...{yaml_note}",
      "num_exams": total_files,
      "auto_processed": True
    }

  # Start background name extraction (no splitting yet)
  file_paths = [Path(p) for p in session_data["file_paths"]]
  file_metadata_dict = {
    Path(k): v
    for k, v in session_data["file_metadata"].items()
  }

  stream_id = sse.make_stream_id("upload", session_id)
  if not sse.get_stream(stream_id):
    sse.create_stream(stream_id)

  background_tasks.add_task(
    process_exam_names,
    session_id,
    file_paths,
    file_metadata_dict,
    stream_id
  )

  return {
    "session_id": session_id,
    "files_uploaded": len(saved_files),
    "status": "processing",
    "message":
    f"Uploaded {len(saved_files)} exam(s). Total: {total_files} exam(s). Extracting names...{yaml_note}",
    "num_exams": total_files,
    "auto_processed": False
  }


@router.get("/{session_id}/name-box-preview")
async def get_name_box_preview(
  session_id: int,
  current_user: dict = Depends(require_instructor)
):
  """Return a merged first-page preview image for manual name-box selection."""
  session_repo = SessionRepository()
  session = session_repo.get_by_id(session_id)
  if not session:
    raise HTTPException(status_code=404, detail="Session not found")

  session_data = session_repo.get_metadata(session_id) or {}
  file_paths_raw = session_data.get("file_paths")
  if not isinstance(file_paths_raw, list) or not file_paths_raw:
    raise HTTPException(status_code=400, detail="No uploaded files found for this session")

  preview_image, image_dimensions, pdf_dimensions, merged_count = _create_merged_first_page_preview(
    [Path(path_str) for path_str in file_paths_raw],
    dpi=150
  )

  existing_rect = _get_name_rect_from_session_data(session_data)
  existing_rect_normalized = None
  if existing_rect and pdf_dimensions["width"] > 0 and pdf_dimensions["height"] > 0:
    existing_rect_normalized = {
      "x": existing_rect["x"] / pdf_dimensions["width"],
      "y": existing_rect["y"] / pdf_dimensions["height"],
      "width": existing_rect["width"] / pdf_dimensions["width"],
      "height": existing_rect["height"] / pdf_dimensions["height"]
    }

  return {
    "session_id": session_id,
    "page_image": preview_image,
    "image_dimensions": image_dimensions,
    "pdf_dimensions": pdf_dimensions,
    "pages_merged": merged_count,
    "existing_name_box": existing_rect_normalized
  }


@router.post("/{session_id}/submit-name-box", response_model=UploadResponse)
async def submit_name_box_selection(
  session_id: int,
  background_tasks: BackgroundTasks,
  submission: NameBoxSelectionSubmission,
  current_user: dict = Depends(require_instructor)
):
  """Store manual name-box coordinates and start name extraction."""
  session_repo = SessionRepository()
  session = session_repo.get_by_id(session_id)
  if not session:
    raise HTTPException(status_code=404, detail="Session not found")

  session_data = session_repo.get_metadata(session_id) or {}
  file_paths_raw = session_data.get("file_paths")
  if not isinstance(file_paths_raw, list) or not file_paths_raw:
    raise HTTPException(status_code=400, detail="No uploaded files found for this session")

  file_paths = [Path(path_str) for path_str in file_paths_raw]
  file_metadata_raw = session_data.get("file_metadata")
  if not isinstance(file_metadata_raw, dict):
    raise HTTPException(status_code=400, detail="Missing file metadata for session uploads")
  file_metadata = {Path(path_str): value for path_str, value in file_metadata_raw.items()}

  preview_path = None
  for path in file_paths:
    if path.exists():
      preview_path = path
      break
  if not preview_path:
    raise HTTPException(status_code=404, detail="Uploaded PDF files are not available on disk")

  nx = max(0.0, min(float(submission.x), 1.0))
  ny = max(0.0, min(float(submission.y), 1.0))
  nw = max(0.0, min(float(submission.width), 1.0))
  nh = max(0.0, min(float(submission.height), 1.0))

  if nw <= 0 or nh <= 0:
    raise HTTPException(status_code=400, detail="Name box width and height must be greater than 0")

  x2 = min(1.0, nx + nw)
  y2 = min(1.0, ny + nh)
  if x2 <= nx or y2 <= ny:
    raise HTTPException(status_code=400, detail="Name box selection is invalid")

  try:
    with fitz.open(str(preview_path)) as doc:
      if doc.page_count == 0:
        raise HTTPException(status_code=400, detail="Preview PDF has no pages")
      page = doc[0]
      page_width = float(page.rect.width)
      page_height = float(page.rect.height)
  except HTTPException:
    raise
  except Exception as exc:
    raise HTTPException(
      status_code=500,
      detail=f"Failed to read preview PDF dimensions: {str(exc)}"
    ) from exc

  name_rect = {
    "x": round(nx * page_width, 3),
    "y": round(ny * page_height, 3),
    "width": round((x2 - nx) * page_width, 3),
    "height": round((y2 - ny) * page_height, 3)
  }
  if name_rect["width"] < 1 or name_rect["height"] < 1:
    raise HTTPException(status_code=400, detail="Selected name box is too small")

  session_data[NAME_RECT_KEY] = name_rect
  session_repo.update_metadata(session_id, session_data)
  session_repo.update_status(
    session_id,
    SessionStatus.PREPROCESSING,
    "Name box saved. Extracting names..."
  )

  stream_id = sse.make_stream_id("upload", session_id)
  if not sse.get_stream(stream_id):
    sse.create_stream(stream_id)

  background_tasks.add_task(
    process_exam_names,
    session_id,
    file_paths,
    file_metadata,
    stream_id
  )

  return {
    "session_id": session_id,
    "files_uploaded": len(file_paths),
    "status": "processing",
    "message": "Name box saved. Extracting names...",
    "num_exams": session.total_exams,
    "auto_processed": False
  }


@router.post("/{session_id}/prepare-alignment", response_model=UploadResponse)
async def prepare_alignment(
  session_id: int,
  background_tasks: BackgroundTasks,
  current_user: dict = Depends(require_instructor)
):
  """
    Prepare the alignment step after name matching.
    Returns composites for manual alignment or starts auto-processing if split points exist.
    """
  from ..services.manual_alignment import ManualAlignmentService

  session_repo = SessionRepository()
  session = session_repo.get_by_id(session_id)
  if not session:
    raise HTTPException(status_code=404, detail="Session not found")

  session_data = session_repo.get_metadata(session_id)
  if not session_data or "file_paths" not in session_data:
    raise HTTPException(status_code=400, detail="No uploaded files found for this session")

  # Composite creation can take a long time.  Persist its result so a browser
  # refresh, reconnecting from another computer, or a lost HTTP response does
  # not make the server scan every QR code again.
  cached_alignment = session_data.get("alignment_assets")
  if session.status == SessionStatus.AWAITING_ALIGNMENT and cached_alignment:
    return {
      "session_id": session_id,
      "files_uploaded": len(session_data["file_paths"]),
      "status": "awaiting_alignment",
      "message": "Alignment ready. Please select split points.",
      "composites": cached_alignment["composites"],
      "page_dimensions": cached_alignment["page_dimensions"],
      "num_exams": session.total_exams,
      "suggested_split_points": cached_alignment.get("suggested_split_points"),
      "suggested_page_breaks": cached_alignment.get("suggested_page_breaks"),
      "auto_processed": False
    }

  if session_data.get("alignment_preparing"):
    return {
      "session_id": session_id,
      "files_uploaded": len(session_data["file_paths"]),
      "status": "processing",
      "message": session.processing_message or "Preparing alignment on the server...",
      "num_exams": session.total_exams,
      "auto_processed": False
    }

  mock_roster = bool(session_data.get("mock_roster"))
  if not mock_roster:
    submission_repo = SubmissionRepository()
    if submission_repo.count_unmatched(session_id) > 0:
      raise HTTPException(status_code=400,
                          detail="Name matching is incomplete. Match all submissions before alignment.")

  file_paths = [Path(p) for p in session_data["file_paths"]]
  file_metadata = {
    Path(k): v
    for k, v in session_data["file_metadata"].items()
  }

  split_points = session_data.get("split_points")
  if split_points:
    split_points = {int(k): v for k, v in split_points.items()}
    session_data["split_points"] = split_points
    session_repo.update_metadata(session_id, session_data)
  has_existing_split_points = bool(split_points)

  if has_existing_split_points:
    stream_id = sse.make_stream_id("upload", session_id)
    sse.create_stream(stream_id)

    background_tasks.add_task(
      process_exam_splits,
      session_id,
      file_paths,
      file_metadata,
      stream_id,
      split_points,
      session_data.get("skip_first_region", True),
      session_data.get("last_page_blank", False)
    )

    session.status = SessionStatus.PREPROCESSING
    session.processed_exams = 0
    session.processing_message = "Processing with saved split points..."
    session_repo.update(session)

    return {
      "session_id": session_id,
      "files_uploaded": len(file_paths),
      "status": "processing",
      "message": "Processing exams with saved split points...",
      "num_exams": session.total_exams,
      "auto_processed": True
    }

  qr_positions_by_file = None
  session_data["alignment_preparing"] = True
  session_repo.update_metadata(session_id, session_data)
  session_repo.update_status(
    session_id,
    SessionStatus.PREPROCESSING,
    "Preparing alignment images and scanning for alignment..."
  )
  qr_scanner = QRScanner()
  qr_scan_enabled, qr_scan_max_dpi, qr_scan_dpi_steps = _resolve_qr_scan_settings(
    session_data
  )
  stream_id = sse.make_stream_id("upload", session_id)
  if not sse.get_stream(stream_id):
    sse.create_stream(stream_id)
  main_loop = asyncio.get_event_loop()

  def send_progress(message: str, processed: int, total: int) -> None:
    asyncio.run_coroutine_threadsafe(
      sse.send_event(stream_id, "progress", {
        "total": total,
        "processed": processed,
        "matched": 0,
        "progress": int((processed / total) * 100) if total else 0,
        "current_step": processed,
        "total_steps": total,
        "message": message
      }),
      main_loop
    )

  def build_alignment_assets():
    run_id = stage_timing.start_run(
      "alignment", session_id, exams=len(file_paths))
    try:
      return _build_alignment_assets(run_id)
    finally:
      stage_timing.finish_run(run_id)

  def _build_alignment_assets(run_id):
    send_progress("Reading quiz scan layout...", 0, 1)
    with stage_timing.stage("alignment: read/regenerate scan layout", wall=True):
      layout_yaml = _session_layout_yaml(session_data)
    layout_qr_boxes = qr_regions_by_question(layout_yaml)
    qr_positions = None
    total_qr_steps = 0
    max_pages = 0
    page_counts = []
    if qr_scan_enabled and qr_scanner.available:
      import fitz
      for pdf_path in file_paths:
        try:
          doc = fitz.open(str(pdf_path))
          count = doc.page_count
          doc.close()
        except Exception:
          count = 0
        page_counts.append(count)
        total_qr_steps += count
        max_pages = max(max_pages, count)

      qr_positions = {}
      total_files = len(file_paths)
      total_steps = total_qr_steps + max_pages
      if total_qr_steps > 0:
        progress_lock = threading.Lock()
        pages_scanned = {"count": 0}

        def scan_file(index: int, pdf_path: Path) -> tuple[Path, Dict[int, List[Dict]]]:
          per_file_workers = 1 if total_files > 1 else None

          def page_progress(_completed: int, _page_total: int, _message: str) -> None:
            with progress_lock:
              pages_scanned["count"] += 1
              global_completed = pages_scanned["count"]
            send_progress(
              f"Scanning for alignment ({index}/{total_files}) in {pdf_path.name} ({global_completed}/{total_qr_steps} pages)",
              global_completed,
              total_steps
            )

          with stage_timing.use_run(run_id):
            positions: Dict[int, List[Dict]] = {}
            scan_pages = None  # None = every page
            if layout_qr_boxes:
              # Read only the printed QR spots; whole-page scans are kept for
              # pages where a printed code could not be read there.
              with stage_timing.stage("alignment: layout QR spot read (per exam)"):
                found = qr_scanner.fill_missing_positions_from_layout(
                  pdf_path, positions, layout_qr_boxes)
              page_count = page_counts[index - 1]
              scan_pages = []
              for page_index in range(page_count):
                expected = {number for number, boxes in layout_qr_boxes.items()
                            for box in boxes if int(box["page"]) - 1 == page_index}
                read = {pos.get("question_number")
                        for pos in positions.get(page_index, [])}
                if expected - read:
                  scan_pages.append(page_index)
                else:
                  page_progress(0, 0, "")
              log.info("Layout spot read found %d QR code(s) in %s; whole-page "
                       "scan needed for %d of %d page(s)", found, pdf_path.name,
                       len(scan_pages), page_count)
            if scan_pages is None or scan_pages:
              with stage_timing.stage("alignment: QR position scan (per exam)"):
                scanned = qr_scanner.scan_qr_positions_from_pdf(
                  pdf_path,
                  dpi_steps=qr_scan_dpi_steps,
                  progress_callback=page_progress,
                  max_workers=per_file_workers,
                  pages=scan_pages
                )
              for page_index, page_results in scanned.items():
                existing = positions.setdefault(page_index, [])
                known = {pos.get("question_number") for pos in existing}
                existing.extend(pos for pos in page_results
                                if pos.get("question_number") not in known)
          return pdf_path, positions

        max_workers = min(4, total_files, os.cpu_count() or 1)
        qr_phase_started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
          futures = [
            executor.submit(scan_file, index, pdf_path)
            for index, pdf_path in enumerate(file_paths, start=1)
          ]
          for future in concurrent.futures.as_completed(futures):
            pdf_path, positions = future.result()
            qr_positions[pdf_path] = positions
        stage_timing.record(
          f"alignment: QR scan phase ({max_workers} workers)",
          time.perf_counter() - qr_phase_started, run_id=run_id, wall=True)
    else:
      max_pages = 1
      total_qr_steps = 0
      if not qr_scan_enabled:
        send_progress(
          f"Skipping QR scan (disabled, max DPI setting {qr_scan_max_dpi}). Preparing alignment images...",
          0,
          max_pages
        )
      else:
        send_progress("Preparing alignment images...", 0, max_pages)

    alignment_service = ManualAlignmentService()
    def composite_progress(page_index: int, page_total: int, message: str) -> None:
      total_steps = total_qr_steps + page_total
      send_progress(
        message,
        total_qr_steps + page_index,
        total_steps
      )

    with stage_timing.stage("alignment: composite phase", wall=True):
      composites, dimensions, transforms_by_file = alignment_service.create_composite_images(
        file_paths,
        qr_positions_by_file=qr_positions,
        progress_callback=composite_progress,
        qr_layout=layout_qr_boxes,
        timing_run=run_id
      )
    split_started = time.perf_counter()
    split_plan = layout_split_plan(question_layouts(layout_yaml))
    suggested_page_breaks = None
    if split_plan:
      log.info("Suggesting split points from the quiz scan layout: pages %s, page breaks %s",
               split_plan["known_pages"], split_plan["page_breaks"])
      suggested_split_points = alignment_service.suggest_split_points_from_layout(
        split_plan["splits"], dimensions, transforms_by_file)
      suggested_page_breaks = {
        str(page): value for page, value in split_plan["page_breaks"].items()}
      unknown_pages = set(composites) - set(split_plan["known_pages"])
      if unknown_pages:
        # Legacy-spaced questions have no printed bounds: detect lines there.
        log.info("No layout bounds for pages %s; detecting split lines there",
                 sorted(page + 1 for page in unknown_pages))
        detected = alignment_service.suggest_split_points_from_composites(
          {page: composites[page] for page in unknown_pages},
          qr_positions_by_file=qr_positions,
          transforms_by_file=transforms_by_file
        )
        for page, rows in detected.items():
          suggested_split_points[page] = rows
    else:
      suggested_split_points = alignment_service.suggest_split_points_from_composites(
        composites,
        qr_positions_by_file=qr_positions,
        transforms_by_file=transforms_by_file
      )
    stage_timing.record("alignment: suggest split points",
                        time.perf_counter() - split_started, run_id=run_id, wall=True)
    return (composites, dimensions, transforms_by_file, suggested_split_points,
            suggested_page_breaks)

  try:
    (composites, dimensions, transforms_by_file, suggested_split_points,
     suggested_page_breaks) = await asyncio.to_thread(build_alignment_assets)
  except Exception as exc:
    log.error("Alignment preparation failed for session %s", session_id, exc_info=True)
    failed_data = session_repo.get_metadata(session_id) or {}
    failed_data.pop("alignment_preparing", None)
    session_repo.update_metadata(session_id, failed_data)
    session_repo.update_status(
      session_id, SessionStatus.ERROR, f"Alignment preparation failed: {exc}"
    )
    await sse.send_event(stream_id, "error", {
      "error": str(exc),
      "message": f"Alignment preparation failed: {exc}"
    })
    raise HTTPException(status_code=500, detail=f"Alignment preparation failed: {exc}") from exc

  composite_dimensions = {
    str(page_num): [dims[0], dims[1]]
    for page_num, dims in dimensions.items()
  }
  session_data["composite_dimensions"] = composite_dimensions
  file_hash_by_path = {
    Path(k): v["hash"]
    for k, v in session_data.get("file_metadata", {}).items()
  }
  page_transforms = {}
  for pdf_path, transforms in transforms_by_file.items():
    file_hash = file_hash_by_path.get(Path(pdf_path))
    if not file_hash:
      continue
    page_transforms[file_hash] = {
      str(page_num): data for page_num, data in transforms.items()
    }
  session_data["page_transforms"] = page_transforms
  page_dimensions = {
    page_num: {"width": dims[0], "height": dims[1]}
    for page_num, dims in dimensions.items()
  }
  session_data["alignment_assets"] = {
    "composites": composites,
    "page_dimensions": page_dimensions,
    "suggested_split_points": suggested_split_points,
    "suggested_page_breaks": suggested_page_breaks,
  }
  session_data.pop("alignment_preparing", None)
  session_repo.update_metadata(session_id, session_data)
  session_repo.update_status(session_id, SessionStatus.AWAITING_ALIGNMENT,
                             "Alignment ready. Please select split points.")

  await sse.send_event(stream_id, "complete", {
    "total": 1,
    "processed": 1,
    "matched": 0,
    "message": "Alignment ready. Please select split points."
  })

  return {
    "session_id": session_id,
    "files_uploaded": len(file_paths),
    "status": "awaiting_alignment",
    "message": "Alignment ready. Please select split points.",
    "composites": composites,
    "page_dimensions": page_dimensions,
    "num_exams": session.total_exams,
    "suggested_split_points": suggested_split_points,
    "suggested_page_breaks": suggested_page_breaks,
    "auto_processed": False
  }


@router.post("/{session_id}/submit-alignment")
async def submit_alignment(
  session_id: int,
  background_tasks: BackgroundTasks,
  submission: SplitPointsSubmission,
  current_user: dict = Depends(require_instructor)
):
  """
    Submit manual split points and start processing exams (instructor only).

    Args:
        session_id: Session ID
        submission: Model containing split_points dict mapping page_number (as string) -> list of y-positions
    """
  # Retrieve stored file paths from session metadata
  session_repo = SessionRepository()
  session_data = session_repo.get_metadata(session_id)

  if not session_data:
    raise HTTPException(status_code=404,
                        detail="Session not found or no files uploaded")

  # Reconstruct file paths and metadata
  file_paths = [Path(p) for p in session_data["file_paths"]]
  file_metadata = {
    Path(k): v
    for k, v in session_data["file_metadata"].items()
  }

  # Convert split_points from absolute pixels to percentages of page height
  # This makes them resolution-independent
  composite_dimensions = session_data.get("composite_dimensions", {})
  manual_split_points = {}

  for page_str, y_positions in submission.split_points.items():
    page_num = int(page_str)

    # Get composite page height for this page
    if str(page_num) in composite_dimensions:
      page_height = composite_dimensions[str(page_num)][1]  # [width, height]

      # Convert each y-position from pixels to percentage
      percentages = [y_pos / page_height for y_pos in y_positions]
      manual_split_points[page_num] = percentages
    else:
      # Fallback: if no composite dimensions, pass through as-is
      log.warning(
        f"No composite dimensions for page {page_num}, using absolute coordinates"
      )
      manual_split_points[page_num] = y_positions

  # Save split points and settings to session metadata for reuse in future uploads
  session_data["split_points"] = manual_split_points
  session_data["skip_first_region"] = submission.skip_first_region
  session_data["last_page_blank"] = submission.last_page_blank

  session_repo.update_metadata(session_id, session_data)

  log.info(
    f"Saved split points and settings to session metadata for future uploads")

  # Create SSE stream for progress updates
  stream_id = sse.make_stream_id("upload", session_id)
  sse.create_stream(stream_id)

  # Start background processing with manual split points
  background_tasks.add_task(
    process_exam_splits,
    session_id,
    file_paths,
    file_metadata,
    stream_id,
    manual_split_points,  # Pass manual splits
    submission.skip_first_region,  # Pass skip_first_region flag
    submission.last_page_blank  # Pass last_page_blank flag
  )

  # Update session status
  session = session_repo.get_by_id(session_id)
  session.status = SessionStatus.PREPROCESSING
  session.processed_exams = 0
  session.processing_message = 'Processing with manual split points...'
  session_repo.update(session)

  return {
    "session_id": session_id,
    "status": "processing",
    "message": f"Processing {len(file_paths)} exam(s) with manual alignment"
  }


async def process_exam_names(
  session_id: int,
  file_paths: List[Path],
  file_metadata: Dict[Path, Dict],
  stream_id: str
):
  """
    Background task to extract name images and optional AI names (no splitting).
  """
  log = logging.getLogger(__name__)
  log.info(f"Extracting names for {len(file_paths)} files in session {session_id}")

  try:
    session_repo = SessionRepository()
    session = session_repo.get_by_id(session_id)
    if not session:
      log.error(f"Session {session_id} not found")
      return

    session_data = session_repo.get_metadata(session_id) or {}
    page_transforms_by_hash = session_data.get("page_transforms", {})

    mock_roster = bool(session.metadata and session.metadata.get("mock_roster"))
    ai_name_extraction = True
    if session.metadata and "ai_name_extraction" in session.metadata:
      ai_name_extraction = bool(session.metadata.get("ai_name_extraction"))

    canvas_students = []
    roster_source = "none"
    if not mock_roster:
      cached_students_raw = session_data.get("cached_canvas_students")
      cached_students = []
      if isinstance(cached_students_raw, list):
        for entry in cached_students_raw:
          if not isinstance(entry, dict):
            continue
          name = str(entry.get("name") or "").strip()
          try:
            user_id = int(entry.get("user_id"))
          except (TypeError, ValueError):
            continue
          if not name:
            continue
          cached_students.append({"name": name, "user_id": user_id})

      try:
        credential_user_id = session_data.get("canvas_credential_user_id")
        if (not isinstance(credential_user_id, int)
            and CanvasInterface is _DEFAULT_CANVAS_INTERFACE):
          raise ValueError("No Canvas credential user is associated with this upload.")
        canvas_interface = _canvas_for_user(
          credential_user_id if isinstance(credential_user_id, int) else 0,
          use_prod=session.use_prod_canvas,
          privacy_mode="none"
        )
        course = canvas_interface.get_course(session.course_id)
        assignment = course.get_assignment(session.assignment_id)
        students = assignment.get_students(include_names=True)
        canvas_students = [{"name": s.name, "user_id": s.user_id} for s in students]
        roster_source = "canvas"
        session_data["cached_canvas_students"] = canvas_students
        session_data.pop("canvas_roster_error", None)
        session_repo.update_metadata(session_id, session_data)
      except Exception as roster_exc:
        if cached_students:
          canvas_students = cached_students
          roster_source = "cached"
          log.warning(
            "Canvas roster lookup failed for session %s; using cached roster (%s students). Error: %s",
            session_id,
            len(cached_students),
            roster_exc
          )
        else:
          canvas_students = []
          roster_source = "unavailable"
          log.warning(
            "Canvas roster lookup failed for session %s with no cached roster. "
            "Continuing name extraction without roster guidance. Error: %s",
            session_id,
            roster_exc
          )
        session_data["canvas_roster_error"] = canvas_error_message(roster_exc, credential_user_id)
        session_repo.update_metadata(session_id, session_data)

    submission_repo = SubmissionRepository()
    existing_hashes = submission_repo.get_existing_hashes(session_id)

    # Filter out duplicate files
    new_file_paths = []
    for file_path in file_paths:
      file_hash = file_metadata[file_path]["hash"]
      if file_hash in existing_hashes:
        log.info(
          f"Skipping duplicate file: {file_path.name} (hash={file_hash[:8]}..., already processed)"
        )
      else:
        new_file_paths.append(file_path)

    if not new_file_paths:
      log.info("No new files to process (all were duplicates)")
      session_repo.update_status(
        session_id,
        SessionStatus.NAME_MATCHING_NEEDED if not mock_roster else SessionStatus.AWAITING_ALIGNMENT,
        "All uploaded files were duplicates - no new exams added"
      )
      return

    file_paths = new_file_paths
    start_document_id = submission_repo.get_max_document_id(session_id) + 1
    base_total = session.total_exams
    base_processed = session.processed_exams
    base_matched = session.matched_exams

    main_loop = asyncio.get_event_loop()
    total_steps = len(file_paths)
    current_step = {"count": 0}

    def update_progress(processed, matched, message):
      total = base_total + len(file_paths)
      processed_count = base_processed + processed
      matched_count = base_matched + matched

      current_step["count"] += 1
      # Column-only write: reading and rewriting the session (with its
      # alignment composites in metadata) cost ~0.2 s per message.
      SessionRepository().update_progress(
        session_id, total=total, processed=processed_count,
        matched=matched_count, message=message)

      progress_percent = min(100,
                             int((current_step["count"] / total_steps) * 100))

      try:
        asyncio.run_coroutine_threadsafe(
          sse.send_event(
            stream_id, "progress", {
              "total": total,
              "processed": processed_count,
              "matched": matched_count,
              "progress": progress_percent,
              "current_step": current_step["count"],
              "total_steps": total_steps,
              "message": message
            }), main_loop)
      except Exception as e:
        log.error(f"Failed to send SSE event: {e}")

    name_rect = _get_name_rect_from_session_data(session_data)
    processor = ExamProcessor(name_rect=name_rect)
    submissions_to_create = []
    matched_count = 0

    # Name images first (cheap, local), then all model reads together.
    name_images = []
    for index, pdf_path in enumerate(file_paths):
      update_progress(index, 0,
                      f"Extracting name box {index + 1}/{len(file_paths)}: {pdf_path.name}")
      name_images.append(processor.extract_name_image(pdf_path))

    suggestions = {}
    if not mock_roster and ai_name_extraction:
      def read_name(index, candidates):
        if name_box_is_empty(name_images[index]):
          return name_matching.NO_NAME
        name, _ = processor.extract_name(file_paths[index], student_names=candidates)
        return name

      def name_progress(message):
        update_progress(len(file_paths), 0, message)

      suggestions = await asyncio.to_thread(
        name_matching.suggest_matches, len(file_paths), canvas_students,
        read_name, name_progress)

    for index, pdf_path in enumerate(file_paths):
      document_id = index + start_document_id
      name_image = name_images[index]
      suggested_canvas_user_id = None
      suggestion_confidence = None

      if mock_roster:
        student_index = base_total + index + 1
        student_name = f"Student {student_index}"
        approximate_name = student_name
        canvas_user_id = -(student_index)
        matched_count += 1
      else:
        suggestion = suggestions.get(index) or {}
        approximate_name = suggestion.get("name", "")
        student = suggestion.get("student")
        if student:
          # A suggestion is not a confirmed match: the matching screen
          # remains the single place where Canvas assignments are committed.
          suggested_canvas_user_id = student["user_id"]
          suggestion_confidence = suggestion.get("confidence")
          log.info("Suggested name match for %s: %s (%s, score %s)",
                   pdf_path.name, student["name"], suggestion_confidence,
                   suggestion.get("score"))
        student_name = None
        canvas_user_id = None

      submission = Submission(
        id=0,
        session_id=session_id,
        document_id=document_id,
        approximate_name=approximate_name,
        name_image_data=name_image,
        student_name=student_name,
        display_name=None,
        canvas_user_id=canvas_user_id,
        page_mappings=[],
        suggested_canvas_user_id=suggested_canvas_user_id,
        suggestion_confidence=suggestion_confidence,
        total_score=None,
        graded_at=None,
        file_hash=file_metadata[pdf_path]["hash"],
        original_filename=file_metadata[pdf_path]["original_filename"],
        exam_pdf_data=None
      )
      submissions_to_create.append(submission)

    if submissions_to_create:
      submission_repo.bulk_create(submissions_to_create)

    next_status = SessionStatus.NAME_MATCHING_NEEDED
    if mock_roster:
      next_status = SessionStatus.AWAITING_ALIGNMENT
    completion_message = "Name extraction complete"
    if not mock_roster and roster_source == "cached":
      completion_message = (
        "Name extraction complete (Canvas roster unreachable; using cached roster)"
      )
    elif not mock_roster and roster_source == "unavailable":
      completion_message = (
        "Name extraction complete (Canvas roster unavailable; retry Canvas connection before matching)"
      )
    session_repo.update_status(session_id, next_status, completion_message)

    await sse.send_event(
      stream_id, "complete", {
        "total": len(file_paths),
        "matched": matched_count,
        "unmatched": len(file_paths) - matched_count,
        "message": f"{completion_message}: {len(file_paths)} exams processed"
      })

  except Exception as e:
    log.error(f"Error extracting names: {e}", exc_info=True)
    await sse.send_event(stream_id, "error", {
      "error": str(e),
      "message": f"Name extraction failed: {str(e)}"
    })
    error_repo = SessionRepository()
    error_repo.update_status(session_id, SessionStatus.ERROR, f"Name extraction failed: {str(e)}")


async def process_exam_splits(
  session_id: int,
  file_paths: List[Path],
  file_metadata: Dict[Path, Dict],
  stream_id: str,
  manual_split_points: Optional[Dict[int, List[int]]] = None,
  skip_first_region: bool = True,
  last_page_blank: bool = False
):
  """
    Background task to split exams into problems after name matching.
  """
  log = logging.getLogger(__name__)
  log.info(f"Splitting {len(file_paths)} files for session {session_id}")

  try:
    session_repo = SessionRepository()
    session = session_repo.get_by_id(session_id)
    if not session:
      log.error(f"Session {session_id} not found")
      return

    session_data = session_repo.get_metadata(session_id) or {}
    page_transforms_by_hash = session_data.get("page_transforms", {})

    submission_repo = SubmissionRepository()
    problem_repo = ProblemRepository()
    processed_submission_ids = problem_repo.get_submission_ids_with_problems(session_id)

    file_paths_to_process = []
    for file_path in file_paths:
      file_hash = file_metadata[file_path]["hash"]
      submission = submission_repo.get_by_file_hash(session_id, file_hash)
      if not submission:
        log.warning(f"No submission found for file {file_path.name}; skipping")
        continue
      if submission.id in processed_submission_ids:
        log.info(f"Skipping already-processed submission {submission.id}")
        continue
      file_paths_to_process.append(file_path)

    if not file_paths_to_process:
      session_repo.update_status(session_id, SessionStatus.READY, "No new exams to split")
      return

    def estimate_regions_per_exam(sample_path: Path) -> int:
      try:
        import fitz
        doc = fitz.open(str(sample_path))
        total_pages = doc.page_count
        doc.close()
      except Exception:
        return 1

      linear_splits = []
      for page_num in range(total_pages):
        page_height = 1.0
        if manual_split_points and page_num in manual_split_points:
          for pct in manual_split_points.get(page_num, []):
            y_pos = pct * page_height
            if abs(y_pos - page_height) < 0.001 and page_num < total_pages - 1:
              linear_splits.append((page_num + 1, 0.0))
            else:
              linear_splits.append((page_num, y_pos))

      linear_splits.sort(key=lambda x: (x[0], x[1]))
      unique_splits = []
      for split in linear_splits:
        if not unique_splits or split != unique_splits[-1]:
          unique_splits.append(split)
      linear_splits = unique_splits

      if not linear_splits:
        linear_splits = [(0, 0.0), (total_pages - 1, 1.0)]

      if linear_splits[0] != (0, 0.0):
        linear_splits.insert(0, (0, 0.0))
      if linear_splits[-1] != (total_pages - 1, 1.0):
        linear_splits.append((total_pages - 1, 1.0))

      if last_page_blank and total_pages > 0:
        last_page_num = total_pages - 1
        linear_splits = [(page, y) for page, y in linear_splits
                         if page < last_page_num]
        if total_pages > 1 and linear_splits:
          expected_end = (last_page_num - 1, 1.0)
          if linear_splits[-1] != expected_end:
            linear_splits.append(expected_end)

      regions = max(0, len(linear_splits) - 1)
      if skip_first_region and regions > 0:
        regions -= 1

      return max(1, regions)

    base_total = session.total_exams
    base_processed = session.processed_exams
    base_matched = session.matched_exams

    main_loop = asyncio.get_event_loop()
    regions_per_exam = estimate_regions_per_exam(file_paths_to_process[0])
    _, _, qr_prescan_dpi_steps = _resolve_qr_scan_settings(session_data)
    log.info(
      "QR pre-scan settings for session %s: enabled=%s, dpi_steps=%s",
      session_id,
      bool(qr_prescan_dpi_steps),
      qr_prescan_dpi_steps
    )
    qr_prescan_steps_per_region = len(qr_prescan_dpi_steps)
    handwriting_steps_per_region = int(_parse_bool_value(
      session_data.get(LLM_BLANK_DETECTION_ENABLED_KEY), default=True))
    total_steps = len(file_paths_to_process) * (
      1 + regions_per_exam * (
        qr_prescan_steps_per_region + handwriting_steps_per_region)
    )
    total_steps = max(1, total_steps)
    current_step = {"count": 0}
    last_progress_write = {"at": 0.0, "processed": None}

    def update_progress(processed, matched, message, step_increment: int = 1):
      total = base_total
      processed_count = base_processed + processed
      matched_count = base_matched + matched

      current_step["count"] += step_increment
      # The browser follows progress over SSE; the DB copy only serves page
      # reloads. Each SQLite write took ~0.3 s on the server and every region
      # sends several messages, so write at most once a second (and whenever
      # the exam count changes).
      now = time.monotonic()
      if (now - last_progress_write["at"] >= PROGRESS_DB_WRITE_INTERVAL
          or last_progress_write["processed"] != processed_count):
        last_progress_write["at"] = now
        last_progress_write["processed"] = processed_count
        SessionRepository().update_progress(
          session_id, total=total, processed=processed_count,
          matched=matched_count, message=message)

      progress_percent = min(100,
                             int((current_step["count"] / total_steps) * 100))

      try:
        asyncio.run_coroutine_threadsafe(
          sse.send_event(
            stream_id, "progress", {
              "total": total,
              "processed": processed_count,
              "matched": matched_count,
              "progress": progress_percent,
              "current_step": current_step["count"],
              "total_steps": total_steps,
              "message": message
            }), main_loop)
      except Exception as e:
        log.error(f"Failed to send SSE event: {e}")

    name_rect = _get_name_rect_from_session_data(session_data)
    page_transforms_by_file = {}
    for file_path in file_paths_to_process:
      file_hash = file_metadata[file_path]["hash"]
      transforms = page_transforms_by_hash.get(file_hash)
      if transforms:
        page_transforms_by_file[file_path] = transforms
    processor = ExamProcessor(
      name_rect=name_rect,
      qr_prescan_dpi_steps=qr_prescan_dpi_steps,
      handwriting_analysis_enabled=_parse_bool_value(
        session_data.get(LLM_BLANK_DETECTION_ENABLED_KEY), default=True),
      handwriting_user_id=session_data.get("canvas_credential_user_id"),
      qr_layout=qr_regions_by_question(
        session_data.get(SCAN_LAYOUT_YAML_KEY) or session_data.get(QUIZ_YAML_TEXT_KEY))
    )
    if getattr(processor, "qr_layout", None):
      log.info("Using quiz scan layout for QR pre-scan (%d questions)",
               len(processor.qr_layout))
    loop = asyncio.get_event_loop()
    split_run = stage_timing.start_run(
      "split", session_id, exams=len(file_paths_to_process))

    def process_with_timing():
      with stage_timing.use_run(split_run):
        with stage_timing.stage("split: process exams phase", wall=True):
          return processor.process_exams(
            input_files=file_paths_to_process,
            canvas_students=[],
            progress_callback=update_progress,
            document_id_offset=0,
            file_metadata=file_metadata,
            page_transforms_by_file=page_transforms_by_file,
            manual_split_points=manual_split_points,
            skip_first_region=skip_first_region,
            last_page_blank=last_page_blank,
            skip_name_extraction=True,
            mock_roster=False
          )

    matched, unmatched = await loop.run_in_executor(None, process_with_timing)
    save_started = time.perf_counter()

    metadata_repo = ProblemMetadataRepository()
    problem_max_points = metadata_repo.get_all_max_points(session_id)

    with with_transaction() as repos:
      all_submissions_data = matched + unmatched
      all_problems = []
      max_points_to_upsert = {}

      for sub_dto in all_submissions_data:
        if not sub_dto.file_hash:
          continue
        submission = repos.submissions.get_by_file_hash(session_id, sub_dto.file_hash)
        if not submission:
          continue
        if submission.id in processed_submission_ids:
          continue

        repos.submissions.update_processing_data(
          submission.id,
          sub_dto.page_mappings,
          sub_dto.pdf_data
        )

        for prob_dto in sub_dto.problems:
          problem_number = prob_dto.problem_number
          existing_max = repos.metadata.get_max_points(session_id, problem_number)
          if existing_max is not None:
            max_points = existing_max
          else:
            max_points = prob_dto.max_points
            if max_points is not None:
              max_points_to_upsert[problem_number] = max_points

          region_coords = prob_dto.region_coords
          transforms_for_file = page_transforms_by_hash.get(sub_dto.file_hash, {})
          if transforms_for_file and region_coords:
            page_transforms = {}
            start_page = region_coords.get("page_number")
            if start_page is not None:
              transform = transforms_for_file.get(str(start_page))
              if transform:
                page_transforms[str(start_page)] = transform
            end_page = region_coords.get("end_page_number")
            if end_page is not None and end_page != start_page:
              transform = transforms_for_file.get(str(end_page))
              if transform:
                page_transforms[str(end_page)] = transform
            if page_transforms:
              region_coords = dict(region_coords)
              region_coords["page_transforms"] = page_transforms

          problem = Problem(
            id=0,
            session_id=session_id,
            submission_id=submission.id,
            problem_number=problem_number,
            graded=False,
            is_blank=prob_dto.is_blank,
            blank_confidence=prob_dto.blank_confidence,
            blank_method=prob_dto.blank_method,
            blank_reasoning=prob_dto.blank_reasoning,
            max_points=max_points,
            region_coords=region_coords,
            qr_encrypted_data=prob_dto.qr_encrypted_data,
            transcription=getattr(prob_dto, "transcription", None),
            transcription_model=getattr(prob_dto, "transcription_model", None),
            transcription_is_blank=getattr(prob_dto, "transcription_is_blank", None),
            transcription_is_relevant=getattr(prob_dto, "transcription_is_relevant", None)
          )
          all_problems.append(problem)

      if all_problems:
        repos.problems.bulk_create(all_problems)
      for problem_num, max_pts in max_points_to_upsert.items():
        repos.metadata.upsert_max_points(session_id, problem_num, max_pts)

      # Do not mark the session ready until optional load-time AI analysis has
      # populated the same cached fields used by the manual batch action.

    stage_timing.record("split: save submissions/problems to DB",
                        time.perf_counter() - save_started, run_id=split_run, wall=True)

    if _parse_bool_value(
        session_data.get(LLM_BLANK_DETECTION_ENABLED_KEY), default=True):
      analysis_user_id = session_data.get("canvas_credential_user_id")
      if analysis_user_id is None:
        log.warning("Skipping automatic handwriting analysis for session %s: no settings user", session_id)
      else:
        from ..routes.problems import _batch_decipher_handwriting, _create_handwriting_job
        analysis_problem_ids = ProblemRepository().get_ids_for_handwriting_analysis(
          session_id)
        if analysis_problem_ids:
          analysis_job_id = _create_handwriting_job(
            session_id, 0, analysis_problem_ids, "default")
          session_repo.update_status(
            session_id, SessionStatus.PREPROCESSING,
            "Analyzing handwriting for AI blank detection...")
          def batch_with_timing():
            with stage_timing.use_run(split_run):
              with stage_timing.stage(
                  f"split: follow-up handwriting batch ({len(analysis_problem_ids)} responses)",
                  wall=True):
                _batch_decipher_handwriting(
                  analysis_job_id, analysis_problem_ids, "default",
                  int(analysis_user_id), False)
          await asyncio.to_thread(batch_with_timing)

    stage_timing.finish_run(split_run)
    session_repo.update_status(session_id, SessionStatus.READY)
    if _parse_bool_value(
        session_data.get(LLM_BLANK_DETECTION_ENABLED_KEY), default=True):
      # Re-read non-blank answers in the background (question 1 first) to
      # flag transcriptions the model may have invented.
      from ..routes.problems import start_read_check
      start_read_check(session_id, session_data.get("canvas_credential_user_id"))
    await sse.send_event(
      stream_id, "complete", {
        "total": len(file_paths_to_process),
        "matched": len(file_paths_to_process),
        "unmatched": 0,
        "message": "Splitting complete"
      })

  except Exception as e:
    stage_timing.finish_run(locals().get("split_run"))
    log.error(f"Error splitting exams: {e}", exc_info=True)
    await sse.send_event(stream_id, "error", {
      "error": str(e),
      "message": f"Splitting failed: {str(e)}"
    })
    error_repo = SessionRepository()
    error_repo.update_status(session_id, SessionStatus.ERROR, f"Splitting failed: {str(e)}")
