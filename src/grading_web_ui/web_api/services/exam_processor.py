"""
Exam processing service - extracts logic from Assignment__Exam

This service handles:
- PDF processing and splitting
- Student name extraction
- Page shuffling and redaction
"""
from types import SimpleNamespace
from typing import Callable, List, Tuple, Optional, Dict
from pathlib import Path
import logging
import os
import base64
import threading
import time
import fitz  # PyMuPDF
import fuzzywuzzy.fuzz
import concurrent.futures
import io
import json

import numpy as np
from PIL import Image

from grading_web_ui import ai_helper

# Import QR scanner service
from . import stage_timing
from .qr_scanner import QRScanner, qr_matches_problem_number
from .problem_service import ProblemService
from .model_settings import (get_default_model,
                             get_transcription_additional_instructions)

# Import DTOs
from ..dtos import SubmissionDTO, ProblemDTO

log = logging.getLogger(__name__)
PRESCAN_DPI_STEPS = [150, 300, 600]

NAME_SIMILARITY_THRESHOLD = 98  # Percentage threshold for auto-accepting fuzzy name matches


def _env_int(name: str, default: int) -> int:
  try:
    return max(1, int(os.environ.get(name, default)))
  except ValueError:
    return default


# Process-wide cap on load-time handwriting requests to Bifrost. Splitting can
# produce regions far faster than the model answers, so without a shared cap an
# upload keeps Bifrost saturated (and starves interactive requests).
# Seven of the model server's eight slots: uploads are model-bound, and one
# slot stays free for graders clicking "Decipher". Override with the env var.
HANDWRITING_LOAD_CONCURRENCY = _env_int("HANDWRITING_LOAD_CONCURRENCY", 7)
_HANDWRITING_LOAD_SLOTS = threading.BoundedSemaphore(HANDWRITING_LOAD_CONCURRENCY)


# Encoded crops allowed to wait for a model slot before region workers pause;
# bounds memory when splitting outpaces the model.
HANDWRITING_QUEUE_DEPTH = _env_int("HANDWRITING_QUEUE_DEPTH", 32)


class _HandwritingQueue:
  """Upload-wide pool for load-time handwriting requests.

  Region workers submit a crop and move on; the result is written onto the
  problem when it arrives (attach_all waits for the stragglers). The shared
  _HANDWRITING_LOAD_SLOTS cap still limits requests across all uploads.
  """

  def __init__(self, analyze: Callable[[str], Optional[dict]]):
    self._analyze = analyze
    self._executor = concurrent.futures.ThreadPoolExecutor(
      max_workers=HANDWRITING_LOAD_CONCURRENCY,
      thread_name_prefix="handwriting-load")
    self._space = threading.BoundedSemaphore(HANDWRITING_QUEUE_DEPTH)
    self._lock = threading.Lock()
    self._pending: List[tuple] = []
    self._timing_run = stage_timing.current_run()

  def submit(self, image_base64: str,
             on_done: Optional[Callable[[], None]] = None
             ) -> concurrent.futures.Future:
    with stage_timing.stage("split: handwriting queue full, region worker paused"):
      self._space.acquire()
    timing_run = stage_timing.current_run() or self._timing_run

    def run():
      try:
        with stage_timing.use_run(timing_run):
          return self._analyze(image_base64)
      finally:
        self._space.release()
        if on_done:
          try:
            on_done()
          except Exception as error:
            log.debug("Handwriting progress callback failed: %s", error)

    return self._executor.submit(run)

  def attach_later(self, future: concurrent.futures.Future, problem) -> None:
    with self._lock:
      self._pending.append((future, problem))

  def attach_all(self) -> None:
    with self._lock:
      pending, self._pending = self._pending, []
    for future, problem in pending:
      _apply_handwriting(problem, future.result())

  def shutdown(self) -> None:
    self._executor.shutdown(wait=True, cancel_futures=True)


def _apply_handwriting(problem, handwriting: Optional[dict]) -> None:
  if handwriting:
    problem.transcription = handwriting["transcription"]
    problem.transcription_model = handwriting["model"]
    problem.transcription_is_blank = handwriting["is_blank"]
    problem.transcription_is_relevant = handwriting["is_relevant"]


# extract_name's answer when the box holds no name (as opposed to "" when the
# model could not be reached). Callers must not store it as a name.
NO_NAME_WRITTEN = "\x00no-name"

# Fraction of dark pixels below which a name box is treated as empty.
NAME_BOX_MIN_INK = 0.001


def name_box_is_empty(image_base64: str) -> bool:
  """True when a name-box image has essentially no ink in it.

  Border lines of the printed box would count as ink, so the outer 8% on
  each side is ignored.
  """
  if not image_base64:
    return True
  try:
    image = Image.open(io.BytesIO(base64.b64decode(image_base64))).convert("L")
  except Exception:
    return False
  width, height = image.size
  inset_x, inset_y = int(width * 0.08), int(height * 0.08)
  if width - 2 * inset_x < 4 or height - 2 * inset_y < 4:
    return False
  pixels = np.asarray(image.crop((inset_x, inset_y, width - inset_x, height - inset_y)))
  return float((pixels < 128).mean()) < NAME_BOX_MIN_INK


class ExamProcessor:
  """
    Reusable exam processing logic extracted from Assignment__Exam.
    Can be used by both the web API and the original CLI.
    """

  def __init__(
      self,
      name_rect: Optional[dict] = None,
      qr_prescan_dpi_steps: Optional[List[int]] = None,
      handwriting_analysis_enabled: bool = False,
      handwriting_user_id: Optional[int] = None,
      qr_layout: Optional[Dict[int, List[Dict[str, float]]]] = None
  ):
    """
        Initialize exam processor.

        Args:
            name_rect: Rectangle coordinates for name detection
                      {x, y, width, height} in pixels
        """
    self.name_rect = name_rect or {
      "x": 350,
      "y": 0,
      "width": 250,
      "height": 100
    }
    self.fitz_name_rect = fitz.Rect([
      self.name_rect["x"],
      self.name_rect["y"],
      self.name_rect["x"] + self.name_rect["width"],
      self.name_rect["y"] + self.name_rect["height"],
    ])
    self.qr_scanner = QRScanner()
    self.problem_service = ProblemService()
    self.handwriting_analysis_enabled = handwriting_analysis_enabled
    self.handwriting_user_id = handwriting_user_id
    # Question number -> QR boxes from the quiz template (scan_layout); page
    # numbers are 1-based as exported by Typst.
    self.qr_layout = qr_layout or {}
    if qr_prescan_dpi_steps is None:
      self.qr_prescan_dpi_steps = list(PRESCAN_DPI_STEPS)
    else:
      normalized_steps = []
      seen = set()
      for raw_dpi in qr_prescan_dpi_steps:
        try:
          dpi = int(raw_dpi)
        except (TypeError, ValueError):
          continue
        if dpi <= 0 or dpi in seen:
          continue
        seen.add(dpi)
        normalized_steps.append(dpi)
      self.qr_prescan_dpi_steps = normalized_steps

    self.ai_helper_class = ai_helper.AI_Helper__Bifrost
    self.name_model = SimpleNamespace(**get_default_model(None))

  def _analyze_handwriting_crop(self, image_base64: str) -> Optional[dict]:
    """Run the load-time default Bifrost request on an already-redacted crop."""
    if not self.handwriting_analysis_enabled or self.handwriting_user_id is None:
      return None
    prompt = (
      "Inspect only the student's handwritten response, ignoring printed exam text, "
      "boxes, QR codes, and page furniture. Return only JSON with is_blank, "
      "is_relevant, and text. is_blank is true only when there is no student "
      "answer attempt. is_relevant is false only when nonblank marks are not an "
      "attempt to answer the visible question. Use [blank] as text when blank.")
    extra = get_transcription_additional_instructions(self.handwriting_user_id)["text"]
    if extra:
      prompt += f"\n\nAdditional transcription instructions:\n{extra}"
    try:
      selection = get_default_model(self.handwriting_user_id)
      slot_wait_started = time.perf_counter()
      with _HANDWRITING_LOAD_SLOTS:
        stage_timing.record("split: handwriting waiting for a model slot",
                            time.perf_counter() - slot_wait_started)
        with stage_timing.stage("split: handwriting model call"):
          response, usage = ai_helper.AI_Helper__Bifrost().query_ai(
              prompt, attachments=[("png", image_base64)],
              candidate_models=[selection["model_id"]], max_response_tokens=4096,
              json_output=True)
      payload = json.loads(response)
      if not isinstance(payload, dict) or not isinstance(payload.get("is_blank"), bool):
        raise ValueError("invalid handwriting-analysis JSON")
      text = payload.get("text", "[blank]" if payload["is_blank"] else "")
      if not isinstance(text, str) or (not text.strip() and not payload["is_blank"]):
        raise ValueError("invalid handwriting transcription")
      relevant = payload.get("is_relevant")
      return {"transcription": text.strip() or "[blank]", "model": f"Bifrost ({usage['model']})", "is_blank": payload["is_blank"], "is_relevant": relevant if isinstance(relevant, bool) else None}
    except Exception as error:
      log.warning("Load-time handwriting analysis failed: %s", error)
      return None

  def process_exams(
      self,
      input_files: List[Path],
      canvas_students: List[dict],
      progress_callback: Optional[callable] = None,
      document_id_offset: int = 0,
      file_metadata: Optional[Dict[Path, Dict]] = None,
      page_transforms_by_file: Optional[Dict[Path, Dict]] = None,
      manual_split_points: Optional[Dict[int, List[int]]] = None,
      skip_first_region: bool = True,
      last_page_blank: bool = False,
      skip_name_extraction: bool = False,
      mock_roster: bool = False
  ) -> Tuple[List[SubmissionDTO], List[SubmissionDTO]]:
    """
        Process exam PDFs.

        Args:
            input_files: List of PDF file paths
            canvas_students: List of student dicts with name and user_id
            progress_callback: Optional callback function(processed, matched, message) for progress updates
            document_id_offset: Starting document_id (useful when adding more exams to existing session)
            file_metadata: Optional dict mapping file_path -> {hash, original_filename}
            manual_split_points: Optional dict mapping page_number -> list of y-positions for manual splits
            skip_first_region: Whether to skip the first region (header/title area) when splitting (default True)
            last_page_blank: Whether to skip the last page (common with odd-numbered page counts, default False)
            skip_name_extraction: Whether to skip AI name extraction and use mock names (default False)
            mock_roster: Whether this is a mock roster session (default False)

        Returns:
            Tuple of (matched_submissions, unmatched_submissions)
            Each submission is a SubmissionDTO containing:
            - document_id, student_name, canvas_user_id
            - problems: List[ProblemDTO] with problem_number, region_coords, is_blank, etc.
            - file_hash, original_filename, pdf_data
        """
    log.info(f"Processing {len(input_files)} exams")
    
    # Early return if no files
    if not input_files:
      return [], []
    
    # Set up page mappings and split points
    page_mappings_by_submission = None
    consensus_break_points = manual_split_points
    
    # Process each PDF
    matched_submissions = []
    unmatched_submissions = []
    unmatched_students = canvas_students.copy()

    # Handwriting requests from every exam share one pool, so the model
    # server sees a steady stream instead of draining to zero at the end of
    # each exam. Results are attached to the problems once all are back.
    handwriting_queue = None
    if self.handwriting_analysis_enabled and self.handwriting_user_id is not None:
      handwriting_queue = _HandwritingQueue(self._analyze_handwriting_crop)
    try:
      self._process_exam_files(
        input_files, progress_callback, document_id_offset, file_metadata,
        page_transforms_by_file, consensus_break_points, skip_first_region,
        last_page_blank, skip_name_extraction, mock_roster, unmatched_students,
        page_mappings_by_submission, matched_submissions, unmatched_submissions,
        handwriting_queue)
      if handwriting_queue:
        self._report_progress(
          progress_callback, len(input_files),
          len(matched_submissions),
          "Waiting for remaining handwriting analysis...", step_increment=0)
        with stage_timing.stage("split: waiting for queued handwriting after splitting",
                                wall=True):
          handwriting_queue.attach_all()
    finally:
      if handwriting_queue:
        handwriting_queue.shutdown()

    log.info(
      f"Matched: {len(matched_submissions)}, Unmatched: {len(unmatched_submissions)}"
    )
    return matched_submissions, unmatched_submissions

  def _process_exam_files(self, input_files, progress_callback, document_id_offset,
                          file_metadata, page_transforms_by_file,
                          consensus_break_points, skip_first_region,
                          last_page_blank, skip_name_extraction, mock_roster,
                          unmatched_students, page_mappings_by_submission,
                          matched_submissions, unmatched_submissions,
                          handwriting_queue):
    for index, pdf_path in enumerate(input_files):
      document_id = index + document_id_offset
      log.info(
        f"Processing exam {index + 1}/{len(input_files)} (document_id={document_id}): {pdf_path.name}"
      )
      
      # Report progress: starting exam
      self._report_progress(
        progress_callback,
        index,
        len(matched_submissions),
        f"Processing exam {index + 1}/{len(input_files)}: {pdf_path.name}"
      )
      
      if mock_roster:
        name_image = self.extract_name_image(pdf_path)
        if unmatched_students:
          suggested_match = unmatched_students.pop(0)
          approximate_name = suggested_match["name"]
          match_confidence = 100
        else:
          suggested_match = None
          approximate_name = ""
          match_confidence = 0
        log.info("  Skipping AI name extraction (mock roster)")
      elif skip_name_extraction:
        name_image = self.extract_name_image(pdf_path)
        approximate_name = ""
        suggested_match = None
        match_confidence = 0
        log.info("  Skipping AI name extraction (manual matching)")
      else:
        # Extract name
        with stage_timing.stage("split: AI name extraction (per exam)"):
          approximate_name, name_image = self.extract_name(
            pdf_path,
            student_names=[s["name"] for s in unmatched_students]
          )
          if approximate_name == NO_NAME_WRITTEN:
            approximate_name = ""
        log.info(f"  Extracted name: {approximate_name}")
      
        # Find suggested match
        suggested_match, match_confidence = self._find_suggested_match(approximate_name, unmatched_students)
      
      # Extract problems from PDF
      def report_prescan(message: str, step_increment: int = 1) -> None:
        self._report_progress(
          progress_callback,
          index,
          len(matched_submissions),
          f"Exam {index + 1}/{len(input_files)}: {message}",
          step_increment=step_increment
        )

      with stage_timing.stage("split: regions + QR + handwriting (per exam)"):
        pdf_data, problems = self.redact_and_extract_regions(
          pdf_path,
          consensus_break_points,
          page_transforms=(page_transforms_by_file or {}).get(pdf_path),
          skip_first_region=skip_first_region,
          last_page_blank=last_page_blank,
          message_callback=report_prescan,
          handwriting_queue=handwriting_queue
        )
      
      auto_matched_student = None
      if suggested_match and match_confidence >= NAME_SIMILARITY_THRESHOLD:
        # Suggestions are intentionally non-binding.  Removing the student
        # from this extraction pass merely prevents duplicate pre-selections.
        unmatched_students = [
          student for student in unmatched_students
          if student["user_id"] != suggested_match["user_id"]
        ]
        log.info(
          "  Suggested match: %s (%s%%) - requires human confirmation",
          suggested_match["name"],
          match_confidence
        )

      # Build submission dict
      submission = self._build_submission_dict(
        document_id,
        approximate_name,
        name_image,
        suggested_match,
        auto_matched_student,
        page_mappings_by_submission,
        problems,
        pdf_data,
        pdf_path,
        file_metadata
      )
      
      if submission.canvas_user_id is not None:
        matched_submissions.append(submission)
      else:
        unmatched_submissions.append(submission)
    
    # Blank detection is handled by AI handwriting analysis; the
    # template-diff heuristic proved unreliable and is no longer applied.
  
  def _report_progress(
    self,
    progress_callback: Optional[callable],
    processed: int,
    matched: int,
    message: str,
    step_increment: int = 1
  ):
    """
    Report progress via callback if provided.

    Args:
        progress_callback: Optional callback function
        processed: Number of submissions processed
        matched: Number of submissions matched
        message: Progress message to display
    """
    if progress_callback:
      progress_callback(
        processed=processed,
        matched=matched,
        message=message,
        step_increment=step_increment
      )

  def _find_suggested_match(
      self,
      approximate_name: str,
      unmatched_students: List[dict]
  ) -> Tuple[Optional[dict], int]:
    """
    Find best fuzzy match for a name among unmatched students.

    Args:
        approximate_name: The extracted student name
        unmatched_students: List of student dicts with name and user_id

    Returns:
        Tuple of (suggested_match, match_confidence)
        suggested_match is None if no good match found
    """
    if not approximate_name or not unmatched_students:
      return None, 0

    best_score = 0
    best_match = None

    for student in unmatched_students:
      score = fuzzywuzzy.fuzz.ratio(student["name"], approximate_name)
      if score > best_score:
        best_score = score
        best_match = student

    # Return suggestion only if meets threshold
    if best_match and best_score >= NAME_SIMILARITY_THRESHOLD:
      log.info(
        f"  Suggested match: {best_match['name']} ({best_score}%) - requires confirmation"
      )
      return best_match, best_score
    elif best_match:
      log.warning(f"  Weak match suggestion: {best_match['name']} at {best_score}%")
    else:
      log.warning(f"  No match found for: {approximate_name}")

    return None, 0
 
  def _build_submission_dict(
      self, document_id: int,
      approximate_name: str,
      name_image: str,
      suggested_match: Optional[dict],
      auto_matched_student: Optional[dict],
      page_mappings_by_submission: Optional[dict],
      problems: List[ProblemDTO],
      pdf_data: Optional[str],
      pdf_path: Path,
      file_metadata: Optional[Dict[Path, Dict]]
  ) -> SubmissionDTO:
    """
    Build submission DTO from extracted data.

    Args:
        document_id: Unique document ID
        approximate_name: Extracted student name
        name_image: Base64 image of name region
        suggested_match: Suggested student match (if any)
        auto_matched_student: Persisted auto-match (if confidence is high enough)
        page_mappings_by_submission: Page mappings for shuffled problems
        problems: List of problem DTOs
        pdf_data: Base64 encoded PDF (None for manual page ranges)
        pdf_path: Path to original PDF
        file_metadata: Optional metadata about uploaded files

    Returns:
        SubmissionDTO
    """
    return SubmissionDTO(
      document_id=document_id,
      approximate_name=approximate_name,
      name_image_data=name_image,
      student_name=auto_matched_student["name"] if auto_matched_student else None,
      canvas_user_id=auto_matched_student["user_id"] if auto_matched_student else None,
      suggested_canvas_user_id=suggested_match["user_id"] if suggested_match else None,
      page_mappings=page_mappings_by_submission[document_id]
      if page_mappings_by_submission else [],
      problems=problems,
      pdf_data=pdf_data,  # Base64 PDF (None for manual page ranges)
      file_hash=file_metadata[pdf_path]["hash"]
      if file_metadata and pdf_path in file_metadata else None,
      original_filename=file_metadata[pdf_path]["original_filename"]
      if file_metadata and pdf_path in file_metadata else pdf_path.name
    )
  
  def extract_name_image(self, pdf_path: Path) -> str:
    """Extract name image from the first page of a PDF."""
    name_image_base64 = ""
    try:
      document = fitz.open(str(pdf_path))
      page = document[0]
      pix = page.get_pixmap(clip=list(self.fitz_name_rect))
      image_bytes = pix.tobytes("png")
      name_image_base64 = base64.b64encode(image_bytes).decode("utf-8")
      document.close()
    except Exception as e:
      log.error(f"Failed to extract name image: {e}")
    return name_image_base64

  def extract_name(
      self,
      pdf_path: Path,
      student_names: Optional[List[str]] = None
  ) -> tuple[str, str]:
    """Extract student name from PDF using AI.

        Returns:
            Tuple of (extracted_name, name_image_base64)
        """
    # First extract the name image (always do this)
    name_image_base64 = self.extract_name_image(pdf_path)

    # A name box with essentially no ink has no name to read; asking anyway
    # invites the model to pick one of the listed names.
    if name_box_is_empty(name_image_base64):
      log.info("Name box in %s is empty; skipping AI name read", pdf_path.name)
      return NO_NAME_WRITTEN, name_image_base64

    # Then try AI name extraction (may fail if AI service unavailable)
    try:
      query = ("What name is written in this picture? Please respond with only "
               "the name. If no name is written (the box is empty or only has "
               "stray marks), respond with exactly NONE.")
      if student_names:
        query += ("\n\nPossible names (use as guide; only choose one if it is "
                  "actually written):\n - " + "\n - ".join(sorted(student_names)))

      response, _ = self.ai_helper_class().query_ai(
        query,
        attachments=[("png", name_image_base64)],
        candidate_models=[self.name_model.model_id]
      )
      name = response.strip().strip('"').strip()
      if name.upper().rstrip(".") in ("NONE", "NO NAME", "N/A", "BLANK", "[BLANK]"):
        return NO_NAME_WRITTEN, name_image_base64
      return name, name_image_base64
    except Exception as e:
      log.warning(
        f"AI name extraction failed (falling back to image only): {e}")
      # Return empty name but still include the image so user can manually match
      return "", name_image_base64

  def redact_and_extract_regions(
      self,
      pdf_path: Path,
      split_points: Dict[int, List[int]],
      page_transforms: Optional[Dict] = None,
      skip_first_region: bool = True,
      last_page_blank: bool = False,
      message_callback: Optional[callable] = None,
      handwriting_queue: Optional["_HandwritingQueue"] = None
  ) -> Tuple[str, List[ProblemDTO]]:
    """
        Redact names and extract problem regions using manual split points.
        Returns PDF data once and region metadata for each problem.
        Supports cross-page regions by linearizing split points across all pages.

        Args:
            pdf_path: Path to PDF file
            split_points: Dict mapping page_number -> list of y-positions (manual split points from alignment UI)
            detect_blank: Whether to detect blank/unanswered problems
            blank_confidence_threshold: Confidence threshold (0-1) for using AI verification
            use_ai_for_borderline: Whether to use AI for low-confidence detections
            problem_max_points: Shared dict for caching max points by problem number
            extract_max_points_enabled: Whether to extract max points from images
            skip_first_region: Whether to skip the first region (header/title area) on page 0
            last_page_blank: Whether to skip the last page (common with odd-numbered page counts)

        Returns:
            Tuple of (pdf_base64, problems_list)
            - pdf_base64: Base64 encoded redacted PDF
            - problems_list: List of problem dicts with region metadata
        """
    # IMPORTANT: Open PDF TWICE - once for QR scanning (unredacted), once for final output (redacted)
    # This ensures QR codes on the first page aren't covered by the name redaction box
    owns_queue = False
    if (handwriting_queue is None and self.handwriting_analysis_enabled
        and self.handwriting_user_id is not None):
      # Direct callers get a private queue drained before returning.
      handwriting_queue = _HandwritingQueue(self._analyze_handwriting_crop)
      owns_queue = True
    pdf_document_original = fitz.open(str(pdf_path))
    pdf_document = fitz.open(str(pdf_path))
    total_pages = pdf_document.page_count

    # Pre-scan QR codes on the ORIGINAL unredacted PDF before applying redaction
    # This is crucial because the redaction box may cover QR codes on the first page
    # We need to do this BEFORE redaction but AFTER calculating linear splits
    qr_data_by_problem = {}  # Will map problem_number -> qr_data
    handwriting_by_problem = {}
    region_height_by_problem = {}  # 150 DPI render heights from the pre-scan

    # We'll scan QR codes after creating the linear splits (below)

    # Now redact name area on first page
    if total_pages > 0:
      pdf_document[0].draw_rect(self.fitz_name_rect,
                                color=(0, 0, 0),
                                fill=(0, 0, 0))

    # Save redacted PDF as base64 (once for the entire submission)
    with stage_timing.stage("split: redact + serialize exam PDF"):
      pdf_bytes = pdf_document.tobytes()
      pdf_base64 = base64.b64encode(pdf_bytes).decode("utf-8")

    # Create a linear list of all split points across pages
    # Each split point is (page_num, y_position)
    # Only add splits that were explicitly provided by the user
    # NOTE: split_points now contain percentages (0.0-1.0), not absolute pixels
    linear_splits = []

    for page_num in range(total_pages):
      page = pdf_document[page_num]
      page_height = page.rect.height

      # Get split percentages for this page and convert to absolute coordinates
      line_percentages = split_points.get(page_num, [])
      # Convert from percentage of page height to absolute y-coordinate
      line_positions = [pct * page_height for pct in line_percentages]
      for pct, y_pos in sorted(zip(line_percentages, line_positions),
                               key=lambda item: item[1]):
        # Normalize splits at page boundaries:
        # If a split is at the very bottom of a page (within 1pt tolerance),
        # treat it as being at the top of the next page instead
        if abs(y_pos - page_height) < 1.0 and page_num < total_pages - 1:
          # This is a page boundary split - move it to start of next page
          log.debug(
            f"Normalizing page boundary split: ({page_num}, {y_pos}) -> ({page_num + 1}, 0)"
          )
          linear_splits.append((page_num + 1, 0, 0.0))
        else:
          linear_splits.append((page_num, y_pos, pct))

    # Sort splits chronologically (by page, then by y-position)
    linear_splits.sort(key=lambda x: (x[0], x[1]))

    # Remove duplicate splits (can happen if user manually added a split at y=0 of next page)
    unique_splits = []
    for split in linear_splits:
      if not unique_splits or split[:2] != unique_splits[-1][:2]:
        unique_splits.append(split)
    linear_splits = unique_splits

    # If no splits were provided, use the entire PDF as one problem
    if not linear_splits:
      log.warning("No split points found, treating entire PDF as one problem")
      linear_splits = [(0, 0, 0.0),
                       (total_pages - 1,
                        pdf_document[total_pages - 1].rect.height, 1.0)]

    # Add a split at the start if not present (problems start from top of page 0)
    if linear_splits[0][:2] != (0, 0):
      linear_splits.insert(0, (0, 0, 0.0))
      log.debug("Inserted starting split at (0, 0)")

    # Add final split at end of last page if not present
    last_page = pdf_document[total_pages - 1]
    last_split = (total_pages - 1, last_page.rect.height, 1.0)
    if linear_splits[-1][:2] != last_split[:2]:
      linear_splits.append(last_split)
      log.debug(f"Inserted ending split at {last_split}")

    log.info(
      f"Created linear split list with {len(linear_splits)} splits across {total_pages} pages"
    )
    log.info(f"Linear splits: {linear_splits}")

    # Filter out last page if requested (common with odd-numbered page counts)
    if last_page_blank and total_pages > 0:
      last_page_num = total_pages - 1
      # Remove all splits that reference the last page
      splits_before_filter = len(linear_splits)
      linear_splits = [(page, y, pct) for page, y, pct in linear_splits
                       if page < last_page_num]

      # Ensure we have an ending split at the bottom of the second-to-last page
      if total_pages > 1 and linear_splits:
        second_to_last_page = pdf_document[last_page_num - 1]
        expected_end = (last_page_num - 1, second_to_last_page.rect.height,
                        1.0)
        if linear_splits[-1][:2] != expected_end[:2]:
          linear_splits.append(expected_end)
          log.debug(
            f"Added ending split at bottom of page {last_page_num - 1}")

      splits_removed = splits_before_filter - len(linear_splits)
      log.info(
        f"Skipping last page (page {last_page_num}) - removed {splits_removed} split(s)"
      )
      log.info(f"Updated linear splits: {linear_splits}")

    # Determine starting index for problem extraction
    # If skip_first_region is True, skip the first split pair (header region)
    start_index = 1 if skip_first_region else 0
    total_regions = max(0, len(linear_splits) - 1 - start_index)

    # Progress messages can also be emitted after the optional QR pre-scan
    # (for example, while recording handwriting-analysis progress). Keep the
    # helper available regardless of whether QR scanning is enabled.
    callback_lock = threading.Lock()

    def safe_message(message: str, step_increment: int = 1) -> None:
      if message_callback:
        waited = time.perf_counter()
        with callback_lock:
          stage_timing.record("split: progress lock wait",
                              time.perf_counter() - waited)
          with stage_timing.stage("split: progress update (DB write + SSE)"):
            message_callback(message, step_increment=step_increment)

    if skip_first_region and len(linear_splits) > 1:
      log.info(
        f"Skipping first region (header/title area): from {linear_splits[0]} to {linear_splits[1]}"
      )

    # NOW scan QR codes from the linearized problem regions (BEFORE redaction)
    # This must happen after linear_splits is calculated but before problems are created
    if self.qr_scanner.available and self.qr_prescan_dpi_steps:
      log.info(
        f"Pre-scanning {len(linear_splits) - 1 - start_index} problem regions for QR codes from unredacted PDF..."
      )
      problem_number_prescan = 1
      total_prescan = total_regions

      regions = []
      for i in range(start_index, len(linear_splits) - 1):
        start_page, start_y, start_pct = linear_splits[i]
        end_page, end_y, end_pct = linear_splits[i + 1]

        # Adjust end point if needed (same logic as problem extraction)
        if end_y == 0 and end_page > start_page:
          end_page = end_page - 1
          end_y = pdf_document_original[end_page].rect.height
          end_pct = 1.0
        regions.append(
          (problem_number_prescan, start_page, start_y, start_pct, end_page, end_y, end_pct)
        )
        problem_number_prescan += 1

      def render_region(local_doc, region, dpi: int):
        _, start_page, start_y, start_pct, end_page, end_y, end_pct = region
        return self.problem_service.render_region_image(
          local_doc, start_page, start_y, end_page, end_y,
          start_y_pct=start_pct,
          end_y_pct=end_pct if start_page == end_page else None,
          end_page_y_pct=end_pct if start_page != end_page else None,
          page_transforms=page_transforms, dpi=dpi)

      def scan_layout_qr(local_doc, problem_num) -> Optional[dict]:
        for box in self.qr_layout.get(problem_num, []):
          page_index = int(box["page"]) - 1
          if not 0 <= page_index < local_doc.page_count:
            continue
          crop = self.problem_service.render_page_fraction(
            local_doc, page_index, box, page_transforms=page_transforms,
            dpi=300, pad=0.5)
          qr_data = self.qr_scanner.scan_qr_from_pil_image(crop, upscale=True)
          if qr_data:
            return qr_data
        return None

      def scan_region(region, local_doc, base_image) -> Optional[dict]:
        """Step up through the configured DPIs until a matching QR decodes.

        base_image is the region already rendered at 150 DPI; it is reused for
        that step instead of rendering the region a second time.
        """
        problem_num = region[0]
        qr_data = None
        for dpi_index, dpi in enumerate(self.qr_prescan_dpi_steps):
          log.info(
            f"Pre-scan problem {problem_num}/{total_prescan} at {dpi} DPI"
          )
          if dpi_index == 0:
            # First step does the work: a small layout crop at 300 DPI when the
            # quiz template says where the code is, else the 150 DPI region.
            # Both get the 2x/4x LANCZOS upscale that dense printed codes need;
            # it is cheap here because neither image is a large render.
            with stage_timing.stage("split: QR layout-crop decode"):
              qr_data = scan_layout_qr(local_doc, problem_num)
            if qr_data is None:
              with stage_timing.stage("split: QR whole-region decode (no layout hit)"):
                qr_data = self.qr_scanner.scan_qr_from_pil_image(base_image, upscale=True)
          else:
            with stage_timing.stage(f"split: QR step-up retry at {dpi} DPI"):
              image = render_region(local_doc, region, dpi)
              qr_data = self.qr_scanner.scan_qr_from_pil_image(image, upscale=False)
              del image
          if qr_data and not qr_matches_problem_number(qr_data, problem_num):
            log.warning(
              "Pre-scan problem %s: ignoring QR payload for question %s",
              problem_num,
              qr_data.get("question_number")
            )
            qr_data = None
          step_increment = 1
          remaining_steps = len(self.qr_prescan_dpi_steps) - dpi_index - 1
          if qr_data and remaining_steps > 0:
            step_increment += remaining_steps
          safe_message(
            f"Pre-scan problem {problem_num}/{total_prescan} at {dpi} DPI",
            step_increment=step_increment
          )
          if qr_data:
            if dpi > 150:
              log.info(
                f"QR code found at {dpi} DPI (after trying lower resolutions)")
            else:
              safe_message(
                f"QR code found at {dpi} DPI for problem {problem_num}/{total_prescan}",
                step_increment=0
              )
            break
        return qr_data

      # Region workers only render, encode and decode QR codes (handwriting
      # goes to the upload-wide queue), so they are CPU bound.
      max_workers = min(4, os.cpu_count() or 1)
      timing_run = stage_timing.current_run()

      def scan_with_handwriting(region):
        with stage_timing.use_run(timing_run):
          with stage_timing.stage("split: region task total (per region)"):
            return _scan_with_handwriting(region)

      def _scan_with_handwriting(region):
        problem_num = region[0]
        local_doc = fitz.open(str(pdf_path))
        try:
          with stage_timing.stage("split: render region at 150 DPI"):
            base_image = render_region(local_doc, region, 150)
          region_height = base_image.height
          handwriting_future = None
          if self.handwriting_analysis_enabled and self.handwriting_user_id is not None:
            with stage_timing.stage("split: encode region PNG for model"):
              encoded = self.problem_service.image_to_base64_png(base_image)
            handwriting_future = handwriting_queue.submit(
              encoded, on_done=lambda: safe_message(
                f"Handwriting analysis complete for problem {problem_num}",
                step_increment=1))
            del encoded
          qr_data = scan_region(region, local_doc, base_image)
          del base_image
        finally:
          local_doc.close()
        # The handwriting result is attached to the problem once it arrives;
        # this worker moves straight on to the next region.
        return problem_num, qr_data, handwriting_future, region_height
      pool_started = time.perf_counter()
      with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(scan_with_handwriting, region) for region in regions]
        for future in concurrent.futures.as_completed(futures):
          problem_num, qr_data, handwriting, region_height = future.result()
          handwriting_by_problem[problem_num] = handwriting
          region_height_by_problem[problem_num] = region_height
          if qr_data:
            log.info(
              f"Pre-scan: Problem {problem_num}: Found QR code with max_points={qr_data['max_points']}"
            )
            qr_data_by_problem[problem_num] = qr_data
          else:
            log.debug(
              f"Pre-scan: Problem {problem_num}: No QR code found")
      stage_timing.record(f"split: region pool wall ({max_workers} workers, per exam)",
                          time.perf_counter() - pool_started)

      log.info(
        f"Pre-scan complete: Found {len(qr_data_by_problem)} QR codes out of {problem_number_prescan - 1} problems"
      )

    # Close original PDF - we're done with it
    pdf_document_original.close()
    build_started = time.perf_counter()

    # Now create problems from consecutive split pairs
    problems = []
    problem_number = 1

    for i in range(start_index, len(linear_splits) - 1):
      start_page, start_y, start_pct = linear_splits[i]
      end_page, end_y, end_pct = linear_splits[i + 1]

      # Special case: if end_y is 0 (top of page), the region actually ends
      # at the bottom of the PREVIOUS page, not at the top of end_page
      if end_y == 0 and end_page > start_page:
        end_page = end_page - 1
        end_y = pdf_document[end_page].rect.height
        end_pct = 1.0
        log.debug(
          f"Adjusted end point from top of page {end_page + 1} to bottom of page {end_page}"
        )

      log.debug(
        f"Problem {problem_number}: from ({start_page}, {start_y}) to ({end_page}, {end_y})"
      )
      log.info(
        f"Exam region {problem_number}: pages {start_page + 1}-{end_page + 1}"
      )

      # region_height is the 150 DPI render height. Reuse the pre-scan's
      # render when there was one; otherwise render once just to measure it.
      region_height = region_height_by_problem.get(problem_number)
      if region_height is None:
        region_height = self.problem_service.render_region_image(
          pdf_document,
          start_page,
          start_y,
          end_page,
          end_y,
          start_y_pct=start_pct,
          end_y_pct=end_pct if start_page == end_page else None,
          end_page_y_pct=end_pct if start_page != end_page else None,
          page_transforms=page_transforms,
        ).height

      # Build region coordinates dict
      region_coords = {
        "page_number": start_page,
        "region_y_start": int(start_y),
        "region_y_end": int(end_y) if start_page == end_page else int(
          pdf_document[start_page].rect.height),
        "region_y_start_pct": start_pct,
        "region_y_end_pct": end_pct if start_page == end_page else 1.0,
        "region_height": region_height,
      }

      # For cross-page problems, add end page info
      if end_page != start_page:
        region_coords["end_page_number"] = end_page
        region_coords["end_region_y"] = int(end_y)
        region_coords["end_region_y_pct"] = end_pct
        log.info(
          f"Problem {problem_number} spans multiple pages: {start_page} to {end_page}"
        )

      # Check if we have pre-scanned QR data for this problem
      qr_data = qr_data_by_problem.get(problem_number)
      max_points = None
      qr_encrypted_data = None

      if qr_data:
        log.info(
          f"Problem {problem_number}: Using pre-scanned QR code data with max_points={qr_data['max_points']}"
        )
        max_points = qr_data["max_points"]
        qr_encrypted_data = qr_data.get("encrypted_data")

      # Create ProblemDTO
      problem = ProblemDTO(
        problem_number=problem_number,
        region_coords=region_coords,
        is_blank=False,
        blank_confidence=0.0,
        max_points=max_points,
        qr_encrypted_data=qr_encrypted_data
      )

      handwriting_future = handwriting_by_problem.get(problem_number)
      if handwriting_future is not None:
        handwriting_queue.attach_later(handwriting_future, problem)
      elif self.handwriting_analysis_enabled and message_callback:
        # No request was made for this region (QR pre-scan disabled);
        # keep the progress total consistent.
        safe_message(
          f"Handwriting analysis complete for problem {problem_number}/{total_regions}",
          step_increment=1)

      problems.append(problem)
      problem_number += 1

    pdf_document.close()
    stage_timing.record("split: build problem records (per exam)",
                        time.perf_counter() - build_started)

    if owns_queue:
      try:
        handwriting_queue.attach_all()
      finally:
        handwriting_queue.shutdown()

    return pdf_base64, problems
