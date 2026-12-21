"""Second-read consistency check for handwriting transcriptions.

A vision model sometimes "reads" an answer into a blank or near-blank box.
Two independent reads of real handwriting usually agree; two reads of
invented text usually do not. Each non-blank first read is therefore read a
second time with sampling enabled, and responses whose reads disagree are
flagged for the Confirm Blanks review (never marked blank automatically).

Runs in the background per session, question by question, so the question
being graded first is checked first.
"""
import concurrent.futures
import logging
import os
import re
import threading
from typing import Callable, Dict, Optional

import fuzzywuzzy.fuzz

from . import stage_timing

log = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
  try:
    return float(os.environ.get(name, default))
  except ValueError:
    return default


def _env_int(name: str, default: int) -> int:
  try:
    return max(1, int(os.environ.get(name, default)))
  except ValueError:
    return default


# Below this similarity (0-100) the two reads are treated as disagreeing.
READ_CHECK_THRESHOLD = _env_float("READ_CHECK_THRESHOLD", 60.0)
# Sampling temperature for the second read: a deterministic re-read would
# just repeat an invented transcription.
READ_CHECK_TEMPERATURE = _env_float("READ_CHECK_TEMPERATURE", 0.8)
# Concurrent second reads per session; small so grading stays responsive.
READ_CHECK_CONCURRENCY = _env_int("READ_CHECK_CONCURRENCY", 2)
READ_CHECK_ENABLED = os.environ.get("READ_CHECK_ENABLED", "true").lower() not in (
  "0", "false", "no")

_lock = threading.Lock()
_running: Dict[int, threading.Thread] = {}


def _normalize(text: str) -> str:
  text = (text or "").lower()
  text = re.sub(r"\[blank\]", " ", text)
  return re.sub(r"[^a-z0-9.=+\-*/^()]+", " ", text).strip()


def read_similarity(first: str, second: str) -> float:
  """How much two transcriptions agree (0-100), ignoring order and spacing.

  Token-set matching forgives reordered lines and small additions, which
  are common between honest reads of messy handwriting.
  """
  a, b = _normalize(first), _normalize(second)
  if not a and not b:
    return 100.0
  if not a or not b:
    return 0.0
  return float(max(fuzzywuzzy.fuzz.token_set_ratio(a, b),
                   fuzzywuzzy.fuzz.ratio(a, b)))


def classify(first: str, second: str, second_is_blank: bool) -> tuple[str, float]:
  """'consistent' or 'inconsistent' for a pair of reads, with similarity."""
  if second_is_blank:
    # The second read saw nothing where the first read text: suspicious.
    return "inconsistent", 0.0
  similarity = read_similarity(first, second)
  status = "consistent" if similarity >= READ_CHECK_THRESHOLD else "inconsistent"
  return status, similarity


SecondRead = Callable[[int], tuple[str, bool]]


def check_session(session_id: int, second_read: SecondRead,
                  repo=None, batch_size: int = 20,
                  should_stop: Optional[Callable[[], bool]] = None) -> int:
  """Check every pending response in a session; returns how many were checked.

  second_read(problem_id) returns (transcription, is_blank) from a fresh,
  sampled read. Failures are recorded as 'error' so they are not retried in
  a tight loop.
  """
  if repo is None:
    from ..repositories import ProblemRepository
    repo = ProblemRepository()
  checked = 0
  run = stage_timing.current_run()

  def check_one(candidate: dict) -> None:
    with stage_timing.use_run(run):
      try:
        with stage_timing.stage("read check: second read"):
          text, is_blank = second_read(candidate["id"])
      except Exception as error:
        log.info("Second read failed for problem %s: %s", candidate["id"], error)
        repo.record_read_check(candidate["id"], "error", None, None)
        return
      status, similarity = classify(candidate["transcription"], text, is_blank)
      repo.record_read_check(candidate["id"], status, text, similarity)
      if status == "inconsistent":
        log.info("Problem %s (Q%s): reads disagree (similarity %.0f)",
                 candidate["id"], candidate["problem_number"], similarity)

  with concurrent.futures.ThreadPoolExecutor(
      max_workers=READ_CHECK_CONCURRENCY,
      thread_name_prefix=f"read-check-{session_id}") as executor:
    while not (should_stop and should_stop()):
      batch = repo.get_read_check_candidates(session_id, limit=batch_size)
      if not batch:
        break
      list(executor.map(check_one, batch))
      checked += len(batch)
  return checked


def start_session_check(session_id: int, second_read: SecondRead) -> bool:
  """Start the background check for a session unless one is running."""
  if not READ_CHECK_ENABLED:
    return False
  with _lock:
    existing = _running.get(session_id)
    if existing and existing.is_alive():
      return False

    def run():
      try:
        checked = check_session(session_id, second_read)
        log.info("Second-read check finished for session %s (%d responses)",
                 session_id, checked)
      except Exception:
        log.exception("Second-read check failed for session %s", session_id)
      finally:
        with _lock:
          if _running.get(session_id) is threading.current_thread():
            _running.pop(session_id, None)

    thread = threading.Thread(target=run, name=f"read-check-{session_id}",
                              daemon=True)
    _running[session_id] = thread
    thread.start()
    return True


def is_running(session_id: int) -> bool:
  with _lock:
    thread = _running.get(session_id)
    return bool(thread and thread.is_alive())
