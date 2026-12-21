"""Read handwritten names from all exams and suggest roster matches.

Names are read concurrently, then students are assigned globally (strongest
exam/student pair first) instead of first-come in upload order. Exams left
without a confident match get a second read restricted to the students
nobody has claimed; those suggestions are marked low confidence.
"""
import concurrent.futures
import logging
import os
from typing import Callable, Dict, List, Optional, Tuple

import fuzzywuzzy.fuzz

from . import stage_timing

log = logging.getLogger(__name__)

# Fuzzy score (0-100) needed for a first-pass suggestion, and how far it must
# beat the exam's next-best student so look-alike names are not "high".
HIGH_CONFIDENCE_SCORE = 90
HIGH_CONFIDENCE_MARGIN = 8
# The second round chooses among few names, so a looser score is acceptable;
# the suggestion is still shown as low confidence.
LOW_CONFIDENCE_SCORE = 60


def _env_int(name: str, default: int) -> int:
  try:
    return max(1, int(os.environ.get(name, default)))
  except ValueError:
    return default


NAME_READ_CONCURRENCY = _env_int("NAME_READ_CONCURRENCY", 6)

# read_name returns this when there is no name to read (empty box, or the
# model said no name is written). Such exams skip the second round, where a
# short candidate list would otherwise tempt the model to pick a name.
from .exam_processor import NO_NAME_WRITTEN as NO_NAME  # noqa: E402

ReadName = Callable[[int, Optional[List[str]]], str]


def name_score(read_name: str, roster_name: str) -> int:
  """Similarity of a read name to a roster name (0-100).

  Token-set matching tolerates "Last, First", middle names and order swaps,
  which plain character ratio does not.
  """
  if not read_name or not roster_name:
    return 0
  a, b = read_name.lower().strip(), roster_name.lower().strip()
  return max(fuzzywuzzy.fuzz.ratio(a, b), fuzzywuzzy.fuzz.token_set_ratio(a, b))


def assign_globally(read_names: Dict[int, str], students: List[dict],
                    threshold: int, margin: int = 0) -> Dict[int, Tuple[dict, int]]:
  """Greedy one-to-one assignment, strongest pair first.

  Returns exam index -> (student, score) for pairs scoring >= threshold whose
  score also beats that exam's runner-up student by at least margin.
  """
  pairs = []
  for exam, name in read_names.items():
    scored = sorted(((name_score(name, student["name"]), student)
                     for student in students), key=lambda item: -item[0])
    if not scored:
      continue
    if not margin:
      pairs.extend((score, exam, student["user_id"], student)
                   for score, student in scored if score >= threshold)
      continue
    # Only an exam's clear best student is eligible; if two roster names fit
    # about equally well, leave the exam for the second round.
    best_score, best_student = scored[0]
    runner_up = scored[1][0] if len(scored) > 1 else 0
    if best_score >= threshold and best_score - runner_up >= margin:
      pairs.append((best_score, exam, best_student["user_id"], best_student))
  pairs.sort(key=lambda item: (-item[0], item[1]))
  assigned: Dict[int, Tuple[dict, int]] = {}
  taken = set()
  for score, exam, user_id, student in pairs:
    if exam in assigned or user_id in taken:
      continue
    assigned[exam] = (student, score)
    taken.add(user_id)
  return assigned


def suggest_matches(exam_count: int, students: List[dict], read_name: ReadName,
                    progress: Optional[Callable[[str], None]] = None
                    ) -> Dict[int, dict]:
  """Read every exam's name and suggest students.

  read_name(exam_index, candidate_names) returns the model's reading of that
  exam's name box. Returns exam index -> {"name": read name, "student":
  student or None, "score": int, "confidence": "high" | "low" | None}.
  """
  results = {index: {"name": "", "student": None, "score": 0, "confidence": None}
             for index in range(exam_count)}
  if exam_count == 0:
    return results
  roster = [s["name"] for s in students]
  done = {"count": 0}

  no_name = set()

  def read(index: int, candidates: Optional[List[str]]) -> Tuple[int, str]:
    try:
      name = read_name(index, candidates) or ""
    except Exception as error:
      log.warning("Name read failed for exam %s: %s", index, error)
      name = ""
    if name == NO_NAME:
      no_name.add(index)
      name = ""
    return index, name.strip()

  run = stage_timing.current_run()

  def read_in_run(index, candidates):
    with stage_timing.use_run(run):
      with stage_timing.stage("names: model read"):
        return read(index, candidates)

  workers = max(1, min(NAME_READ_CONCURRENCY, exam_count))
  with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
    futures = [executor.submit(read_in_run, index, roster or None)
               for index in range(exam_count)]
    for future in concurrent.futures.as_completed(futures):
      index, name = future.result()
      results[index]["name"] = name
      done["count"] += 1
      if progress:
        progress(f"Reading names ({done['count']}/{exam_count})")

    if not students:
      return results

    first = assign_globally({i: r["name"] for i, r in results.items() if r["name"]},
                            students, HIGH_CONFIDENCE_SCORE, HIGH_CONFIDENCE_MARGIN)
    for index, (student, score) in first.items():
      results[index].update(student=student, score=score, confidence="high")

    taken = {student["user_id"] for student, _ in first.values()}
    remaining_students = [s for s in students if s["user_id"] not in taken]
    leftover = [i for i, r in results.items()
                if r["student"] is None and i not in no_name]
    if not leftover or not remaining_students:
      return results

    # Second round: a much shorter list of names makes the model's job easier.
    if progress:
      progress(f"Retrying {len(leftover)} unmatched name(s) against "
               f"{len(remaining_students)} remaining student(s)")
    candidates = [s["name"] for s in remaining_students]
    futures = [executor.submit(read_in_run, index, candidates) for index in leftover]
    second_reads = {}
    for future in concurrent.futures.as_completed(futures):
      index, name = future.result()
      if name:
        second_reads[index] = name

  # Keep the first reading too: either may be the closer one.
  combined = {}
  for index in leftover:
    for name in (second_reads.get(index), results[index]["name"]):
      if name:
        combined.setdefault(index, []).append(name)
  pairs = []
  for index, names in combined.items():
    for student in remaining_students:
      score = max(name_score(name, student["name"]) for name in names)
      if score >= LOW_CONFIDENCE_SCORE:
        pairs.append((score, index, student))
  pairs.sort(key=lambda item: (-item[0], item[1]))
  claimed = set()
  for score, index, student in pairs:
    if results[index]["student"] is not None or student["user_id"] in claimed:
      continue
    results[index].update(student=student, score=score, confidence="low")
    if second_reads.get(index):
      results[index]["name"] = second_reads[index]
    claimed.add(student["user_id"])
  return results
