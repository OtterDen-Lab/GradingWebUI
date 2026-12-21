"""Read QuizGenerator scan-layout metadata (QR positions) from uploaded quiz YAML.

Newer QuizGenerator Typst builds attach a ``scan_layout`` block to each
question entry in the replay YAML:

  scan_layout:
    version: 1
    coordinates: page_fraction_top_left
    placements:
      - number: 3
        qr_regions: [{page: 1, left: .., top: .., right: .., bottom: ..}]

The split pre-scan uses these to decode each QR from a small crop instead of
searching the whole problem region. Alignment uses the printed QR positions as
fixed targets, and split suggestions come from each question's printed top.

Replay YAMLs from before scan_layout existed can be re-laid out with Typst
(``regenerate_scan_layout``); that is optional and fails soft.
"""
import json
import logging
import os
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional

import yaml

log = logging.getLogger(__name__)

_REGION_KEYS = ("page", "left", "top", "right", "bottom")


def _walk(node: Any):
  if isinstance(node, dict):
    yield node
    for value in node.values():
      yield from _walk(value)
  elif isinstance(node, list):
    for value in node:
      yield from _walk(value)


def _valid_region(region: Any) -> bool:
  if not isinstance(region, dict):
    return False
  if not all(isinstance(region.get(key), (int, float)) for key in _REGION_KEYS):
    return False
  return (0 <= region["left"] < region["right"] <= 1 and
          0 <= region["top"] < region["bottom"] <= 1 and region["page"] >= 0)


def qr_regions_by_question(yaml_text: Optional[str]) -> Dict[int, List[Dict[str, float]]]:
  """Map printed question number -> QR regions (page index, page fractions)."""
  if not yaml_text:
    return {}
  try:
    docs = list(yaml.safe_load_all(yaml_text))
  except yaml.YAMLError as exc:
    log.warning("Could not parse quiz YAML for scan layout: %s", exc)
    return {}

  regions: Dict[int, List[Dict[str, float]]] = {}
  for node in _walk(docs):
    layout = node.get("scan_layout")
    if not isinstance(layout, dict):
      continue
    if layout.get("coordinates", "page_fraction_top_left") != "page_fraction_top_left":
      continue
    for placement in layout.get("placements") or []:
      if not isinstance(placement, dict):
        continue
      number = placement.get("number")
      if not isinstance(number, int):
        continue
      for region in placement.get("qr_regions") or []:
        if _valid_region(region):
          regions.setdefault(number, []).append(
            {key: region[key] for key in _REGION_KEYS})
  return regions


def question_layouts(yaml_text: Optional[str]) -> Dict[int, Dict[str, List[Dict[str, float]]]]:
  """Map question number -> {"regions": [...], "qr_regions": [...]}.

  Page numbers are 1-based. Questions without allocated bounds (legacy
  spacing) keep only their QR regions, if any.
  """
  if not yaml_text:
    return {}
  try:
    docs = list(yaml.safe_load_all(yaml_text))
  except yaml.YAMLError as exc:
    log.warning("Could not parse quiz YAML for scan layout: %s", exc)
    return {}

  layouts: Dict[int, Dict[str, List[Dict[str, float]]]] = {}
  for node in _walk(docs):
    layout = node.get("scan_layout")
    if not isinstance(layout, dict):
      continue
    if layout.get("coordinates", "page_fraction_top_left") != "page_fraction_top_left":
      continue
    for placement in layout.get("placements") or []:
      if not isinstance(placement, dict) or not isinstance(placement.get("number"), int):
        continue
      entry = layouts.setdefault(placement["number"], {"regions": [], "qr_regions": []})
      # Legacy-spaced questions can still carry regions for their extra
      # answer pages; those regions say nothing about where the question
      # starts.
      entry["allocated"] = placement.get("boundary_status", "allocated") == "allocated"
      for key in ("regions", "qr_regions"):
        for region in placement.get(key) or []:
          if _valid_region(region):
            entry[key].append({k: region[k] for k in _REGION_KEYS})
  return layouts


def _is_allocated(entry: Dict[str, Any]) -> bool:
  return bool(entry["regions"]) and entry.get("allocated", True)


def has_scan_layout(yaml_text: Optional[str]) -> bool:
  return bool(question_layouts(yaml_text))


def layout_split_fractions(
    layouts: Dict[int, Dict[str, List[Dict[str, float]]]]
) -> Dict[int, List[float]]:
  """Printed split lines: 0-based page -> sorted top fractions.

  Each allocated question starts at the top of its first region; the last
  question runs to the end of the exam, as the extractor already assumes.
  Returns {} unless every question is allocated, since a partial set of
  lines would merge or misnumber questions.
  """
  if not layouts or any(not _is_allocated(entry) for entry in layouts.values()):
    return {}
  splits: Dict[int, set] = {}
  for number in sorted(layouts):
    first = min(layouts[number]["regions"], key=lambda r: (r["page"], r["top"]))
    splits.setdefault(int(first["page"]) - 1, set()).add(round(first["top"], 6))
  return {page: sorted(values) for page, values in splits.items()}


# A question whose printed top is this close to the top of its page is "first
# on the page": split at the page boundary rather than at the header margin.
PAGE_START_FRACTION = 0.08


def layout_split_plan(
    layouts: Dict[int, Dict[str, List[Dict[str, float]]]]
) -> Optional[Dict[str, Any]]:
  """Split lines and page-break decisions from the printed layout.

  Returns {"splits": {0-based page: [fractions]}, "page_breaks": {0-based
  page: bool}, "known_pages": [0-based pages]} or None when the layout
  has no regions at all.

  A page is "known" when an allocated question's region lies on it, or it
  is an extra answer page of a legacy-spaced question; its split lines come
  from the layout (none, for an extra answer page). page_breaks[p] is decided for every
  boundary whose next page is known: it breaks only when a question is first
  on that page (and that question's in-page line is dropped in favour of the
  boundary). Continuation pages (extra_pages) therefore never break.
  Legacy-spaced questions only have regions for their extra answer pages;
  the pages they start on are left out so the caller can fall back to line
  detection there.
  """
  allocated = {number: entry for number, entry in layouts.items()
               if _is_allocated(entry)}
  # Extra answer pages of legacy-spaced questions: the question continues
  # onto them, so nothing starts there and the boundary before them is not
  # a break.
  continuation_pages = {int(region["page"]) - 1
                        for entry in layouts.values()
                        if entry["regions"] and not _is_allocated(entry)
                        for region in entry["regions"]}
  if not allocated and not continuation_pages:
    return None

  known_pages = {int(region["page"]) - 1
                 for entry in allocated.values() for region in entry["regions"]}
  known_pages = sorted(known_pages | continuation_pages)
  splits: Dict[int, set] = {}
  starts = []
  for number in sorted(allocated):
    first = min(allocated[number]["regions"], key=lambda r: (r["page"], r["top"]))
    page = int(first["page"]) - 1
    starts.append((page, first["top"]))
    splits.setdefault(page, set()).add(round(first["top"], 6))

  page_breaks = {page - 1: False for page in known_pages if page > 0}
  for page, top in starts:
    if page > 0 and top <= PAGE_START_FRACTION:
      page_breaks[page - 1] = True
      splits[page].discard(round(top, 6))

  return {
    "splits": {page: sorted(values) for page, values in splits.items() if values},
    "page_breaks": page_breaks,
    "known_pages": known_pages,
  }


def typst_available() -> bool:
  return shutil.which("typst") is not None


def regenerate_scan_layout(yaml_text: str, timeout: float = 60.0) -> Optional[str]:
  """Re-lay out a replay YAML with Typst and return it with scan_layout added.

  Positions depend only on the template and the question definitions, not the
  random seed (QuizGenerator refuses to attach a layout that varies between
  copies), so one render is representative. Returns None, with a log line,
  if Typst is missing, the YAML cannot be rendered, or nothing was allocated.
  """
  if not typst_available():
    log.info("Typst is not installed; skipping scan-layout regeneration")
    return None
  try:
    from QuizGenerator.generation.quiz import Quiz
    from QuizGenerator.generation.scan_layout import (
      attach_shared_scan_layout, collect_scan_layout)
    from QuizGenerator.generate import _iter_question_entries
  except Exception as exc:  # pragma: no cover - depends on installed version
    log.warning("QuizGenerator cannot regenerate scan layout: %s", exc)
    return None

  try:
    docs = [doc for doc in yaml.safe_load_all(yaml_text) if isinstance(doc, dict)]
    if not docs:
      return None
    quizzes = Quiz.from_exam_dicts(yaml.safe_load_all(yaml_text))
    with tempfile.TemporaryDirectory(prefix="scan-layout-") as work_dir:
      for doc, quiz in zip(docs, quizzes):
        typst_text = quiz.get_quiz(rng_seed=0).render(
          "typst", embed_images_typst=True, show_pdf_aids=True)
        source = os.path.join(work_dir, "layout.typ")
        with open(source, "w", encoding="utf-8") as handle:
          handle.write(typst_text)
        result = subprocess.run(
          ["typst", "eval", "query(<scan-layout>)", "--root", "/", "--in", source],
          capture_output=True, text=True, timeout=timeout, cwd=work_dir)
        if result.returncode:
          log.warning("Typst scan-layout query failed: %s", result.stderr.strip()[:500])
          return None
        layout = collect_scan_layout(json.loads(result.stdout))
        attach_shared_scan_layout(list(_iter_question_entries(doc)), layout)
  except subprocess.TimeoutExpired:
    log.warning("Typst scan-layout query timed out after %ss", timeout)
    return None
  except Exception as exc:
    log.warning("Could not regenerate scan layout: %s", exc, exc_info=True)
    return None

  regenerated = yaml.safe_dump_all(docs, sort_keys=False)
  if not has_scan_layout(regenerated):
    log.info("Regenerated layout has no QR or question regions")
    return None
  return regenerated
