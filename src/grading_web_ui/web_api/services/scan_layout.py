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
searching the whole problem region.
"""
import logging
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
