"""
Manual alignment service - creates composite images and handles user-defined split points
"""
from typing import List, Dict, Optional, Tuple
import math
import time
import os
import concurrent.futures
from pathlib import Path
import logging
import base64
import numpy as np
from PIL import Image
import io
import fitz

from . import stage_timing

log = logging.getLogger(__name__)



def _build_brightness_alpha() -> "np.ndarray":
  """Alpha for every possible RGB channel sum (0..765).

  Very dark ink (<10% brightness) is opaque, near-white paper (>90%) is 5%
  opaque, and the ramp between is linear.
  """
  brightness = np.arange(766, dtype=np.float32) / 3.0
  normalized = brightness / 255.0
  darkness_threshold = 0.1
  light_threshold = 0.9
  return np.where(
    normalized < darkness_threshold,
    1.0,
    np.where(
      normalized > light_threshold,
      0.05,
      1.0 - ((normalized - darkness_threshold) /
             (light_threshold - darkness_threshold)) * 0.95)).astype(np.float32)


_BRIGHTNESS_ALPHA = _build_brightness_alpha()


def _render_page_image(page, target_dimensions: Optional[tuple[int, int]]
                       ) -> tuple[Image.Image, int, int]:
  """Render a page at 150 DPI, resized to the session's common page size.

  Returns (image, pre-resize width, pre-resize height). Deterministic, so the
  alignment pass and the blend pass see identical pixels.
  """
  pix = page.get_pixmap(dpi=150, alpha=False)
  # Wrap the raw RGB samples directly instead of a PNG round trip.
  img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
  del pix
  pre_resize_width, pre_resize_height = img.size
  if target_dimensions and img.size != target_dimensions:
    img = img.resize(target_dimensions, Image.Resampling.LANCZOS)
  return img, pre_resize_width, pre_resize_height


def _rotated_size(width: int, height: int, angle_deg: float) -> tuple[int, int]:
  """Size PIL's rotate(angle, expand=True) produces for a width x height image."""
  if not angle_deg:
    return width, height
  probe = Image.new("1", (width, height)).rotate(angle_deg, expand=True)
  return probe.size


def _rotate_point(x: float, y: float, width: int, height: int,
                  angle_deg: float) -> tuple[float, float]:
  """Where (x, y) lands after PIL's image.rotate(angle_deg, expand=True).

  PIL rotates counter-clockwise on screen for positive angles (y points down).
  """
  if not angle_deg:
    return x, y
  rotated_w, rotated_h = _rotated_size(width, height, angle_deg)
  theta = math.radians(angle_deg)
  dx, dy = x - width / 2.0, y - height / 2.0
  return (dx * math.cos(theta) + dy * math.sin(theta) + rotated_w / 2.0,
          -dx * math.sin(theta) + dy * math.cos(theta) + rotated_h / 2.0)


def _median(values: List[float]) -> float:
  ordered = sorted(values)
  middle = len(ordered) // 2
  if len(ordered) % 2:
    return ordered[middle]
  return (ordered[middle - 1] + ordered[middle]) / 2.0


def _plan_page_shifts(page_entries: List[Dict],
                      layout_targets: Dict[int, tuple[float, float]]
                      ) -> tuple[List[Optional[tuple[float, float]]], str]:
  """Choose each exam's (dx, dy) shift for one page.

  With layout targets, every decoded QR votes for target - observed and the
  exam takes the median vote, so one readable code is enough and a misread
  one is outvoted. Without layout, exams are registered to the median of
  their peers using the QR codes they share. Shifts more than a QR width from
  the consensus are treated as misreads and dropped (None = leave in place).
  """
  def exam_shift(entry, targets):
    votes = [(targets[number][0] - x, targets[number][1] - y)
             for number, (x, y) in entry["centers"].items() if number in targets]
    if not votes:
      return None
    return (_median([v[0] for v in votes]), _median([v[1] for v in votes]))

  if layout_targets:
    mode = "layout"
    shifts = [exam_shift(entry, layout_targets) for entry in page_entries]
  else:
    mode = "peer median"
    numbers = set()
    for entry in page_entries:
      numbers.update(entry["centers"])
    peer_targets = {}
    for number in numbers:
      points = [entry["centers"][number] for entry in page_entries
                if number in entry["centers"]]
      if len(points) >= 2:
        peer_targets[number] = (_median([p[0] for p in points]),
                                _median([p[1] for p in points]))
    shifts = [exam_shift(entry, peer_targets) for entry in page_entries]

  known = [shift for shift in shifts if shift is not None]
  sizes = [entry["qr_size"] for entry in page_entries if entry["qr_size"]]
  if known and sizes:
    cap = max(sizes)
    center = (_median([s[0] for s in known]), _median([s[1] for s in known]))
    for index, shift in enumerate(shifts):
      if shift and (abs(shift[0] - center[0]) > cap or abs(shift[1] - center[1]) > cap):
        log.info("Alignment: ignoring outlier shift %s for %s (consensus %s, cap %.1f)",
                 shift, page_entries[index]["pdf_path"].name, center, cap)
        shifts[index] = None
  if not any(shifts):
    mode = "none"
  return shifts, mode


# Printing at another paper size (Letter <-> A4 "fit to page") shrinks or grows
# the whole page uniformly by a few percent. Larger factors are misreads.
PRINT_SCALE_LIMITS = (0.85, 1.15)
# Below this the correction is under a pixel or two; skip the resample.
PRINT_SCALE_MIN_CORRECTION = 0.002
# Only QR pairs at least this far apart (fraction of page height) vote, so a
# couple of pixels of detection noise cannot fake a scale.
PRINT_SCALE_MIN_PAIR_SPAN = 0.15


def _estimate_print_scales(
    input_files: List[Path],
    target_dimensions: Optional[tuple[int, int]],
    qr_positions_by_file: Optional[Dict[Path, Dict[int, List[Dict]]]],
    qr_layout: Optional[Dict[int, List[Dict[str, float]]]]
) -> Dict[Path, float]:
  """Per-exam print scale (printed size / scanned size) from QR spacing.

  Each pair of decoded QR codes on the same page votes printed distance /
  observed distance; the exam takes the median over all its pages. Exams
  with no usable pair, or an implausible result, keep scale 1.0.
  """
  scales: Dict[Path, float] = {}
  if not (qr_layout and target_dimensions and qr_positions_by_file):
    return scales
  target_w, target_h = target_dimensions
  printed: Dict[tuple[int, int], tuple[float, float]] = {}
  for number, boxes in qr_layout.items():
    for box in boxes:
      printed[(int(box["page"]) - 1, number)] = (
        (box["left"] + box["right"]) / 2.0 * target_w,
        (box["top"] + box["bottom"]) / 2.0 * target_h)
  min_span = PRINT_SCALE_MIN_PAIR_SPAN * target_h

  for pdf_path in input_files:
    pages = qr_positions_by_file.get(pdf_path) or {}
    if not pages:
      continue
    try:
      with fitz.open(str(pdf_path)) as doc:
        page_sizes = {index: (doc[index].rect.width * 150 / 72.0,
                              doc[index].rect.height * 150 / 72.0)
                      for index in pages if 0 <= index < doc.page_count}
    except Exception as exc:
      log.warning("Print scale: could not open %s: %s", pdf_path.name, exc)
      continue
    votes = []
    for page_num, positions in pages.items():
      if page_num not in page_sizes:
        continue
      source_w, source_h = page_sizes[page_num]
      observed = {}
      for pos in positions or []:
        number = pos.get("question_number")
        if pos.get("x") is None or pos.get("y") is None or (page_num, number) not in printed:
          continue
        observed[number] = (
          (pos["x"] + (pos.get("width") or 0.0) / 2.0) * target_w / source_w,
          (pos["y"] + (pos.get("height") or 0.0) / 2.0) * target_h / source_h)
      numbers = sorted(observed)
      for i, first in enumerate(numbers):
        for second in numbers[i + 1:]:
          p1, p2 = printed[(page_num, first)], printed[(page_num, second)]
          o1, o2 = observed[first], observed[second]
          printed_span = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
          observed_span = math.hypot(o1[0] - o2[0], o1[1] - o2[1])
          if printed_span >= min_span and observed_span > 0:
            votes.append(printed_span / observed_span)
    if not votes:
      continue
    scale = _median(votes)
    low, high = PRINT_SCALE_LIMITS
    if not low <= scale <= high:
      log.info("Print scale: ignoring implausible %.3f for %s", scale, pdf_path.name)
      continue
    if abs(scale - 1.0) >= PRINT_SCALE_MIN_CORRECTION:
      log.info("Print scale: %s scanned at %.1f%% of printed size (%d QR pairs)",
               pdf_path.name, 100.0 / scale, len(votes))
      scales[pdf_path] = scale
  return scales


def _composite_workers(page_count: int) -> int:
  """Pages blended concurrently.

  Measured on 40 six-page exams: 1 worker 11.4 s / 244 MB peak, 2 workers
  7.2 s / 399 MB, 4 workers 6.8 s / 640 MB. Two gets most of the speed on a
  memory-constrained LXC. Override with ALIGNMENT_COMPOSITE_WORKERS.
  """
  try:
    configured = int(os.environ.get("ALIGNMENT_COMPOSITE_WORKERS", "0"))
  except ValueError:
    configured = 0
  workers = configured if configured > 0 else min(2, os.cpu_count() or 1)
  return max(1, min(workers, page_count))

class ManualAlignmentService:
  """Service for manual alignment of exam split points"""

  def suggest_split_points_from_composites(
      self,
      composites: Dict[int, str],
      qr_positions_by_file: Optional[Dict[Path, Dict[int, List[Dict]]]] = None,
      transforms_by_file: Optional[Dict[Path, Dict[int, Dict]]] = None
  ) -> Dict[int, List[int]]:
    """
    Suggest split points by detecting horizontal lines above QR codes.
    Returns page_number -> list of y positions (pixels).
    """
    if not composites:
      return {}

    suggested: Dict[int, List[int]] = {}
    min_qr_count = 3

    for page_num, image_base64 in composites.items():
      try:
        img_bytes = base64.b64decode(image_base64)
        img = Image.open(io.BytesIO(img_bytes))
        if img.mode != 'RGB':
          img = img.convert('RGB')
      except Exception as exc:
        log.debug("Failed to decode composite page %s: %s", page_num + 1, exc)
        continue

      qr_candidates: Dict[Optional[int], List[Tuple[float, float, float, float]]] = {}
      if qr_positions_by_file and transforms_by_file:
        for pdf_path, page_positions in qr_positions_by_file.items():
          positions = page_positions.get(page_num, [])
          if not positions:
            continue
          transform = transforms_by_file.get(pdf_path, {}).get(page_num)
          if not transform:
            continue
          for pos in positions:
            x_pos = pos.get("x")
            y_pos = pos.get("y")
            width_pos = pos.get("width")
            height_pos = pos.get("height")
            if x_pos is None or y_pos is None:
              continue
            if width_pos is None or height_pos is None:
              continue
            question_number = pos.get("question_number")
            mapped = self._map_rect_to_composite(
              x_pos,
              y_pos,
              width_pos,
              height_pos,
              transform
            )
            if mapped:
              qr_candidates.setdefault(question_number, []).append(mapped)
      else:
        try:
          from .qr_scanner import QRScanner
          qr_scanner = QRScanner()
        except Exception:
          qr_scanner = None

        if qr_scanner and qr_scanner.available:
          scan_result = qr_scanner._scan_image_step_up(img)
          if scan_result and scan_result.get("qr_codes"):
            scale = scan_result.get("scale_to_base", 1.0)
            for code in scan_result["qr_codes"]:
              rect = code["rect"]
              question_number = code.get("question_number")
              qr_candidates.setdefault(question_number, []).append(
                (
                  rect.top * scale,
                  rect.left * scale,
                  (rect.top + rect.height) * scale,
                  (rect.left + rect.width) * scale
                )
              )

      if not qr_candidates:
        continue

      gray = np.array(img.convert('L'))
      height, width = gray.shape
      max_search = int(min(height * 0.25, 300))
      min_gap = int(max(5, height * 0.005))

      for question_number, rects in qr_candidates.items():
        if len(rects) < min_qr_count:
          continue
        line_candidates: List[float] = []
        for qr_top, qr_left, qr_bottom, qr_right in rects:
          qr_height = max(1.0, qr_bottom - qr_top)
          qr_width = max(1.0, qr_right - qr_left)
          x_start = max(0, int(qr_left - (2.0 * qr_width)))
          x_end = min(width, int(qr_right + (0.2 * qr_width)))
          y_start = int(max(0, qr_top - (2.0 * qr_height)))
          y_end = int(max(0, qr_top - (0.15 * qr_height)))
          line_y = self._find_horizontal_line_above(
            gray,
            qr_top,
            max_search=max_search,
            min_gap=min_gap,
            x_start=x_start,
            x_end=x_end,
            y_start=y_start,
            y_end=y_end
          )
          if line_y is not None:
            line_candidates.append(line_y)
        if not line_candidates:
          continue
        line_y = max(line_candidates)
        if page_num != 0 and line_y < int(height * 0.08):
          split_y = 0
        else:
          split_y = int(round(line_y))
        suggested.setdefault(page_num, []).append(split_y)

      if page_num in suggested:
        cleaned = []
        for y in sorted(suggested[page_num]):
          if not cleaned or abs(y - cleaned[-1]) > 3:
            cleaned.append(y)
        suggested[page_num] = cleaned

    return suggested

  @staticmethod
  def suggest_split_points_from_layout(
      split_fractions: Dict[int, List[float]],
      dimensions: Dict[int, tuple[int, int]],
      transforms_by_file: Dict[Path, Dict[int, Dict]]
  ) -> Dict[int, List[int]]:
    """Place the printed question tops on each composite page.

    On pages aligned to the layout, every shifted exam was moved so its QR
    codes sit on their printed positions; a printed y fraction therefore maps
    to one composite row. Pages that could not use the layout fall back to
    scaling the fraction by the composite height.
    """
    suggested: Dict[int, List[int]] = {}
    for page_num, fractions in split_fractions.items():
      if page_num not in dimensions:
        continue
      transform = None
      for transforms in transforms_by_file.values():
        candidate = transforms.get(page_num)
        if candidate and candidate.get("alignment_mode") == "layout":
          transform = candidate
          break
      rows = []
      for fraction in fractions:
        if transform:
          page_height = transform.get("layout_height", transform["target_height"])
          pad_top = (transform["padded_height"] - page_height) // 2
          y = (fraction * page_height + pad_top +
               transform.get("canvas_origin_y", 0.0))
        else:
          y = fraction * dimensions[page_num][1]
        rows.append(int(round(min(max(y, 0), dimensions[page_num][1]))))
      suggested[page_num] = sorted(set(rows))
    return suggested

  @staticmethod
  def _map_point_to_composite(
      x: float,
      y: float,
      transform: Dict
  ) -> Optional[Tuple[float, float]]:
    target_width = transform.get("target_width")
    target_height = transform.get("target_height")
    source_width = transform.get("source_width")
    source_height = transform.get("source_height")
    if not target_width or not target_height:
      return None
    if source_width and source_height:
      x *= target_width / source_width
      y *= target_height / source_height

    x, y = _rotate_point(x, y, int(target_width), int(target_height),
                         transform.get("rotation_deg", 0.0) or 0.0)

    pad_left = transform.get("pad_left", 0)
    pad_top = transform.get("pad_top", 0)
    offset_x = transform.get("offset_x", 0)
    offset_y = transform.get("offset_y", 0)
    return (y + pad_top + offset_y, x + pad_left + offset_x)

  @staticmethod
  def _find_horizontal_line_above(
      gray: np.ndarray,
      qr_top: float,
      max_search: int,
      min_gap: int,
      dark_threshold: int = 80,
      ratio_threshold: float = 0.15,
      x_start: Optional[int] = None,
      x_end: Optional[int] = None,
      y_start: Optional[int] = None,
      y_end: Optional[int] = None
  ) -> Optional[float]:
    height, width = gray.shape
    search_end = int(max(0, qr_top - min_gap))
    search_start = int(max(0, qr_top - max_search))
    if y_start is not None:
      search_start = max(search_start, y_start)
    if y_end is not None:
      search_end = min(search_end, y_end)
    if search_end <= search_start:
      return None

    x0 = max(0, x_start) if x_start is not None else 0
    x1 = min(width, x_end) if x_end is not None else width
    if x1 <= x0:
      return None
    band = gray[search_start:search_end, x0:x1]
    if band.size == 0:
      return None

    row_dark_ratio = (band < dark_threshold).mean(axis=1)
    if row_dark_ratio.size == 0:
      return None
    max_ratio = float(row_dark_ratio.max())
    dynamic_threshold = max(ratio_threshold, max_ratio * 0.6)
    for idx in range(len(row_dark_ratio) - 1, -1, -1):
      if row_dark_ratio[idx] >= dynamic_threshold:
        return float(search_start + idx)

    return None

  @staticmethod
  def _map_rect_to_composite(
      x: float,
      y: float,
      width: float,
      height: float,
      transform: Dict
  ) -> Optional[Tuple[float, float, float, float]]:
    corners = [
      (x, y),
      (x + width, y),
      (x, y + height),
      (x + width, y + height)
    ]
    mapped = []
    for corner_x, corner_y in corners:
      mapped_point = ManualAlignmentService._map_point_to_composite(
        corner_x,
        corner_y,
        transform
      )
      if mapped_point:
        mapped.append(mapped_point)
    if not mapped:
      return None
    ys = [p[0] for p in mapped]
    xs = [p[1] for p in mapped]
    return min(ys), min(xs), max(ys), max(xs)

  def create_composite_images(
      self,
      input_files: List[Path],
      output_dir: Optional[Path] = None,
      alpha: float = 0.3,
      qr_positions_by_file: Optional[Dict[Path, Dict[int, List[Dict]]]] = None,
      progress_callback: Optional[callable] = None,
      qr_layout: Optional[Dict[int, List[Dict[str, float]]]] = None,
      timing_run: Optional[str] = None
  ) -> tuple[Dict[int, str], Dict[int, tuple[int, int]], Dict[Path, Dict[int, Dict]]]:
    """
        Create composite overlay images for each page number across all exams.

        Args:
            input_files: List of PDF file paths
            output_dir: Optional directory to save composite images (if None, returns base64)
            alpha: Transparency level for each page (0.3 = 30% opacity per page)

        Returns:
            Tuple of (composites, dimensions) where:
            - composites: Dict mapping page_number -> base64 image string (or file path)
            - dimensions: Dict mapping page_number -> (width, height) in pixels
        """
    if not input_files:
      return {}, {}

    log.info(f"Creating composite images from {len(input_files)} exams")

    # Determine max page count across all PDFs
    max_pages = 0
    for pdf_path in input_files:
      try:
        doc = fitz.open(str(pdf_path))
        max_pages = max(max_pages, doc.page_count)
        doc.close()
      except Exception as e:
        log.error(f"Failed to open {pdf_path.name}: {e}")
        continue

    log.info(f"Maximum pages across all exams: {max_pages}")

    # Determine target dimensions by finding the most common page size at 150 DPI
    # This ensures consistent rendering across all PDFs
    target_dimensions = self._get_target_dimensions(input_files)
    if target_dimensions:
      log.info(
        f"Target composite dimensions: {target_dimensions[0]}x{target_dimensions[1]} pixels"
      )

    # Create composite for each page number
    composites = {}
    dimensions = {}  # Track (width, height) for each composite
    transforms_by_file: Dict[Path, Dict[int, Dict]] = {}
    for pdf_path in input_files:
      transforms_by_file[pdf_path] = {}

    print_scales = _estimate_print_scales(
      input_files, target_dimensions, qr_positions_by_file, qr_layout)

    workers = _composite_workers(max_pages)
    log.info("Building %d page composites with %d worker(s)", max_pages, workers)
    completed = 0

    def build(page_num: int):
      with stage_timing.use_run(timing_run):
        with stage_timing.stage("alignment: composite page (per page)"):
          return page_num, self._build_page_composite(
            page_num, input_files, target_dimensions, qr_positions_by_file,
            alpha, output_dir, qr_layout, print_scales)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
      for page_num, result in executor.map(build, range(max_pages)):
        completed += 1
        if progress_callback:
          progress_callback(completed, max_pages,
                            f"Creating composites ({completed}/{max_pages})")
        if result is None:
          continue
        encoded, size, page_transforms = result
        composites[page_num] = encoded
        dimensions[page_num] = size
        for pdf_path, transform in page_transforms.items():
          transforms_by_file[pdf_path][page_num] = transform

    log.info(f"Created {len(composites)} composite images")
    return composites, dimensions, transforms_by_file

  def _build_page_composite(
      self,
      page_num: int,
      input_files: List[Path],
      target_dimensions: Optional[tuple[int, int]],
      qr_positions_by_file: Optional[Dict[Path, Dict[int, List[Dict]]]],
      alpha: float,
      output_dir: Optional[Path],
      qr_layout: Optional[Dict[int, List[Dict[str, float]]]] = None,
      print_scales: Optional[Dict[Path, float]] = None
  ) -> Optional[tuple[str, tuple[int, int], Dict[Path, Dict]]]:
    """Render, align and blend one page number across all exams.

    Returns (base64 PNG or saved path, (width, height), per-file transforms),
    or None when no exam has this page. Holds at most one page per exam plus
    the composite, so several pages can be built concurrently.
    """
    page_transforms: Dict[Path, Dict] = {}
    layout_targets = {}
    if qr_layout and target_dimensions:
      # Printed QR centers for this page, in the common page frame (pixels).
      for question_number, boxes in qr_layout.items():
        for box in boxes:
          if int(box["page"]) - 1 == page_num:
            layout_targets[question_number] = (
              (box["left"] + box["right"]) / 2.0 * target_dimensions[0],
              (box["top"] + box["bottom"]) / 2.0 * target_dimensions[1])

    anchors_started = time.perf_counter()
    page_entries = []
    for pdf_path in input_files:
      try:
        with fitz.open(str(pdf_path)) as doc:
          if page_num >= doc.page_count:
            continue
          rect = doc[page_num].rect
          source_width = int(round(rect.width * 150 / 72.0))
          source_height = int(round(rect.height * 150 / 72.0))
      except Exception as e:
        log.error(f"Failed to open page {page_num} from {pdf_path.name}: {e}")
        continue
      # Must match _render_page_image's pixmap size exactly.
      target_w, target_h = target_dimensions or (source_width, source_height)
      # An exam printed at another paper size gets resized back to the
      # printed scale; padding below keeps it centered on the common frame.
      print_scale = (print_scales or {}).get(pdf_path, 1.0)
      if print_scale != 1.0:
        target_w = max(1, int(round(target_w * print_scale)))
        target_h = max(1, int(round(target_h * print_scale)))

      positions = []
      if qr_positions_by_file:
        positions = qr_positions_by_file.get(pdf_path, {}).get(page_num, []) or []
      angles = sorted(pos["angle"] for pos in positions
                      if pos.get("angle") is not None)
      rotate_angle = 0.0
      if angles and abs(angles[len(angles) // 2]) >= 1.0:
        rotate_angle = angles[len(angles) // 2]
      rotated_w, rotated_h = _rotated_size(target_w, target_h, rotate_angle)

      # Decoded QR centers, mapped into this exam's resized+rotated frame.
      centers = {}
      qr_size = None
      for pos in positions:
        if pos.get("x") is None or pos.get("y") is None:
          continue
        width = pos.get("width") or 0.0
        height = pos.get("height") or 0.0
        x = (pos["x"] + width / 2.0) * target_w / source_width
        y = (pos["y"] + height / 2.0) * target_h / source_height
        centers[pos.get("question_number")] = _rotate_point(
          x, y, target_w, target_h, rotate_angle)
        size = max(width * target_w / source_width, height * target_h / source_height)
        qr_size = max(qr_size or 0.0, size)

      page_entries.append({
        "pdf_path": pdf_path,
        "size": (rotated_w, rotated_h),
        "rotation_deg": rotate_angle,
        "print_scale": print_scale,
        "centers": centers,
        "qr_size": qr_size,
        "target_width": target_w,
        "target_height": target_h,
        "source_width": source_width,
        "source_height": source_height,
        "rotated_width": rotated_w,
        "rotated_height": rotated_h,
      })

    if not page_entries:
      log.warning(f"No images found for page {page_num}")
      return None

    max_width = max(entry["size"][0] for entry in page_entries)
    max_height = max(entry["size"][1] for entry in page_entries)
    for entry in page_entries:
      entry["pad_left"] = (max_width - entry["size"][0]) // 2
      entry["pad_top"] = (max_height - entry["size"][1]) // 2
      entry["padded_width"] = max_width
      entry["padded_height"] = max_height
      entry["centers"] = {
        number: (x + entry["pad_left"], y + entry["pad_top"])
        for number, (x, y) in entry["centers"].items()
      }
    base_width, base_height = max_width, max_height
    if layout_targets:
      # Layout targets live in the unrotated common page frame; put them in
      # the padded frame of an unrotated page.
      pad_x = (max_width - (target_dimensions or (max_width, max_height))[0]) // 2
      pad_y = (max_height - (target_dimensions or (max_width, max_height))[1]) // 2
      layout_targets = {number: (x + pad_x, y + pad_y)
                        for number, (x, y) in layout_targets.items()}

    shifts, mode = _plan_page_shifts(page_entries, layout_targets)
    stage_timing.record("alignment: composite page anchors/shifts",
                        time.perf_counter() - anchors_started)
    log.info("Alignment page %s: %s; %d/%d exams shifted", page_num + 1, mode,
             sum(1 for shift in shifts if shift is not None), len(page_entries))
    shifts = [shift or (0.0, 0.0) for shift in shifts]
    min_dx = min(dx for dx, _ in shifts)
    min_dy = min(dy for _, dy in shifts)
    max_dx = max(dx for dx, _ in shifts)
    max_dy = max(dy for _, dy in shifts)
    output_size = (int(math.ceil(base_width + (max_dx - min_dx))),
                   int(math.ceil(base_height + (max_dy - min_dy))))
    offsets = [(int(math.floor(dx - min_dx)), int(math.floor(dy - min_dy)))
               for dx, dy in shifts]

    for entry, (offset_x, offset_y), shift in zip(page_entries, offsets, shifts):
      entry["offset_x"] = offset_x
      entry["offset_y"] = offset_y
      page_transforms[entry["pdf_path"]] = {
        "alignment_mode": mode,
        "rotation_deg": entry["rotation_deg"],
        "print_scale": entry["print_scale"],
        "offset_x": offset_x,
        "offset_y": offset_y,
        "pad_left": entry["pad_left"],
        "pad_top": entry["pad_top"],
        "padded_width": max_width,
        "padded_height": max_height,
        "canvas_width": output_size[0],
        "canvas_height": output_size[1],
        "target_width": entry["target_width"],
        "target_height": entry["target_height"],
        "source_width": entry["source_width"],
        "source_height": entry["source_height"],
        # Common page size the layout fractions refer to (target size is
        # this times print_scale).
        "layout_width": (target_dimensions or (entry["target_width"], entry["target_height"]))[0],
        "layout_height": (target_dimensions or (entry["target_width"], entry["target_height"]))[1],
        "rotated_width": entry["rotated_width"],
        "rotated_height": entry["rotated_height"],
        # Where an unshifted page's origin lands on the canvas; layout
        # fractions map to the composite through this.
        "canvas_origin_x": -min_dx,
        "canvas_origin_y": -min_dy,
      }

    # Create composite by averaging all images
    def aligned_images():
      for entry in page_entries:
        with fitz.open(str(entry["pdf_path"])) as doc:
          img, _, _ = _render_page_image(
            doc[page_num], (entry["target_width"], entry["target_height"]))
        if entry["rotation_deg"]:
          img = img.rotate(entry["rotation_deg"], expand=True, fillcolor='white')
        if img.size != (max_width, max_height):
          padded = Image.new('RGB', (max_width, max_height), color='white')
          padded.paste(img, (entry["pad_left"], entry["pad_top"]))
          img = padded
        yield img

    blend_started = time.perf_counter()
    composite = self._create_overlay_composite(
      aligned_images(),
      alpha,
      offsets=offsets,
      output_size=output_size,
      image_size=(max_width, max_height)
    )
    del page_entries
    stage_timing.record("alignment: composite page render+blend",
                        time.perf_counter() - blend_started)
    encode_started = time.perf_counter()

    # Convert to base64 or save to file
    if output_dir:
      output_path = output_dir / f"composite_page_{page_num + 1}.png"
      composite.save(output_path)
      log.info(f"Saved composite to {output_path}")
      encoded = str(output_path)
    else:
      buffer = io.BytesIO()
      composite.save(buffer, format='PNG')
      encoded = base64.b64encode(buffer.getvalue()).decode('utf-8')
    stage_timing.record("alignment: composite page PNG encode",
                        time.perf_counter() - encode_started)
    return encoded, composite.size, page_transforms

  def _get_target_dimensions(
      self, input_files: List[Path]) -> Optional[tuple[int, int]]:
    """
        Determine target dimensions by finding the most common page size at 150 DPI.
        This ensures all PDFs render to the same pixel dimensions regardless of source resolution.

        Args:
            input_files: List of PDF file paths

        Returns:
            Tuple of (width, height) in pixels, or None if no files
        """
    from collections import Counter

    # Collect dimensions of first page from each PDF
    dimensions_list = []
    for pdf_path in input_files:
      try:
        doc = fitz.open(str(pdf_path))
        if doc.page_count > 0:
          page = doc[0]
          pix = page.get_pixmap(dpi=150)
          dimensions_list.append((pix.width, pix.height))
        doc.close()
      except Exception as e:
        log.error(f"Failed to get dimensions from {pdf_path.name}: {e}")
        continue

    if not dimensions_list:
      return None

    # Find most common dimensions
    dimension_counts = Counter(dimensions_list)
    most_common = dimension_counts.most_common(1)[0]
    target_dims, count = most_common

    if count < len(dimensions_list):
      log.info(
        f"Found {len(dimensions_list) - count} PDFs with non-standard dimensions that will be resized"
      )

    return target_dims

  def _create_overlay_composite(self,
                                images,
                                alpha: float = 0.3,
                                offsets: Optional[List[tuple]] = None,
                                output_size: Optional[tuple] = None,
                                image_size: Optional[tuple] = None) -> Image.Image:
    """
        Create a composite image by overlaying multiple images with brightness-based transparency.

        Dark pixels (black ink) are rendered opaque, while lighter pixels are very transparent.
        This ensures that handwritten ink remains visible even when stacking many exams.

        Args:
            images: List of PIL Images to overlay
            alpha: Base transparency level (now modulated by pixel brightness)

        Returns:
            Composite PIL Image
        """
    # images may be a lazy iterator (one page in memory at a time); then the
    # caller passes image_size and offsets up front.
    if image_size is None:
      images = list(images)
      if not images:
        raise ValueError("No images provided")
      image_size = images[0].size
    width, height = image_size
    if offsets is None:
      images = list(images)
      offsets = [(0, 0) for _ in images]
    if output_size is None:
      output_size = (width, height)

    # Initialize composite with white background
    composite_array = np.full(
      (output_size[1], output_size[0], 3), 255.0, dtype=np.float32)

    # Brightness-based alpha blending. Convert one page at a time: a float32
    # copy is 4x the uint8 image, so materializing every exam's array up front
    # costs gigabytes on a full class.
    for img, offset in zip(images, offsets):
      if img.size != (width, height):
        log.warning(f"Resizing image from {img.size} to {width}x{height}")
        img = img.resize((width, height), Image.Resampling.LANCZOS)
      arr = np.asarray(img)
      offset_x, offset_y = offset
      offset_x = max(0, int(offset_x))
      offset_y = max(0, int(offset_y))
      height, width = arr.shape[:2]

      x_end = min(offset_x + width, composite_array.shape[1])
      y_end = min(offset_y + height, composite_array.shape[0])
      region_width = x_end - offset_x
      region_height = y_end - offset_y

      if region_width <= 0 or region_height <= 0:
        continue

      arr_region = arr[:region_height, :region_width]
      comp_region = composite_array[offset_y:y_end, offset_x:x_end]

      # Per-pixel alpha depends only on the RGB sum, so look it up instead of
      # recomputing the brightness ramp in float for every exam.
      # (Explicit adds: numpy's last-axis reduce over RGB is several x slower.)
      channel_sum = arr_region[..., 0].astype(np.uint16)
      channel_sum += arr_region[..., 1]
      channel_sum += arr_region[..., 2]
      pixel_alpha = _BRIGHTNESS_ALPHA[channel_sum][..., None]

      # comp += alpha * (src - comp), in place to avoid full-page temporaries.
      delta = arr_region.astype(np.float32)
      delta -= comp_region
      delta *= pixel_alpha
      comp_region += delta

    # Clip values to valid range and convert back to uint8
    composite_array = np.clip(composite_array, 0, 255).astype(np.uint8)

    # Convert back to PIL Image
    composite = Image.fromarray(composite_array, mode='RGB')

    return composite
