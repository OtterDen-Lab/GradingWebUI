"""
Service for problem-specific business logic.
Handles operations on individual problems like image extraction.
"""
import base64
import io
import logging
import math
from typing import Tuple, Optional, Dict
import fitz  # PyMuPDF
from PIL import Image

from ..repositories import ProblemRepository, SubmissionRepository

log = logging.getLogger(__name__)

# Alignment composites (manual_alignment.py) are rendered at this DPI, so the
# pixel values in stored page_transforms are in this resolution.
ALIGNMENT_BASE_DPI = 150
_TRANSFORM_PIXEL_KEYS = (
  "target_width", "target_height", "pad_left", "pad_top", "padded_width",
  "padded_height", "offset_x", "offset_y", "canvas_width", "canvas_height",
  "layout_width", "layout_height", "canvas_origin_x", "canvas_origin_y",
)


def _scale_transform(transform: Dict, scale: float) -> Dict:
  """Return a copy of a page transform with pixel fields scaled."""
  scaled = dict(transform)
  for key in _TRANSFORM_PIXEL_KEYS:
    value = scaled.get(key)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
      scaled[key] = int(round(value * scale))
  return scaled


class ProblemService:
  """Business logic for problem operations"""

  def __init__(self):
    self.problem_repo = ProblemRepository()
    self.submission_repo = SubmissionRepository()

  def extract_image_from_pdf_data(
      self,
      pdf_base64: str,
      page_number: int,
      region_y_start: float,
      region_y_end: float,
      end_page_number: Optional[int] = None,
      end_region_y: Optional[float] = None,
      region_y_start_pct: Optional[float] = None,
      region_y_end_pct: Optional[float] = None,
      end_region_y_pct: Optional[float] = None,
      page_transforms: Optional[Dict] = None,
      dpi: int = 150) -> str:
    """
    Extract a region from PDF data as an image.
    Supports both single-page and cross-page regions.

    Args:
        pdf_base64: Base64 encoded PDF data
        page_number: Starting page number (0-indexed)
        region_y_start: Y coordinate of region start
        region_y_end: Y coordinate of region end (on start page if single-page)
        end_page_number: Optional end page number for cross-page regions
        end_region_y: Optional end Y coordinate for cross-page regions
        dpi: Resolution for image extraction (default 150)

    Returns:
        Base64 encoded PNG image
    """
    # Decode PDF from base64
    pdf_bytes = base64.b64decode(pdf_base64)
    pdf_document = fitz.open("pdf", pdf_bytes)

    try:
      # Determine actual end page and Y
      actual_end_page = end_page_number if end_page_number is not None else page_number
      actual_end_y = end_region_y if end_region_y is not None else region_y_end

      # Extract using the opened document
      image_base64, _ = self.extract_image_from_document(
        pdf_document=pdf_document,
        start_page=page_number,
        start_y=region_y_start,
        end_page=actual_end_page,
        end_y=actual_end_y,
        start_y_pct=region_y_start_pct,
        end_y_pct=region_y_end_pct,
        end_page_y_pct=end_region_y_pct,
        page_transforms=page_transforms,
        dpi=dpi)

      return image_base64
    finally:
      pdf_document.close()

  def extract_image_from_document(
      self,
      pdf_document: fitz.Document,
      start_page: int,
      start_y: float,
      end_page: int,
      end_y: float,
      start_y_pct: Optional[float] = None,
      end_y_pct: Optional[float] = None,
      end_page_y_pct: Optional[float] = None,
      page_transforms: Optional[Dict] = None,
      dpi: int = 150) -> Tuple[str, int]:
    """
    Extract a region from an already-opened PDF document.
    Supports both single-page and cross-page regions.

    This is the canonical implementation of image extraction.

    Args:
        pdf_document: Opened PyMuPDF document
        start_page: Starting page number (0-indexed)
        start_y: Starting Y coordinate
        end_page: Ending page number (0-indexed)
        end_y: Ending Y coordinate
        dpi: Resolution for image extraction (default 150)

    Returns:
        Tuple of (base64_image, total_height_pixels)
    """
    image = self.render_region_image(
      pdf_document, start_page, start_y, end_page, end_y,
      start_y_pct=start_y_pct, end_y_pct=end_y_pct,
      end_page_y_pct=end_page_y_pct, page_transforms=page_transforms, dpi=dpi)
    return self.image_to_base64_png(image), image.height

  @staticmethod
  def image_to_base64_png(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

  def render_region_image(
      self,
      pdf_document: fitz.Document,
      start_page: int,
      start_y: float,
      end_page: int,
      end_y: float,
      start_y_pct: Optional[float] = None,
      end_y_pct: Optional[float] = None,
      end_page_y_pct: Optional[float] = None,
      page_transforms: Optional[Dict] = None,
      dpi: int = 150) -> Image.Image:
    """Render a single- or cross-page region to a PIL image (no PNG encode)."""
    if start_page == end_page:
      return self._render_transformed_region(
        pdf_document,
        page_number=start_page,
        region_start=start_y,
        region_end=end_y,
        region_start_pct=start_y_pct,
        region_end_pct=end_y_pct,
        page_transforms=page_transforms,
        dpi=dpi
      )
    return self._render_cross_page_region(pdf_document, start_page, start_y,
                                          end_page, end_y,
                                          start_y_pct, end_page_y_pct,
                                          page_transforms, dpi)

  def render_page_fraction(self, pdf_document: fitz.Document, page_number: int,
                           box: Dict[str, float], page_transforms: Optional[Dict] = None,
                           dpi: int = 150, pad: float = 0.0) -> Image.Image:
    """Render only a page-fraction box (left/top/right/bottom) of the aligned page.

    Box coordinates are fractions of the aligned page canvas (the same canvas
    split regions are cut from), so quiz-template layout lines up with them.
    The box is mapped back through the alignment transform to a clip on the
    scanned page and only that clip is rasterized. ``pad`` grows the box on
    every side by a multiple of its larger dimension.
    """
    page = pdf_document[page_number]
    transform = (page_transforms or {}).get(str(page_number))
    if transform and dpi != ALIGNMENT_BASE_DPI:
      transform = _scale_transform(transform, dpi / ALIGNMENT_BASE_DPI)
    page_px_w = page.rect.width * dpi / 72.0
    page_px_h = page.rect.height * dpi / 72.0
    canvas_w = (transform or {}).get("canvas_width") or (transform or {}).get("target_width") or page_px_w
    canvas_h = (transform or {}).get("canvas_height") or (transform or {}).get("target_height") or page_px_h

    # Layout-aligned pages put the printed page frame at a known spot on the
    # canvas (which can be larger than the page, e.g. after print-scale
    # correction); otherwise treat the canvas itself as the page.
    frame_w, frame_h, frame_x, frame_y = canvas_w, canvas_h, 0.0, 0.0
    if transform and transform.get("alignment_mode") == "layout" and transform.get("layout_width"):
      frame_w = transform["layout_width"]
      frame_h = transform["layout_height"]
      frame_x = ((transform["padded_width"] - frame_w) // 2 +
                 transform.get("canvas_origin_x", 0.0))
      frame_y = ((transform["padded_height"] - frame_h) // 2 +
                 transform.get("canvas_origin_y", 0.0))
    margin = max((box["right"] - box["left"]) * frame_w,
                 (box["bottom"] - box["top"]) * frame_h) * pad
    x0 = frame_x + box["left"] * frame_w - margin
    y0 = frame_y + box["top"] * frame_h - margin
    x1 = frame_x + box["right"] * frame_w + margin
    y1 = frame_y + box["bottom"] * frame_h + margin

    rotation_deg = 0.0
    if transform:
      target_w = transform.get("target_width") or page_px_w
      target_h = transform.get("target_height") or page_px_h
      rotation_deg = float(transform.get("rotation_deg", 0.0) or 0.0)
      # Rotation with expand=True grows the image; recover its size exactly.
      theta = math.radians(rotation_deg)
      rotated_w = abs(target_w * math.cos(theta)) + abs(target_h * math.sin(theta))
      rotated_h = abs(target_w * math.sin(theta)) + abs(target_h * math.cos(theta))
      shift_x = transform.get("pad_left", 0) + transform.get("offset_x", 0)
      shift_y = transform.get("pad_top", 0) + transform.get("offset_y", 0)

      def to_source(x: float, y: float) -> Tuple[float, float]:
        x -= shift_x
        y -= shift_y
        x -= rotated_w / 2.0
        y -= rotated_h / 2.0
        # PIL rotates counter-clockwise for positive angles in screen coords;
        # undo that rotation.
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        sx = x * cos_t - y * sin_t
        sy = x * sin_t + y * cos_t
        sx += target_w / 2.0
        sy += target_h / 2.0
        return sx * page_px_w / target_w, sy * page_px_h / target_h

      corners = [to_source(x, y) for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
      xs = [c[0] for c in corners]
      ys = [c[1] for c in corners]
      sx0, sy0, sx1, sy1 = min(xs), min(ys), max(xs), max(ys)
    else:
      sx0, sy0, sx1, sy1 = x0, y0, x1, y1

    to_pt = 72.0 / dpi
    clip = fitz.Rect(sx0 * to_pt, sy0 * to_pt, sx1 * to_pt, sy1 * to_pt) & page.rect
    if clip.is_empty:
      return Image.new('RGB', (1, 1), color='white')
    pix = page.get_pixmap(dpi=dpi, clip=clip)
    image = Image.frombytes("RGB" if pix.n < 4 else "RGBA", (pix.width, pix.height), pix.samples)
    if image.mode != 'RGB':
      image = image.convert('RGB')
    if rotation_deg:
      image = image.rotate(rotation_deg, expand=True, fillcolor='white')
    return image

  def _render_cross_page_region(self, pdf_document: fitz.Document,
                                start_page: int, start_y: float,
                                end_page: int, end_y: float,
                                start_y_pct: Optional[float],
                                end_page_y_pct: Optional[float],
                                page_transforms: Optional[Dict],
                                dpi: int) -> Image.Image:
    """Render a region that spans multiple pages and merge vertically"""
    log.info(
      f"Extracting cross-page region from page {start_page} (y={start_y}) to page {end_page} (y={end_y})"
    )

    page_images = []
    total_height = 0

    use_pct = start_y_pct is not None or end_page_y_pct is not None

    # Extract first page (from start_y to bottom)
    first_page = pdf_document[start_page]
    if start_y < first_page.rect.height:
      img = self._render_transformed_region(
        pdf_document,
        page_number=start_page,
        region_start=start_y,
        region_end=first_page.rect.height,
        region_start_pct=start_y_pct if use_pct else None,
        region_end_pct=1.0 if use_pct else None,
        page_transforms=page_transforms,
        dpi=dpi
      )
      page_images.append(img)
      total_height += img.height

    # Extract middle pages (full pages)
    for page_num in range(start_page + 1, end_page):
      middle_page = pdf_document[page_num]
      img = self._render_transformed_region(
        pdf_document,
        page_number=page_num,
        region_start=0,
        region_end=middle_page.rect.height,
        region_start_pct=0.0 if use_pct else None,
        region_end_pct=1.0 if use_pct else None,
        page_transforms=page_transforms,
        dpi=dpi
      )
      page_images.append(img)
      total_height += img.height

    # Extract last page (from top to end_y)
    if end_y > 0:
      img = self._render_transformed_region(
        pdf_document,
        page_number=end_page,
        region_start=0,
        region_end=end_y,
        region_start_pct=0.0 if use_pct else None,
        region_end_pct=end_page_y_pct if use_pct else None,
        page_transforms=page_transforms,
        dpi=dpi
      )
      page_images.append(img)
      total_height += img.height

    if not page_images:
      # No valid regions found - create minimal image
      return Image.new('RGB', (int(first_page.rect.width), 1), color='white')

    # Get width from first image (all should be same width)
    merged_width = page_images[0].width
    merged_image = Image.new('RGB', (merged_width, total_height))
    current_y = 0
    for img in page_images:
      merged_image.paste(img, (0, current_y))
      current_y += img.height
    return merged_image

  def _render_transformed_region(
      self,
      pdf_document: fitz.Document,
      page_number: int,
      region_start: float,
      region_end: float,
      region_start_pct: Optional[float],
      region_end_pct: Optional[float],
      page_transforms: Optional[Dict],
      dpi: int) -> Image.Image:
    page = pdf_document[page_number]
    pix = page.get_pixmap(dpi=dpi)
    image = Image.open(io.BytesIO(pix.tobytes("png")))
    if image.mode != 'RGB':
      image = image.convert('RGB')

    transform = None
    if page_transforms:
      transform = page_transforms.get(str(page_number))
    if transform and dpi != ALIGNMENT_BASE_DPI:
      # Alignment transforms are measured in 150 DPI pixels. Scale them to
      # this render, otherwise the target_width resize below shrinks every
      # higher-DPI render back to 150 DPI and the extra resolution is lost.
      transform = _scale_transform(transform, dpi / ALIGNMENT_BASE_DPI)

    target_width = transform.get("target_width") if transform else None
    target_height = transform.get("target_height") if transform else None
    if target_width and target_height and image.size != (target_width, target_height):
      image = image.resize((target_width, target_height), Image.Resampling.LANCZOS)

    base_width, base_height = image.size
    rotation_deg = transform.get("rotation_deg", 0.0) if transform else 0.0
    if rotation_deg:
      image = image.rotate(rotation_deg, expand=True, fillcolor='white')

    rotated_width, rotated_height = image.size
    pad_left = transform.get("pad_left", 0) if transform else 0
    pad_top = transform.get("pad_top", 0) if transform else 0
    padded_width = transform.get("padded_width", rotated_width) if transform else rotated_width
    padded_height = transform.get("padded_height", rotated_height) if transform else rotated_height

    if padded_width != rotated_width or padded_height != rotated_height:
      padded = Image.new('RGB', (padded_width, padded_height), color='white')
      padded.paste(image, (pad_left, pad_top))
      image = padded

    offset_x = transform.get("offset_x", 0) if transform else 0
    offset_y = transform.get("offset_y", 0) if transform else 0
    canvas_width = transform.get("canvas_width", image.size[0]) if transform else image.size[0]
    canvas_height = transform.get("canvas_height", image.size[1]) if transform else image.size[1]

    if canvas_width != image.size[0] or canvas_height != image.size[1] or offset_x or offset_y:
      canvas = Image.new('RGB', (canvas_width, canvas_height), color='white')
      canvas.paste(image, (offset_x, offset_y))
      image = canvas

    use_pct = region_start_pct is not None and region_end_pct is not None

    def transform_point(x: float, y: float) -> Tuple[float, float]:
      if rotation_deg:
        # Same direction as image.rotate(rotation_deg, expand=True) above.
        theta = math.radians(rotation_deg)
        dx = x - base_width / 2.0
        dy = y - base_height / 2.0
        x = dx * math.cos(theta) + dy * math.sin(theta) + rotated_width / 2.0
        y = -dx * math.sin(theta) + dy * math.cos(theta) + rotated_height / 2.0

      x += pad_left + offset_x
      y += pad_top + offset_y
      return x, y

    if use_pct:
      canvas_height = image.size[1]
      top = max(0, int(round(region_start_pct * canvas_height)))
      bottom = min(image.size[1], int(round(region_end_pct * canvas_height)))
      left = 0
      right = image.size[0]
    else:
      y_start_px = (region_start / page.rect.height) * base_height
      y_end_px = (region_end / page.rect.height) * base_height
      points = [
        transform_point(0, y_start_px),
        transform_point(base_width, y_start_px),
        transform_point(0, y_end_px),
        transform_point(base_width, y_end_px)
      ]
      xs = [p[0] for p in points]
      ys = [p[1] for p in points]

      left = max(0, int(min(xs)))
      right = min(image.size[0], int(max(xs)))
      top = max(0, int(min(ys)))
      bottom = min(image.size[1], int(max(ys)))

    anchor_aligned_y = None
    anchor_aligned_x = None
    ref_anchor_y = None
    ref_anchor_x = None
    if transform:
      anchor_aligned_y = transform.get("anchor_aligned_y")
      anchor_aligned_x = transform.get("anchor_aligned_x")
      ref_anchor_y = transform.get("ref_anchor_y")
      ref_anchor_x = transform.get("ref_anchor_x")

    log.debug(
      "Render page %s: rotate=%.2f pad=(%s,%s) offset=(%s,%s) canvas=%sx%s target=%sx%s crop=(%s,%s,%s,%s) pct=%s pct_range=(%s,%s) anchor_aligned=(%s,%s) ref_anchor=(%s,%s)",
      page_number + 1,
      rotation_deg,
      pad_left,
      pad_top,
      offset_x,
      offset_y,
      canvas_width,
      canvas_height,
      target_width or base_width,
      target_height or base_height,
      left,
      top,
      right,
      bottom,
      use_pct,
      region_start_pct,
      region_end_pct,
      anchor_aligned_y,
      anchor_aligned_x,
      ref_anchor_y,
      ref_anchor_x
    )

    if right <= left or bottom <= top:
      return Image.new('RGB', (1, 1), color='white')

    return image.crop((left, top, right, bottom))
