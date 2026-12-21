"""Composite alignment should tolerate exams with missing or bad QR anchors."""
import base64
import io

import fitz
import numpy as np
from PIL import Image

from grading_web_ui.web_api.services.manual_alignment import ManualAlignmentService

DPI_SCALE = 150 / 72.0
QR = 60  # marker size in 150-DPI pixels


def _make_exam(path, dx, dy):
  """One-page exam with a black 'QR' square at (300+dx, 200+dy) px @150dpi."""
  doc = fitz.open()
  page = doc.new_page()
  x0, y0 = (300 + dx) / DPI_SCALE, (200 + dy) / DPI_SCALE
  page.draw_rect(fitz.Rect(x0, y0, x0 + QR / DPI_SCALE, y0 + QR / DPI_SCALE),
                 color=(0, 0, 0), fill=(0, 0, 0))
  doc.save(path)
  return path


def _positions(dx, dy):
  return {0: [{"question_number": 1, "x": 300 + dx, "y": 200 + dy,
               "width": QR, "height": QR, "angle": 0.0}]}


def _marker_boxes(composite_b64, offsets_by_file, transforms):
  """Where each exam's marker landed on the composite canvas."""
  boxes = {}
  for path, (dx, dy) in offsets_by_file.items():
    t = transforms[path][0]
    boxes[path.stem] = (300 + dx + t["pad_left"] + t["offset_x"],
                        200 + dy + t["pad_top"] + t["offset_y"])
  return boxes


def test_unanchored_and_outlier_exams_stay_with_the_pack(tmp_path):
  shifts = {"a": (0, 0), "b": (6, -4), "c": (-5, 7), "d": (3, 3),
            "missing": (2, -2), "outlier": (1, 1)}
  files = {name: _make_exam(tmp_path / f"{name}.pdf", *shift)
           for name, shift in shifts.items()}
  positions = {files[name]: _positions(*shift) for name, shift in shifts.items()}
  positions[files["missing"]] = {}  # QR didn't decode on this page
  # A misread far away (e.g. another code); must not move this exam.
  positions[files["outlier"]] = _positions(400, 500)

  composites, _, transforms = ManualAlignmentService().create_composite_images(
    list(files.values()), qr_positions_by_file=positions)

  boxes = _marker_boxes(composites[0],
                        {files[n]: s for n, s in shifts.items()}, transforms)
  xs = [box[0] for box in boxes.values()]
  ys = [box[1] for box in boxes.values()]
  # Anchored exams land exactly together; the unanchored ones stay within
  # their natural scan jitter of the pack instead of a full spread away.
  anchored = {boxes[n] for n in ("a", "b", "c", "d")}
  assert len(anchored) == 1
  assert max(xs) - min(xs) <= 8 and max(ys) - min(ys) <= 8
  assert transforms[files["a"]][0]["alignment_mode"] == "peer median"

  image = Image.open(io.BytesIO(base64.b64decode(composites[0])))
  assert np.asarray(image).min() == 0  # markers actually rendered


def test_layout_mode_puts_every_readable_exam_on_the_printed_position(tmp_path):
  """With a scan layout, exams align to printed QR spots, not to each other."""
  shifts = {"a": (5, 5), "b": (9, 1), "c": (-4, 8), "missing": (3, 3)}
  files = {name: _make_exam(tmp_path / f"{name}.pdf", *shift)
           for name, shift in shifts.items()}
  positions = {files[name]: _positions(*shift) for name, shift in shifts.items()}
  positions[files["missing"]] = {}
  # Printed QR at (300, 200)-(360, 260) px of a 1240x1755 page.
  layout = {1: [{"page": 1, "left": 300 / 1240, "top": 200 / 1755,
                 "right": 360 / 1240, "bottom": 260 / 1755}]}

  service = ManualAlignmentService()
  composites, dims, transforms = service.create_composite_images(
    list(files.values()), qr_positions_by_file=positions, qr_layout=layout)

  boxes = _marker_boxes(composites[0], {files[n]: s for n, s in shifts.items()},
                        transforms)
  assert len({boxes[n] for n in ("a", "b", "c")}) == 1
  assert transforms[files["a"]][0]["alignment_mode"] == "layout"

  # The printed y of the QR top maps onto where the aligned markers sit.
  split = service.suggest_split_points_from_layout(
    {0: [200 / 1755]}, dims, transforms)
  assert split[0] == [boxes["a"][1]]


def test_rotate_point_matches_pil_rotation():
  from grading_web_ui.web_api.services.manual_alignment import _rotate_point
  image = Image.new("L", (400, 600), 255)
  image.paste(0, (298, 98, 303, 103))
  rotated = np.asarray(image.rotate(5.0, expand=True, fillcolor=255))
  ys, xs = np.where(rotated < 128)
  x, y = _rotate_point(300, 100, 400, 600, 5.0)
  assert abs(x - xs.mean()) < 1.5 and abs(y - ys.mean()) < 1.5
