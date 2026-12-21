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


def _make_scaled_exam(path, scale, markers):
  """Exam printed at `scale` about the page center (fit-to-page on other paper)."""
  doc = fitz.open()
  page = doc.new_page()
  width, height = 1240, 1755  # page px @150dpi (approximately)
  for x, y in markers:
    cx = width / 2 + (x + QR / 2 - width / 2) * scale
    cy = height / 2 + (y + QR / 2 - height / 2) * scale
    size = QR * scale
    rect = fitz.Rect((cx - size / 2) / DPI_SCALE, (cy - size / 2) / DPI_SCALE,
                     (cx + size / 2) / DPI_SCALE, (cy + size / 2) / DPI_SCALE)
    page.draw_rect(rect, color=(0, 0, 0), fill=(0, 0, 0))
  doc.save(path)
  positions = []
  for number, (x, y) in enumerate(markers, start=1):
    cx = width / 2 + (x + QR / 2 - width / 2) * scale
    cy = height / 2 + (y + QR / 2 - height / 2) * scale
    positions.append({"question_number": number, "x": cx - QR * scale / 2,
                      "y": cy - QR * scale / 2, "width": QR * scale,
                      "height": QR * scale, "angle": 0.0})
  return path, {0: positions}


def _dark_rows(composite_b64):
  gray = np.asarray(Image.open(io.BytesIO(base64.b64decode(composite_b64))).convert("L"))
  return gray


def test_layout_mode_undoes_print_scale_so_top_and_bottom_codes_line_up(tmp_path):
  """A page printed at 97% (A4 fit-to-page) must not leave top codes low and
  bottom codes high once aligned."""
  from grading_web_ui.web_api.services.manual_alignment import ManualAlignmentService as S
  markers = [(1000, 150), (1000, 800), (1000, 1500)]
  files, positions = {}, {}
  for name, scale in (("letter", 1.0), ("a4", 0.97), ("letter2", 1.0)):
    path, pos = _make_scaled_exam(tmp_path / f"{name}.pdf", scale, markers)
    files[name], positions[path] = path, pos
  layout = {number: [{"page": 1, "left": x / 1240, "top": y / 1755,
                      "right": (x + QR) / 1240, "bottom": (y + QR) / 1755}]
            for number, (x, y) in enumerate(markers, start=1)}

  composites, dims, transforms = S().create_composite_images(
    list(files.values()), qr_positions_by_file=positions, qr_layout=layout)

  assert abs(transforms[files["a4"]][0]["print_scale"] - 1 / 0.97) < 0.005
  assert transforms[files["letter"]][0]["print_scale"] == 1.0

  def landed(name, number):
    t = transforms[files[name]][0]
    point = positions[files[name]][0][number - 1]
    mapped = S._map_point_to_composite(point["x"] + point["width"] / 2,
                                       point["y"] + point["height"] / 2, t)
    return mapped  # (y, x) on the composite

  for number in (1, 2, 3):
    letter_y, letter_x = landed("letter", number)
    a4_y, a4_x = landed("a4", number)
    assert abs(a4_y - letter_y) <= 2 and abs(a4_x - letter_x) <= 2, number

  # And the pixels agree: the composite has one sharp black square per code,
  # not a smear (rows fully dark in the QR column only near printed spots).
  gray = _dark_rows(composites[0])
  t = transforms[files["letter"]][0]
  column = int(1000 + QR / 2 + t["pad_left"] + t["offset_x"])
  dark = np.where(gray[:, column] < 60)[0]
  # Each marker is ~60 px tall; three markers -> roughly 180 dark rows.
  # A 3% misalignment would add ~40 px of partial darkness at the top/bottom.
  assert 160 <= len(dark) <= 200

  # Layout QR crops (used to decode codes during splitting) stay centered on
  # the code even though the scaled exam enlarged the canvas.
  from grading_web_ui.web_api.services.problem_service import ProblemService
  for name in ("letter", "a4"):
    with fitz.open(files[name]) as doc:
      for boxes in layout.values():
        crop = ProblemService().render_page_fraction(
          doc, 0, boxes[0], page_transforms={"0": transforms[files[name]][0]},
          dpi=300, pad=0.5)
        ys, xs = np.where(np.asarray(crop.convert("L")) < 60)
        assert abs(xs.mean() - crop.size[0] / 2) <= 4
        assert abs(ys.mean() - crop.size[1] / 2) <= 4


def test_print_scale_ignores_exams_without_a_wide_pair(tmp_path):
  from grading_web_ui.web_api.services.manual_alignment import _estimate_print_scales
  path, pos = _make_scaled_exam(tmp_path / "one.pdf", 0.97, [(1000, 150)])
  layout = {1: [{"page": 1, "left": 1000 / 1240, "top": 150 / 1755,
                 "right": 1060 / 1240, "bottom": 210 / 1755}]}
  assert _estimate_print_scales([path], (1240, 1755), {path: pos}, layout) == {}
