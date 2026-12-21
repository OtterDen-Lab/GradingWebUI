"""Guards for the split-phase QR pre-scan memory fixes.

These stub the zbar decoder, so they run without libzbar installed.
"""
import fitz
from PIL import Image

from grading_web_ui.web_api.services import qr_scanner as qr_module
from grading_web_ui.web_api.services.exam_processor import ExamProcessor
from grading_web_ui.web_api.services.qr_scanner import QRScanner


def _record_decoded_sizes(monkeypatch, scanner):
  sizes = []

  def fake_decode(image):
    sizes.append(image.size)
    return []

  monkeypatch.setattr(scanner, "_decode_qr_codes", fake_decode)
  return sizes


def test_scan_without_upscale_never_enlarges_the_image(monkeypatch):
  scanner = QRScanner()
  scanner.available = True
  sizes = _record_decoded_sizes(monkeypatch, scanner)

  assert scanner.scan_qr_from_pil_image(
    Image.new("RGB", (400, 300), "white"), upscale=False) is None

  assert sizes and set(sizes) == {(400, 300)}


def test_scan_with_upscale_keeps_legacy_2x_and_4x_attempts(monkeypatch):
  scanner = QRScanner()
  scanner.available = True
  sizes = _record_decoded_sizes(monkeypatch, scanner)

  scanner.scan_qr_from_pil_image(Image.new("RGB", (100, 50), "white"))

  assert {(100, 50), (200, 100), (400, 200)} <= set(sizes)


def test_variants_are_built_lazily_and_stop_after_a_hit(monkeypatch):
  scanner = QRScanner()
  scanner.available = True
  built = []
  original = scanner._preprocess_image_for_qr

  def tracking(image):
    for variant in original(image):
      built.append(variant)
      yield variant

  monkeypatch.setattr(scanner, "_preprocess_image_for_qr", tracking)
  monkeypatch.setattr(scanner, "_decode_qr_codes", lambda image: [
    {"question_number": 1, "max_points": 2.0, "encrypted_data": None}])

  result = scanner.scan_qr_from_pil_image(Image.new("RGB", (40, 40)), upscale=False)

  assert result["question_number"] == 1
  assert len(built) == 1


def test_pyzbar_decodes_are_bounded_but_not_fully_serialized():
  assert qr_module._QR_DECODE_CONCURRENCY >= 2


def _blank_exam(tmp_path):
  pdf_path = tmp_path / "exam.pdf"
  document = fitz.open()
  document.new_page(width=612, height=792)
  document.save(pdf_path)
  document.close()
  return pdf_path


def test_prescan_without_layout_upscales_only_the_150_dpi_render(
    tmp_path, monkeypatch):
  """No layout: 2x/4x of the 150 DPI region (what read real codes well), and
  higher DPI steps are decoded as rendered, never upscaled."""
  processor = ExamProcessor(qr_prescan_dpi_steps=[150, 300])
  processor.qr_scanner.available = True
  sizes = _record_decoded_sizes(monkeypatch, processor.qr_scanner)

  _, problems = processor.redact_and_extract_regions(
    _blank_exam(tmp_path), split_points={0: [0.5]}, skip_first_region=False)

  assert len(problems) == 2
  width_150, width_300 = 612 * 150 // 72, 612 * 300 // 72
  assert max(width for width, _ in sizes) <= 4 * width_150 + 1
  assert {w for w, _ in sizes} & {width_300, width_300 + 1}
  assert not [w for w, _ in sizes if width_300 + 1 < w < 2 * width_300]
  assert all(p.region_coords["region_height"] in (825, 826) for p in problems)


def test_prescan_with_layout_decodes_a_small_crop_first(tmp_path, monkeypatch):
  layout = {1: [{"page": 1, "left": 0.8, "top": 0.05, "right": 0.87, "bottom": 0.1}]}
  processor = ExamProcessor(qr_prescan_dpi_steps=[150, 300], qr_layout=layout)
  processor.qr_scanner.available = True
  sizes = []

  def fake_decode(image):
    sizes.append(image.size)
    if image.size[0] < 600:  # only the layout crop "contains" the code
      return [{"question_number": 1, "max_points": 4, "encrypted_data": "s"}]
    return []

  monkeypatch.setattr(processor.qr_scanner, "_decode_qr_codes", fake_decode)

  _, problems = processor.redact_and_extract_regions(
    _blank_exam(tmp_path), split_points={0: [0.5]}, skip_first_region=False)

  assert problems[0].max_points == 4.0
  # Problem 2 has no layout entry, so it never hits the crop path.
  assert problems[1].max_points is None
  # 0.07 x 0.05 of a 300 DPI page plus 0.5 padding each side: ~2x the box.
  assert any(350 <= w <= 365 and 338 <= h <= 352 for w, h in sizes)


def test_qr_layout_parsing_reads_scan_layout_from_yaml():
  from grading_web_ui.web_api.services.scan_layout import qr_regions_by_question

  yaml_text = """
name: Midterm
questions:
  5:
    Dot product:
      class: VectorDot
      scan_layout:
        version: 1
        coordinates: page_fraction_top_left
        placements:
          - number: 2
            boundary_status: allocated
            regions: []
            qr_regions:
              - {page: 1, left: 0.8, top: 0.1, right: 0.88, bottom: 0.16}
          - number: 7
            qr_regions:
              - {page: 3, left: 0.8, top: 0.5, right: 0.88, bottom: 0.56}
              - {page: 3, left: 2.0, top: 0.5, right: 0.88, bottom: 0.56}
"""
  layout = qr_regions_by_question(yaml_text)
  assert layout == {
    2: [{"page": 1, "left": 0.8, "top": 0.1, "right": 0.88, "bottom": 0.16}],
    7: [{"page": 3, "left": 0.8, "top": 0.5, "right": 0.88, "bottom": 0.56}],
  }
  assert qr_regions_by_question(None) == {}
  assert qr_regions_by_question("not: [valid") == {}


def test_prescan_sends_handwriting_the_150_dpi_crop(tmp_path, monkeypatch):
  import base64
  import io

  pdf_path = tmp_path / "exam.pdf"
  document = fitz.open()
  document.new_page(width=612, height=792)
  document.save(pdf_path)
  document.close()

  processor = ExamProcessor(qr_prescan_dpi_steps=[150, 300],
                            handwriting_analysis_enabled=True,
                            handwriting_user_id=1)
  processor.qr_scanner.available = True
  monkeypatch.setattr(processor.qr_scanner, "_decode_qr_codes", lambda image: [])
  crops = []

  def fake_analyze(image_base64):
    crops.append(Image.open(io.BytesIO(base64.b64decode(image_base64))).size)
    return {"transcription": "x", "model": "m", "is_blank": False,
            "is_relevant": True}

  monkeypatch.setattr(processor, "_analyze_handwriting_crop", fake_analyze)

  _, problems = processor.redact_and_extract_regions(
    pdf_path, split_points={0: [0.5]}, skip_first_region=False)

  assert sorted(crops) == [(1275, 825), (1275, 825)]
  assert [p.transcription for p in problems] == ["x", "x"]


def test_aligned_renders_keep_their_requested_dpi():
  """Alignment transforms are in 150 DPI pixels; scale them, don't downsample."""
  from grading_web_ui.web_api.services.problem_service import ProblemService

  document = fitz.open()
  document.new_page(width=612, height=792)
  transforms = {"0": {"target_width": 1275, "target_height": 1650,
                      "rotation_deg": 0.3, "padded_width": 1285,
                      "padded_height": 1660, "offset_x": 2, "offset_y": -3,
                      "canvas_width": 1290, "canvas_height": 1665}}
  service = ProblemService()

  at_150 = service.render_region_image(
    document, 0, 0, 0, 396, 0.0, 0.5, page_transforms=transforms, dpi=150)
  at_300 = service.render_region_image(
    document, 0, 0, 0, 396, 0.0, 0.5, page_transforms=transforms, dpi=300)

  assert at_150.size == (1290, 832)
  assert at_300.size == (2580, 1665)


def test_load_time_handwriting_requests_share_a_process_wide_cap(monkeypatch):
  import threading
  import time

  from grading_web_ui.web_api.services import exam_processor as module

  active = {"now": 0, "peak": 0}
  lock = threading.Lock()

  class FakeBifrost:
    def query_ai(self, *args, **kwargs):
      with lock:
        active["now"] += 1
        active["peak"] = max(active["peak"], active["now"])
      time.sleep(0.05)
      with lock:
        active["now"] -= 1
      return ('{"is_blank": true, "is_relevant": true, "text": "[blank]"}',
              {"model": "m"})

  monkeypatch.setattr(module.ai_helper, "AI_Helper__Bifrost", FakeBifrost)
  monkeypatch.setattr(module, "get_default_model", lambda user_id: {"model_id": "m"})
  monkeypatch.setattr(module, "get_transcription_additional_instructions",
                      lambda user_id: {"text": ""})
  processors = [ExamProcessor(handwriting_analysis_enabled=True,
                              handwriting_user_id=1) for _ in range(3)]

  threads = [threading.Thread(target=p._analyze_handwriting_crop, args=("x",))
             for p in processors for _ in range(3)]
  for thread in threads:
    thread.start()
  for thread in threads:
    thread.join()

  # Many processors and threads, but never more than the shared cap at once.
  assert 1 <= active["peak"] <= module.HANDWRITING_LOAD_CONCURRENCY


def test_page_fraction_clip_matches_aligned_full_page_crop():
  """The clip-only render must land on the same content as cropping the full
  aligned page (rotation + padding + offset from alignment)."""
  import numpy as np

  from grading_web_ui.web_api.services.problem_service import ProblemService

  document = fitz.open()
  page = document.new_page(width=612, height=792)
  page.draw_rect(fitz.Rect(500, 60, 560, 120), color=(0, 0, 0), fill=(0, 0, 0))
  transforms = {"0": {"target_width": 1275, "target_height": 1650,
                      "rotation_deg": 0.8, "padded_width": 1300,
                      "padded_height": 1670, "pad_left": 6, "pad_top": 4,
                      "offset_x": 9, "offset_y": -7, "canvas_width": 1310,
                      "canvas_height": 1680}}
  service = ProblemService()
  full = service._render_transformed_region(
    document, 0, 0, 792, 0.0, 1.0, transforms, 300)
  dark = np.argwhere(np.asarray(full.convert("L")) < 128)
  (top, left), (bottom, right) = dark.min(axis=0), dark.max(axis=0)
  box = {"left": left / full.width, "top": top / full.height,
         "right": right / full.width, "bottom": bottom / full.height}

  crop = service.render_page_fraction(
    document, 0, box, page_transforms=transforms, dpi=300, pad=0.25)

  dark_crop = np.argwhere(np.asarray(crop.convert("L")) < 128)
  assert len(dark_crop) > 0.9 * len(dark)
  # Square of black is centered in the padded crop (within a few pixels).
  center = dark_crop.mean(axis=0)
  assert abs(center[0] - crop.height / 2) < 8
  assert abs(center[1] - crop.width / 2) < 8


def test_layout_split_fractions_use_question_tops():
  from grading_web_ui.web_api.services.scan_layout import (
    layout_split_fractions, question_layouts)
  yaml_text = """
questions:
  - name: A
    scan_layout:
      version: 1
      coordinates: page_fraction_top_left
      placements:
        - number: 1
          regions: [{page: 1, left: 0.07, top: 0.09, right: 0.93, bottom: 0.37}]
          qr_regions: [{page: 1, left: 0.8, top: 0.12, right: 0.9, bottom: 0.19}]
        - number: 2
          regions:
            - {page: 2, left: 0.07, top: 0.05, right: 0.93, bottom: 0.9}
            - {page: 3, left: 0.07, top: 0.05, right: 0.93, bottom: 0.95}
          qr_regions: []
"""
  assert layout_split_fractions(question_layouts(yaml_text)) == {0: [0.09], 1: [0.05]}

  legacy = yaml_text.replace(
    "regions: [{page: 1, left: 0.07, top: 0.09, right: 0.93, bottom: 0.37}]",
    "regions: []")
  # A question without allocated bounds makes the plan unusable.
  assert layout_split_fractions(question_layouts(legacy)) == {}


def test_regenerate_scan_layout_fails_soft_without_typst(monkeypatch):
  from grading_web_ui.web_api.services import scan_layout
  monkeypatch.setattr(scan_layout.shutil, "which", lambda name: None)
  assert scan_layout.regenerate_scan_layout("name: Quiz\nquestions: []\n") is None


def test_session_layout_yaml_regenerates_once_and_caches(monkeypatch):
  from grading_web_ui.web_api.routes import uploads

  calls = []

  def fake_regenerate(text):
    calls.append(text)
    return None

  monkeypatch.setattr(uploads, "regenerate_scan_layout", fake_regenerate)
  session_data = {uploads.QUIZ_YAML_TEXT_KEY: "name: Quiz\nquestions: []\n"}
  assert uploads._session_layout_yaml(session_data) is None
  assert uploads._session_layout_yaml(session_data) is None
  assert len(calls) == 1  # a failed or missing Typst is not retried every time

  with_layout = """
questions:
  - scan_layout:
      placements:
        - number: 1
          qr_regions: [{page: 1, left: 0.8, top: 0.1, right: 0.9, bottom: 0.2}]
"""
  assert uploads._session_layout_yaml(
    {uploads.QUIZ_YAML_TEXT_KEY: with_layout}) == with_layout
  assert len(calls) == 1


def test_layout_split_plan_breaks_only_where_a_question_starts_a_page():
  from grading_web_ui.web_api.services.scan_layout import layout_split_plan

  def region(page, top, bottom):
    return {"page": page, "left": 0.07, "top": top, "right": 0.93, "bottom": bottom}

  layouts = {
    1: {"regions": [region(1, 0.09, 0.40)], "qr_regions": []},
    # Starts mid-page 1 and continues onto page 2: no break between 1 and 2.
    2: {"regions": [region(1, 0.40, 0.95), region(2, 0.05, 0.95)], "qr_regions": []},
    # First thing on page 3: break between 2 and 3, split at the boundary.
    3: {"regions": [region(3, 0.054, 0.5)], "qr_regions": []},
    4: {"regions": [region(3, 0.5, 0.95)], "qr_regions": []},
  }
  plan = layout_split_plan(layouts)
  assert plan["page_breaks"] == {0: False, 1: True}
  assert plan["splits"] == {0: [0.09, 0.4], 2: [0.5]}
  assert plan["known_pages"] == [0, 1, 2]


def test_layout_split_plan_keeps_extra_pages_open_with_a_legacy_question():
  """One legacy-spaced question must not throw away the rest of the layout."""
  from grading_web_ui.web_api.services.scan_layout import layout_split_plan

  def region(page, top, bottom):
    return {"page": page, "left": 0.07, "top": top, "right": 0.93, "bottom": bottom}

  layouts = {
    1: {"regions": [region(1, 0.09, 0.95)], "qr_regions": []},
    # Two-page question (extra_pages: 1) starting at the top of page 2.
    2: {"regions": [region(2, 0.054, 0.95), region(3, 0.054, 0.95)], "qr_regions": []},
    # Legacy spacing: no bounds, somewhere after page 3.
    3: {"regions": [], "qr_regions": [{"page": 4, "left": 0.8, "top": 0.1,
                                        "right": 0.9, "bottom": 0.2}]},
  }
  plan = layout_split_plan(layouts)
  assert plan["known_pages"] == [0, 1, 2]
  # Break before Q2 (first on page 2), never inside it (page 2 -> 3).
  assert plan["page_breaks"] == {0: True, 1: False}
  assert plan["splits"] == {0: [0.09]}
  # The 3 -> 4 boundary is not decided, so the UI falls back to breaking.
  assert 2 not in plan["page_breaks"]

  assert layout_split_plan({1: {"regions": [], "qr_regions": []}}) is None


def test_legacy_question_extra_pages_do_not_count_as_question_starts():
  """QuizGenerator records regions for the extra answer pages of a
  legacy-spaced question. Those pages continue the question; reading them as
  allocated starts put a break before every extra page."""
  from grading_web_ui.web_api.services.scan_layout import (
    layout_split_fractions, layout_split_plan, question_layouts)

  yaml_text = """
questions:
  - scan_layout:
      placements:
        - number: 1
          boundary_status: allocated
          regions: [{page: 1, left: 0.07, top: 0.3, right: 0.93, bottom: 0.95}]
          qr_regions: []
  - scan_layout:
      placements:
        - number: 2
          boundary_status: unsupported_legacy_spacing
          regions: [{page: 3, left: 0.07, top: 0.07, right: 0.93, bottom: 0.95}]
          qr_regions: [{page: 2, left: 0.8, top: 0.1, right: 0.9, bottom: 0.15}]
  - scan_layout:
      placements:
        - number: 3
          boundary_status: unsupported_legacy_spacing
          regions: [{page: 5, left: 0.07, top: 0.07, right: 0.93, bottom: 0.95}]
          qr_regions: [{page: 4, left: 0.8, top: 0.1, right: 0.9, bottom: 0.15}]
"""
  layouts = question_layouts(yaml_text)
  plan = layout_split_plan(layouts)
  # Q2 continues onto page 3 and Q3 onto page 5: no break before either.
  assert plan["page_breaks"] == {1: False, 3: False}
  assert plan["splits"] == {0: [0.3]}
  # Pages where Q2/Q3 start are left to line detection / the default break.
  assert plan["known_pages"] == [0, 2, 4]
  assert layout_split_fractions(layouts) == {}

  # Even with no allocated question at all, extra pages stay unbroken.
  only_legacy = layouts.copy()
  del only_legacy[1]
  assert layout_split_plan(only_legacy)["page_breaks"] == {1: False, 3: False}


def test_handwriting_requests_overlap_across_exams(tmp_path, monkeypatch):
  """One slow handwriting call must not hold up splitting the next exam, and
  every result still lands on its own problem."""
  import threading
  import time

  from grading_web_ui.web_api.services import exam_processor as module

  active = {"now": 0, "peak": 0}
  lock = threading.Lock()
  release_slow = threading.Event()

  def fake_analyze(self, image_base64):
    with lock:
      active["now"] += 1
      active["peak"] = max(active["peak"], active["now"])
      active["calls"] = active.get("calls", 0) + 1
      first = active["calls"] == 1
    if first:
      release_slow.wait(20)  # the "43 second" straggler
    else:
      time.sleep(0.02)
    with lock:
      active["now"] -= 1
    return {"transcription": f"t-{len(image_base64)}", "model": "m",
            "is_blank": False, "is_relevant": True}

  monkeypatch.setattr(ExamProcessor, "_analyze_handwriting_crop", fake_analyze)
  processor = ExamProcessor(qr_prescan_dpi_steps=[150],
                            handwriting_analysis_enabled=True,
                            handwriting_user_id=1)
  processor.qr_scanner.available = True
  monkeypatch.setattr(processor.qr_scanner, "scan_qr_from_pil_image",
                      lambda image, upscale=True: None)
  exams = []
  for index in range(3):
    path = tmp_path / f"exam{index}.pdf"
    document = fitz.open()
    document.new_page(width=612, height=792)
    document.save(path)
    document.close()
    exams.append(path)

  split_done = threading.Event()
  original = processor.redact_and_extract_regions
  calls = []

  def tracking(*args, **kwargs):
    result = original(*args, **kwargs)
    calls.append(args[0])
    if len(calls) == len(exams):
      split_done.set()
    return result

  monkeypatch.setattr(processor, "redact_and_extract_regions", tracking)
  outcome = {}
  worker = threading.Thread(target=lambda: outcome.setdefault(
    "result", processor.process_exams(
      exams, [], manual_split_points={0: [400]}, skip_first_region=False,
      skip_name_extraction=True)))
  worker.start()
  # All three exams finish splitting while the first request is still stuck.
  assert split_done.wait(15)
  assert worker.is_alive()
  release_slow.set()
  worker.join(15)

  matched, unmatched = outcome["result"]
  problems = [p for sub in matched + unmatched for p in sub.problems]
  assert len(problems) == 6
  assert all(p.transcription and p.transcription.startswith("t-") for p in problems)
  assert active["peak"] >= 2
