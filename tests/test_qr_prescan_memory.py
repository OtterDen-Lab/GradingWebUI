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


def test_prescan_never_decodes_above_the_rendered_dpi(tmp_path, monkeypatch):
  """At max DPI 300, no decoded image may exceed a 300 DPI render of a region."""
  pdf_path = tmp_path / "exam.pdf"
  document = fitz.open()
  document.new_page(width=612, height=792)
  document.save(pdf_path)
  document.close()

  processor = ExamProcessor(qr_prescan_dpi_steps=[150, 300])
  processor.qr_scanner.available = True
  sizes = _record_decoded_sizes(monkeypatch, processor.qr_scanner)

  _, problems = processor.redact_and_extract_regions(
    pdf_path, split_points={0: [0.5]}, skip_first_region=False)

  assert len(problems) == 2
  max_width_at_300 = 612 * 300 // 72 + 1
  assert sizes
  assert max(width for width, _ in sizes) <= max_width_at_300
  # region_height still reflects the 150 DPI render, as before.
  assert all(p.region_coords["region_height"] in (825, 826) for p in problems)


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


def test_load_time_handwriting_requests_share_one_bifrost_slot(monkeypatch):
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

  assert module.HANDWRITING_LOAD_CONCURRENCY == 1
  assert active["peak"] == 1
