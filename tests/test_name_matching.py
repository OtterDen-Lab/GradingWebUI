"""Global name assignment and the narrowed second round."""
import threading

from grading_web_ui.web_api.services import name_matching
from grading_web_ui.web_api.services.name_matching import (
  assign_globally, name_score, suggest_matches)

ROSTER = [
  {"user_id": 1, "name": "Ada Lovelace"},
  {"user_id": 2, "name": "Alan Turing"},
  {"user_id": 3, "name": "Grace Hopper"},
  {"user_id": 4, "name": "Edsger Dijkstra"},
]


def test_name_score_tolerates_order_and_case():
  assert name_score("lovelace, ada", "Ada Lovelace") >= 90
  assert name_score("", "Ada Lovelace") == 0


def test_assignment_is_global_not_upload_order():
  # Exam 0 is a weaker reading of Grace; exam 1 is an exact one. In upload
  # order exam 0 would claim Grace first; globally exam 1 should get her.
  reads = {0: "Grace Hoper", 1: "Grace Hopper"}
  assigned = assign_globally(reads, ROSTER, threshold=80)
  assert assigned[1][0]["user_id"] == 3
  assert 0 not in assigned


def test_ambiguous_reading_is_left_for_the_second_round():
  roster = [{"user_id": 1, "name": "Jon Smith"}, {"user_id": 2, "name": "John Smith"}]
  # "Jonh Smith" scores 95 against Jon and 90 against John: too close.
  assert assign_globally({0: "Jonh Smith"}, roster, threshold=90, margin=8) == {}
  # An exact read of a distinct name still clears the margin.
  assert assign_globally({0: "Jon Smith"}, roster[:1], threshold=90, margin=8)


def test_suggest_matches_runs_a_narrowed_second_round():
  calls = []
  lock = threading.Lock()

  def read_name(index, candidates):
    with lock:
      calls.append((index, tuple(candidates or ())))
    if index == 0:
      return "Ada Lovelace"
    if index == 1:
      return "Alan Turing"
    # Exam 2 is illegible against the full roster but readable once the
    # list is narrowed to the two students nobody has claimed.
    return "Grace Hopper" if candidates and len(candidates) <= 2 else "G. Hxxpr"

  results = suggest_matches(3, ROSTER, read_name)

  assert results[0]["student"]["user_id"] == 1 and results[0]["confidence"] == "high"
  assert results[1]["student"]["user_id"] == 2 and results[1]["confidence"] == "high"
  assert results[2]["student"]["user_id"] == 3 and results[2]["confidence"] == "low"
  second = [c for c in calls if c[0] == 2 and len(c[1]) == 2]
  assert second and set(second[0][1]) == {"Grace Hopper", "Edsger Dijkstra"}


def test_suggest_matches_never_reuses_a_student():
  results = suggest_matches(2, ROSTER[:1], lambda i, c: "Ada Lovelace")
  students = [r["student"]["user_id"] for r in results.values() if r["student"]]
  assert students == [1]


def test_name_reads_run_concurrently(monkeypatch):
  monkeypatch.setattr(name_matching, "NAME_READ_CONCURRENCY", 4)
  barrier = threading.Barrier(4, timeout=5)

  def read_name(index, candidates):
    if candidates and len(candidates) == len(ROSTER):
      barrier.wait()  # deadlocks unless four reads are in flight together
    return ROSTER[index]["name"]

  results = suggest_matches(4, ROSTER, read_name)
  assert all(r["confidence"] == "high" for r in results.values())


def test_failed_reads_do_not_break_matching():
  def read_name(index, candidates):
    if index == 0:
      raise RuntimeError("model down")
    return "Alan Turing"

  results = suggest_matches(2, ROSTER, read_name)
  assert results[0]["student"] is None or results[0]["confidence"] == "low"
  assert results[1]["student"]["user_id"] == 2


def test_exams_with_no_written_name_skip_the_second_round():
  calls = []

  def read_name(index, candidates):
    calls.append((index, len(candidates or ())))
    if index == 0:
      return "Ada Lovelace"
    return name_matching.NO_NAME  # empty name box

  results = suggest_matches(2, ROSTER, read_name)
  assert results[1]["student"] is None and results[1]["name"] == ""
  # Exam 1 was read once (full roster) and never offered the short list.
  assert [c for c in calls if c[0] == 1] == [(1, len(ROSTER))]


def test_name_box_is_empty_detects_blank_and_written_boxes():
  import base64
  import io
  from PIL import Image, ImageDraw
  from grading_web_ui.web_api.services.exam_processor import name_box_is_empty

  def encode(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()

  blank = Image.new("RGB", (400, 80), "white")
  ImageDraw.Draw(blank).rectangle((0, 0, 399, 79), outline="black", width=2)
  assert name_box_is_empty(encode(blank))

  written = blank.copy()
  ImageDraw.Draw(written).line((60, 50, 300, 35), fill="black", width=3)
  ImageDraw.Draw(written).line((80, 30, 120, 60), fill="black", width=3)
  assert not name_box_is_empty(encode(written))


def test_extract_name_maps_none_reply_to_no_name(monkeypatch, tmp_path):
  import fitz
  from grading_web_ui.web_api.services import exam_processor as module

  path = tmp_path / "exam.pdf"
  document = fitz.open()
  page = document.new_page()
  page.insert_text((60, 60), "Some Student Name", fontsize=24)
  document.save(path)

  class FakeAI:
    def query_ai(self, *args, **kwargs):
      return "NONE", {}

  processor = module.ExamProcessor()
  processor.ai_helper_class = FakeAI
  monkeypatch.setattr(module, "name_box_is_empty", lambda image: False)
  assert processor.extract_name(path)[0] == module.NO_NAME_WRITTEN
