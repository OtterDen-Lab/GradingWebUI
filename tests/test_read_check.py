"""Second-read consistency check."""
import threading

from grading_web_ui.web_api.services import read_check
from grading_web_ui.web_api.services.read_check import (
  check_session, classify, read_similarity)


def test_similar_reads_of_real_work_are_consistent():
  first = "x = 4\\ny = 2x + 1 = 9"
  second = "y = 2x+1 = 9\\nx = 4"  # reordered, spacing differs
  assert classify(first, second, False)[0] == "consistent"


def test_invented_text_is_inconsistent():
  status, similarity = classify(
    "The gradient points uphill so we subtract it",
    "Attention lets the decoder look back at the encoder", False)
  assert status == "inconsistent" and similarity < read_check.READ_CHECK_THRESHOLD


def test_second_read_seeing_blank_is_inconsistent():
  assert classify("some answer", "[blank]", True) == ("inconsistent", 0.0)


def test_similarity_handles_empty_text():
  assert read_similarity("", "") == 100.0
  assert read_similarity("abc", "") == 0.0


class FakeRepo:
  def __init__(self, candidates):
    self.pending = list(candidates)
    self.recorded = {}
    self.lock = threading.Lock()

  def get_read_check_candidates(self, session_id, limit=50):
    with self.lock:
      batch = sorted((c for c in self.pending if c["id"] not in self.recorded),
                     key=lambda c: (c["problem_number"], c["id"]))
    return batch[:limit]

  def record_read_check(self, problem_id, status, text, similarity):
    with self.lock:
      self.recorded[problem_id] = (status, text)


def test_check_session_records_each_response_question_first():
  candidates = [
    {"id": 10, "problem_number": 2, "transcription": "b = 3"},
    {"id": 3, "problem_number": 1, "transcription": "a = 1"},
    {"id": 4, "problem_number": 1, "transcription": "a = 2"},
  ]
  repo = FakeRepo(candidates)
  order = []

  def second_read(problem_id):
    with repo.lock:
      # Record which question was being worked on when this read started.
      order.append((problem_id, len(repo.recorded)))
    return {3: ("a = 1", False), 4: ("cats are great", False), 10: ("", True)}[problem_id]

  assert check_session(1, second_read, repo=repo, batch_size=2) == 3
  assert repo.recorded[3][0] == "consistent"
  assert repo.recorded[4][0] == "inconsistent"
  assert repo.recorded[10][0] == "inconsistent"
  # Question 1 is fully checked before question 2 starts.
  started = dict(order)
  assert started[10] == 2 and started[3] < 2 and started[4] < 2


def test_failed_reads_are_recorded_not_retried_forever():
  repo = FakeRepo([{"id": 1, "problem_number": 1, "transcription": "x"}])

  def second_read(problem_id):
    raise RuntimeError("model down")

  assert check_session(1, second_read, repo=repo) == 1
  assert repo.recorded[1][0] == "error"


def test_retranscribing_clears_a_stale_check(tmp_path, monkeypatch):
  monkeypatch.setenv("GRADING_DB_PATH", str(tmp_path / "t.db"))
  from grading_web_ui.web_api import database
  database.init_database()
  from grading_web_ui.web_api.repositories import ProblemRepository
  with database.get_db_connection() as conn:
    conn.execute("INSERT INTO grading_sessions (assignment_id, assignment_name, course_id, status) "
                 "VALUES (1, 'a', 1, 'ready')")
    conn.execute("INSERT INTO submissions (session_id, document_id, page_mappings) VALUES (1, 1, '[]')")
    conn.execute("INSERT INTO problems (session_id, submission_id, problem_number, "
                 "read_check_status, read_check_text) VALUES (1, 1, 1, 'inconsistent', 'old')")
  repo = ProblemRepository()
  repo.update_transcription(1, "new text", "m", False, None, None)
  problem = repo.get_by_id(1)
  assert problem.read_check_status is None and problem.read_check_text is None
