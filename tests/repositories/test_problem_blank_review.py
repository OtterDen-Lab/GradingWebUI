"""Tests for the bulk blank-review repository helpers."""
import sqlite3

import pytest

from grading_web_ui.web_api.database import create_schema
from grading_web_ui.web_api.repositories import ProblemRepository


@pytest.fixture
def repo():
  conn = sqlite3.connect(":memory:")
  conn.row_factory = sqlite3.Row
  create_schema(conn.cursor())
  conn.execute("""
    INSERT INTO grading_sessions (id, assignment_id, assignment_name, course_id, status)
    VALUES (1, 1, 'Quiz', 1, 'ready')
  """)
  conn.execute("""
    INSERT INTO submissions (id, session_id, document_id, page_mappings)
    VALUES (1, 1, 1, '[]')
  """)
  rows = [
    # id, problem_number, graded, transcription_is_blank
    (1, 1, 0, 1),
    (2, 1, 0, 1),
    (3, 1, 1, 1),     # already graded
    (4, 1, 0, 0),     # AI says not blank
    (5, 1, 0, None),  # never analyzed
    (6, 2, 0, 1),     # other problem
  ]
  for problem_id, number, graded, ai_blank in rows:
    conn.execute("""
      INSERT INTO problems (id, session_id, submission_id, problem_number,
                            graded, transcription_is_blank)
      VALUES (?, 1, 1, ?, ?, ?)
    """, (problem_id, number, graded, ai_blank))
  conn.commit()
  yield ProblemRepository(conn)
  conn.close()


def test_lists_only_ungraded_ai_blanks_for_problem(repo):
  assert [p.id for p in repo.get_ungraded_ai_blank(1, 1)] == [1, 2]


def test_confirming_and_rejecting_blanks_updates_counts(repo):
  before = repo.get_counts_for_problem_number(1, 1)
  assert before["ungraded_ai_blank"] == 2

  repo.bulk_mark_as_blank([1])
  repo.clear_ai_blank_flag([2])

  confirmed = repo.get_by_id(1)
  assert confirmed.graded and confirmed.is_blank and confirmed.score == 0
  rejected = repo.get_by_id(2)
  assert not rejected.graded and rejected.transcription_is_blank is False

  after = repo.get_counts_for_problem_number(1, 1)
  assert after["ungraded_ai_blank"] == 0
  assert after["ungraded_likely_nonblank"] == 3
  assert repo.get_ungraded_ai_blank(1, 1) == []
