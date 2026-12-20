"""
Repository for individual problems within submissions.
"""
from typing import Optional, List, Dict
import sqlite3
import json
from datetime import datetime

from .base import BaseRepository
from ..domain.problem import Problem


class ProblemRepository(BaseRepository[Problem]):
  """
  Data access for problems.

  Handles individual problem instances within student submissions.
  Supports bulk operations and grading workflows.
  """

  def _row_to_domain(self, row: sqlite3.Row) -> Problem:
    """Convert database row to Problem domain object."""
    region_coords = None
    if row["region_coords"]:
      try:
        region_coords = json.loads(row["region_coords"])
      except json.JSONDecodeError:
        region_coords = None

    # Parse timestamps
    graded_at = None
    if row["graded_at"]:
      try:
        graded_at = datetime.fromisoformat(row["graded_at"])
      except (ValueError, TypeError):
        pass

    transcription_cached_at = None
    if row["transcription_cached_at"]:
      try:
        transcription_cached_at = datetime.fromisoformat(row["transcription_cached_at"])
      except (ValueError, TypeError):
        pass

    return Problem(
      id=row["id"],
      session_id=row["session_id"],
      submission_id=row["submission_id"],
      problem_number=row["problem_number"],
      score=row["score"],
      feedback=row["feedback"],
      graded=bool(row["graded"]),
      graded_at=graded_at,
      is_blank=bool(row["is_blank"]),
      blank_confidence=row["blank_confidence"] or 0.0,
      blank_method=row["blank_method"],
      blank_reasoning=row["blank_reasoning"],
      max_points=row["max_points"],
      ai_reasoning=row["ai_reasoning"],
      region_coords=region_coords,
      qr_encrypted_data=row["qr_encrypted_data"],
      transcription=row["transcription"],
      transcription_model=row["transcription_model"],
      transcription_cached_at=transcription_cached_at,
      transcription_is_blank=(
        bool(row["transcription_is_blank"])
        if row["transcription_is_blank"] is not None else None
      ),
      transcription_is_effectively_blank=(
        bool(row["transcription_is_effectively_blank"])
        if row["transcription_is_effectively_blank"] is not None else None
      ),
      transcription_is_relevant=(
        bool(row["transcription_is_relevant"])
        if row["transcription_is_relevant"] is not None else None
      )
    )

  def _canvas_user_filter_clause(self,
                                 canvas_user_ids: Optional[List[int]],
                                 alias: str = "s") -> tuple[str, tuple]:
    """
    Build an optional SQL filter for a set of Canvas user IDs.

    Args:
      canvas_user_ids: Filter values or None to disable filtering.
      alias: Table alias for the submissions table.

    Returns:
      Tuple of (sql_fragment, params).
    """
    if canvas_user_ids is None:
      return "", ()
    if not canvas_user_ids:
      return " AND 1 = 0", ()

    placeholders = ", ".join("?" for _ in canvas_user_ids)
    return f" AND {alias}.canvas_user_id IN ({placeholders})", tuple(canvas_user_ids)

  def get_by_id(self, problem_id: int) -> Optional[Problem]:
    """
    Get problem by ID.

    Args:
      problem_id: Problem primary key

    Returns:
      Problem or None if not found
    """
    with self._get_connection() as conn:
      return self._execute_and_fetch_one(
        conn,
        "SELECT * FROM problems WHERE id = ?",
        (problem_id,)
      )

  def get_by_submission(self, submission_id: int) -> List[Problem]:
    """
    Get all problems for a submission.

    Args:
      submission_id: Submission primary key

    Returns:
      List of Problem objects ordered by problem_number
    """
    with self._get_connection() as conn:
      return self._execute_and_fetch_all(
        conn,
        """
        SELECT * FROM problems
        WHERE submission_id = ?
        ORDER BY problem_number
        """,
        (submission_id,)
      )

  def get_by_session_batch(self, session_id: int) -> List[Problem]:
    """
    Get all problems for all submissions in a session.

    More efficient than per-submission queries (avoids N+1).
    Use for export operations.

    Args:
      session_id: Session primary key

    Returns:
      List of Problem objects ordered by submission_id, problem_number
    """
    with self._get_connection() as conn:
      return self._execute_and_fetch_all(
        conn,
        """
        SELECT * FROM problems
        WHERE session_id = ?
        ORDER BY submission_id, problem_number
        """,
        (session_id,)
      )

  def get_for_handwriting_analysis(self, session_id: int, problem_number: int,
                                   overwrite: bool = False) -> List[Problem]:
    """Return every response, or only responses without saved analysis."""
    cache_filter = "" if overwrite else """
          AND (transcription IS NULL OR TRIM(transcription) = '')"""
    with self._get_connection() as conn:
      return self._execute_and_fetch_all(
        conn,
        f"""
        SELECT * FROM problems
        WHERE session_id = ?
          AND problem_number = ?
          {cache_filter}
        ORDER BY id
        """,
        (session_id, problem_number)
      )

  def get_ids_for_handwriting_analysis(self, session_id: int) -> List[int]:
    """Return uncached problem IDs in a session for automatic analysis."""
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        SELECT id FROM problems
        WHERE session_id = ?
          AND (transcription IS NULL OR TRIM(transcription) = '')
        ORDER BY id
      """, (session_id,))
      return [int(row["id"]) for row in cursor.fetchall()]

  def get_comparison_rows_for_session(self, session_id: int) -> List[Dict]:
    """
    Get per-problem comparison rows joined with submission file hash.
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute(
        """
        SELECT s.file_hash,
               p.problem_number,
               p.score,
               p.feedback,
               p.graded,
               p.is_blank,
               p.submission_id
        FROM problems p
        JOIN submissions s ON p.submission_id = s.id
        WHERE p.session_id = ? AND s.file_hash IS NOT NULL
        """,
        (session_id, ),
      )
      return [dict(row) for row in cursor.fetchall()]

  def create(self, problem: Problem) -> Problem:
    """
    Create single problem.

    Args:
      problem: Problem to create (id will be ignored)

    Returns:
      Problem with id populated
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()

      region_coords_json = None
      if problem.region_coords:
        region_coords_json = json.dumps(problem.region_coords)

      cursor.execute("""
        INSERT INTO problems
        (session_id, submission_id, problem_number, graded,
         is_blank, blank_confidence, blank_method, blank_reasoning,
         max_points, region_coords, qr_encrypted_data,
         score, feedback, graded_at, ai_reasoning,
         transcription, transcription_model, transcription_cached_at,
         transcription_is_blank, transcription_is_relevant)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      """, (
        problem.session_id,
        problem.submission_id,
        problem.problem_number,
        1 if problem.graded else 0,
        1 if problem.is_blank else 0,
        problem.blank_confidence,
        problem.blank_method,
        problem.blank_reasoning,
        problem.max_points,
        region_coords_json,
        problem.qr_encrypted_data,
        problem.score,
        problem.feedback,
        problem.graded_at.isoformat() if problem.graded_at else None,
        problem.ai_reasoning,
        problem.transcription,
        problem.transcription_model,
        problem.transcription_cached_at.isoformat() if problem.transcription_cached_at else None,
        None if problem.transcription_is_blank is None else int(problem.transcription_is_blank),
        None if problem.transcription_is_relevant is None else int(problem.transcription_is_relevant)
      ))

      problem_id = cursor.lastrowid
      cursor.execute("SELECT * FROM problems WHERE id = ?", (problem_id,))
      row = cursor.fetchone()
      return self._row_to_domain(row)

  def bulk_create(self, problems: List[Problem]) -> List[Problem]:
    """
    Create multiple problems in one transaction.

    Critical for uploads.py - creates 1000+ problems per upload.
    Must be fast and maintain transaction boundary.

    Args:
      problems: List of Problem objects to create

    Returns:
      List of created Problem objects with IDs
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      created_problems = []

      for prob in problems:
        region_coords_json = None
        if prob.region_coords:
          region_coords_json = json.dumps(prob.region_coords)

        cursor.execute("""
          INSERT INTO problems
          (session_id, submission_id, problem_number, graded,
           is_blank, blank_confidence, blank_method, blank_reasoning,
           max_points, region_coords, qr_encrypted_data,
           score, feedback, graded_at, ai_reasoning,
           transcription, transcription_model, transcription_cached_at,
           transcription_is_blank, transcription_is_relevant)
          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
          prob.session_id,
          prob.submission_id,
          prob.problem_number,
          1 if prob.graded else 0,
          1 if prob.is_blank else 0,
          prob.blank_confidence,
          prob.blank_method,
          prob.blank_reasoning,
          prob.max_points,
          region_coords_json,
          prob.qr_encrypted_data,
          prob.score,
          prob.feedback,
          prob.graded_at.isoformat() if prob.graded_at else None,
          prob.ai_reasoning,
          prob.transcription,
          prob.transcription_model,
          prob.transcription_cached_at.isoformat() if prob.transcription_cached_at else None,
          None if prob.transcription_is_blank is None else int(prob.transcription_is_blank),
          None if prob.transcription_is_relevant is None else int(prob.transcription_is_relevant)
        ))

        problem_id = cursor.lastrowid
        cursor.execute("SELECT * FROM problems WHERE id = ?", (problem_id,))
        row = cursor.fetchone()
        created_problems.append(self._row_to_domain(row))

      return created_problems

  def get_sample_for_problem_number(self, session_id: int, problem_number: int) -> Optional[Problem]:
    """
    Get a sample problem for a specific problem number.

    Used for AI question extraction - any problem instance will do.

    Args:
      session_id: Session primary key
      problem_number: Problem number

    Returns:
      A sample Problem or None if not found
    """
    with self._get_connection() as conn:
      return self._execute_and_fetch_one(
        conn,
        """
        SELECT * FROM problems
        WHERE session_id = ? AND problem_number = ?
        LIMIT 1
        """,
        (session_id, problem_number)
      )

  def get_next_ungraded(self, session_id: int, problem_number: int,
                        exclude_problem_ids: Optional[List[int]] = None) -> Optional[Problem]:
    """
    Get next ungraded problem for a specific problem number.

    Orders non-blank before blank, then random.
    Used in grading workflow.

    Args:
      session_id: Session primary key
      problem_number: Problem number to grade

    Returns:
      Next ungraded Problem or None if all graded
    """
    exclude_ids = []
    if exclude_problem_ids:
      exclude_ids = sorted({
        int(problem_id) for problem_id in exclude_problem_ids
        if problem_id is not None and int(problem_id) > 0
      })

    with self._get_connection() as conn:
      if not exclude_ids:
        return self._execute_and_fetch_one(
          conn,
          """
          SELECT * FROM problems
          WHERE session_id = ? AND problem_number = ? AND graded = 0
          ORDER BY CASE
            WHEN transcription_is_blank = 1 THEN 3
            WHEN transcription_is_relevant = 0 THEN 1
            ELSE 0
          END, RANDOM()
          LIMIT 1
          """,
          (session_id, problem_number)
        )

      cursor = conn.cursor()
      placeholders = ",".join("?" for _ in exclude_ids)
      cursor.execute(f"""
        SELECT * FROM problems
        WHERE session_id = ? AND problem_number = ? AND graded = 0
          AND id NOT IN ({placeholders})
        ORDER BY CASE
          WHEN transcription_is_blank = 1 THEN 3
          WHEN transcription_is_relevant = 0 THEN 1
          ELSE 0
        END, RANDOM()
        LIMIT 1
      """, (session_id, problem_number, *exclude_ids))
      row = cursor.fetchone()
      return self._row_to_domain(row) if row else None

  def get_next_ungraded_untriaged(self, session_id: int,
                                  problem_number: int,
                                  exclude_problem_ids: Optional[List[int]] = None) -> Optional[Problem]:
    """
    Get next ungraded problem with no subjective triage assignment.

    Used for subjective grading flow where responses are first bucketed.
    """
    exclude_ids = []
    if exclude_problem_ids:
      exclude_ids = sorted({
        int(problem_id) for problem_id in exclude_problem_ids
        if problem_id is not None and int(problem_id) > 0
      })

    with self._get_connection() as conn:
      if not exclude_ids:
        return self._execute_and_fetch_one(
          conn,
          """
          SELECT p.*
          FROM problems p
          LEFT JOIN subjective_triage st ON st.problem_id = p.id
          WHERE p.session_id = ? AND p.problem_number = ? AND p.graded = 0
            AND st.problem_id IS NULL
          ORDER BY CASE
            WHEN p.transcription_is_blank = 1 THEN 3
            WHEN p.transcription_is_relevant = 0 THEN 1
            ELSE 0
          END, RANDOM()
          LIMIT 1
          """,
          (session_id, problem_number)
        )

      cursor = conn.cursor()
      placeholders = ",".join("?" for _ in exclude_ids)
      cursor.execute(f"""
        SELECT p.*
        FROM problems p
        LEFT JOIN subjective_triage st ON st.problem_id = p.id
        WHERE p.session_id = ? AND p.problem_number = ? AND p.graded = 0
          AND st.problem_id IS NULL
          AND p.id NOT IN ({placeholders})
        ORDER BY CASE
          WHEN p.transcription_is_blank = 1 THEN 3
          WHEN p.transcription_is_relevant = 0 THEN 1
          ELSE 0
        END, RANDOM()
        LIMIT 1
      """, (session_id, problem_number, *exclude_ids))
      row = cursor.fetchone()
      return self._row_to_domain(row) if row else None

  def get_previous_graded(self, session_id: int, problem_number: int) -> Optional[Problem]:
    """
    Get most recently graded problem for a problem number.

    Used for review functionality.

    Args:
      session_id: Session primary key
      problem_number: Problem number

    Returns:
      Most recently graded Problem or None
    """
    with self._get_connection() as conn:
      return self._execute_and_fetch_one(
        conn,
        """
        SELECT * FROM problems
        WHERE session_id = ? AND problem_number = ? AND graded = 1
        ORDER BY graded_at DESC
        LIMIT 1
        """,
        (session_id, problem_number)
      )

  def get_previous_triaged(self, session_id: int,
                           problem_number: int) -> Optional[Problem]:
    """Get most recently triaged (but not graded) problem for a problem number."""
    with self._get_connection() as conn:
      return self._execute_and_fetch_one(
        conn,
        """
        SELECT p.*
        FROM problems p
        JOIN subjective_triage st ON st.problem_id = p.id
        WHERE p.session_id = ? AND p.problem_number = ? AND p.graded = 0
        ORDER BY st.updated_at DESC
        LIMIT 1
        """,
        (session_id, problem_number)
      )

  def get_next_triaged_in_bucket(self, session_id: int, problem_number: int,
                                 bucket_id: str,
                                 current_problem_id: Optional[int] = None) -> Optional[Problem]:
    """Get next triaged/ungraded response within a specific subjective bucket."""
    with self._get_connection() as conn:
      cursor = conn.cursor()

      if current_problem_id is not None:
        cursor.execute("""
          SELECT p.*
          FROM problems p
          JOIN subjective_triage st ON st.problem_id = p.id
          WHERE p.session_id = ? AND p.problem_number = ? AND p.graded = 0
            AND st.bucket_id = ? AND p.id > ?
          ORDER BY p.id ASC
          LIMIT 1
        """, (session_id, problem_number, bucket_id, current_problem_id))
        row = cursor.fetchone()
        if row:
          return self._row_to_domain(row)

      cursor.execute("""
        SELECT p.*
        FROM problems p
        JOIN subjective_triage st ON st.problem_id = p.id
        WHERE p.session_id = ? AND p.problem_number = ? AND p.graded = 0
          AND st.bucket_id = ?
        ORDER BY p.id ASC
        LIMIT 1
      """, (session_id, problem_number, bucket_id))
      row = cursor.fetchone()
      return self._row_to_domain(row) if row else None

  def get_previous_triaged_in_bucket(self, session_id: int, problem_number: int,
                                     bucket_id: str,
                                     current_problem_id: Optional[int] = None) -> Optional[Problem]:
    """Get previous triaged/ungraded response within a specific subjective bucket."""
    with self._get_connection() as conn:
      cursor = conn.cursor()

      if current_problem_id is not None:
        cursor.execute("""
          SELECT p.*
          FROM problems p
          JOIN subjective_triage st ON st.problem_id = p.id
          WHERE p.session_id = ? AND p.problem_number = ? AND p.graded = 0
            AND st.bucket_id = ? AND p.id < ?
          ORDER BY p.id DESC
          LIMIT 1
        """, (session_id, problem_number, bucket_id, current_problem_id))
        row = cursor.fetchone()
        if row:
          return self._row_to_domain(row)

      cursor.execute("""
        SELECT p.*
        FROM problems p
        JOIN subjective_triage st ON st.problem_id = p.id
        WHERE p.session_id = ? AND p.problem_number = ? AND p.graded = 0
          AND st.bucket_id = ?
        ORDER BY p.id DESC
        LIMIT 1
      """, (session_id, problem_number, bucket_id))
      row = cursor.fetchone()
      return self._row_to_domain(row) if row else None

  def get_random_triaged_in_bucket(self, session_id: int, problem_number: int,
                                   bucket_id: str) -> Optional[Problem]:
    """Get a random triaged/ungraded response from one subjective bucket."""
    with self._get_connection() as conn:
      return self._execute_and_fetch_one(
        conn,
        """
        SELECT p.*
        FROM problems p
        JOIN subjective_triage st ON st.problem_id = p.id
        WHERE p.session_id = ? AND p.problem_number = ? AND p.graded = 0
          AND st.bucket_id = ?
        ORDER BY RANDOM()
        LIMIT 1
        """,
        (session_id, problem_number, bucket_id)
      )

  def update_grade(self, problem_id: int, score: float,
                  feedback: Optional[str] = None,
                  ai_reasoning: Optional[str] = None) -> None:
    """
    Update problem with grade.

    Common operation - called frequently during grading.

    Args:
      problem_id: Problem primary key
      score: Points awarded
      feedback: Optional grader feedback
      ai_reasoning: Optional AI-generated reasoning
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        UPDATE problems
        SET score = ?, feedback = ?, ai_reasoning = ?,
            graded = 1, graded_at = CURRENT_TIMESTAMP
        WHERE id = ?
      """, (score, feedback, ai_reasoning, problem_id))

  def mark_as_blank(self, problem_id: int, feedback: Optional[str] = None) -> None:
    """
    Mark problem as blank (manual detection).

    Sets score to 0, graded to 1, is_blank to 1, and records manual blank method.

    Args:
      problem_id: Problem primary key
      feedback: Optional grader feedback
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        UPDATE problems
        SET score = 0,
            feedback = ?,
            graded = 1,
            graded_at = CURRENT_TIMESTAMP,
            is_blank = 1,
            blank_method = 'manual',
            blank_reasoning = 'Manually marked as blank by grader (dash in score field)'
        WHERE id = ?
      """, (feedback, problem_id))

  def bulk_grade(self, problem_ids: List[int], score: float,
                 feedback: Optional[str] = None,
                 ai_reasoning: Optional[str] = None) -> int:
    """
    Apply the same numeric grade to many problem rows.

    Returns number of rows updated.
    """
    if not problem_ids:
      return 0
    with self._get_connection() as conn:
      cursor = conn.cursor()
      placeholders = ",".join("?" for _ in problem_ids)
      cursor.execute(f"""
        UPDATE problems
        SET score = ?, feedback = ?, ai_reasoning = ?,
            graded = 1, graded_at = CURRENT_TIMESTAMP
        WHERE id IN ({placeholders})
      """, (score, feedback, ai_reasoning, *problem_ids))
      return int(cursor.rowcount or 0)

  def bulk_mark_as_blank(self, problem_ids: List[int],
                         feedback: Optional[str] = None) -> int:
    """
    Mark many problems as manual blank.

    Sets score to 0, graded to 1, is_blank to 1, and manual blank metadata.
    Returns number of rows updated.
    """
    if not problem_ids:
      return 0
    with self._get_connection() as conn:
      cursor = conn.cursor()
      placeholders = ",".join("?" for _ in problem_ids)
      cursor.execute(f"""
        UPDATE problems
        SET score = 0,
            feedback = ?,
            graded = 1,
            graded_at = CURRENT_TIMESTAMP,
            is_blank = 1,
            blank_method = 'manual',
            blank_reasoning = 'Manually marked as blank by grader (dash in score field)'
        WHERE id IN ({placeholders})
      """, (feedback, *problem_ids))
      return int(cursor.rowcount or 0)

  def bulk_ungrade(self, problem_ids: List[int]) -> int:
    """Reopen graded problems by clearing score/feedback and graded flags."""
    if not problem_ids:
      return 0
    with self._get_connection() as conn:
      cursor = conn.cursor()
      placeholders = ",".join("?" for _ in problem_ids)
      cursor.execute(f"""
        UPDATE problems
        SET score = NULL,
            feedback = NULL,
            graded = 0,
            graded_at = NULL
        WHERE id IN ({placeholders})
      """, tuple(problem_ids))
      return int(cursor.rowcount or 0)

  def clear_grades_for_problem_number(self, session_id: int,
                                      problem_number: int) -> int:
    """Clear every submitted grade for one problem in a session.

    Handwriting analysis and subjective triage assignments are intentionally
    retained, so the problem can be regraded without repeating that work.
    Manual and AI blank decisions are grade outcomes, and are reset along with
    the score; import-time blank heuristics are preserved.
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        UPDATE problems
        SET score = NULL,
            feedback = NULL,
            ai_reasoning = NULL,
            graded = 0,
            graded_at = NULL,
            is_blank = CASE
              WHEN LOWER(COALESCE(blank_method, '')) IN ('manual', 'ai') THEN 0
              ELSE is_blank
            END,
            blank_confidence = CASE
              WHEN LOWER(COALESCE(blank_method, '')) IN ('manual', 'ai') THEN NULL
              ELSE blank_confidence
            END,
            blank_method = CASE
              WHEN LOWER(COALESCE(blank_method, '')) IN ('manual', 'ai') THEN NULL
              ELSE blank_method
            END,
            blank_reasoning = CASE
              WHEN LOWER(COALESCE(blank_method, '')) IN ('manual', 'ai') THEN NULL
              ELSE blank_reasoning
            END
        WHERE session_id = ? AND problem_number = ? AND graded = 1
      """, (session_id, problem_number))
      return int(cursor.rowcount or 0)

  def update_transcription(self, problem_id: int, transcription: str, model: str,
                           is_blank: bool, is_effectively_blank: Optional[bool],
                           is_relevant: Optional[bool]) -> None:
    """
    Cache transcription for a problem.

    Args:
      problem_id: Problem primary key
      transcription: Transcribed text
      model: Model name used for transcription
      is_blank: Blank judgment returned by the transcription model
      is_effectively_blank: Whether content is only doodles or stray marks
      is_relevant: Whether content attempts to answer the printed question
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        UPDATE problems
        SET transcription = ?, transcription_model = ?,
            transcription_is_blank = ?, transcription_is_effectively_blank = ?,
            transcription_is_relevant = ?, transcription_cached_at = CURRENT_TIMESTAMP
        WHERE id = ?
      """, (transcription, model, 1 if is_blank else 0,
            None if is_effectively_blank is None else int(is_effectively_blank),
            None if is_relevant is None else int(is_relevant),
            problem_id))

  def update_qr_data(self, problem_id: int, max_points: float, encrypted_data: Optional[str] = None) -> None:
    """
    Update problem with QR code data.

    Args:
      problem_id: Problem primary key
      max_points: Maximum points from QR code
      encrypted_data: Encrypted QR data
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        UPDATE problems
        SET max_points = ?, qr_encrypted_data = ?,
            regeneration_cache_key = NULL,
            regeneration_response_json = NULL,
            regeneration_cached_at = NULL
        WHERE id = ?
      """, (max_points, encrypted_data, problem_id))

  def get_regeneration_cache(self, problem_id: int) -> Optional[Dict]:
    """
    Get persisted regeneration cache entry for a problem.

    Returns:
      Dict with cache_key and response payload, or None.
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        SELECT regeneration_cache_key, regeneration_response_json
        FROM problems
        WHERE id = ?
      """, (problem_id,))
      row = cursor.fetchone()
      if not row:
        return None
      cache_key = row["regeneration_cache_key"]
      payload_json = row["regeneration_response_json"]
      if not cache_key or not payload_json:
        return None
      try:
        payload = json.loads(payload_json)
      except (TypeError, json.JSONDecodeError):
        return None
      if not isinstance(payload, dict):
        return None
      return {"cache_key": cache_key, "response": payload}

  def set_regeneration_cache(self, problem_id: int, cache_key: str,
                             response: Dict) -> None:
    """
    Persist regeneration cache entry for a problem.
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        UPDATE problems
        SET regeneration_cache_key = ?,
            regeneration_response_json = ?,
            regeneration_cached_at = CURRENT_TIMESTAMP
        WHERE id = ?
      """, (cache_key, json.dumps(response), problem_id))

  def clear_regeneration_cache(self, problem_id: int) -> None:
    """
    Clear persisted regeneration cache entry for a problem.
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        UPDATE problems
        SET regeneration_cache_key = NULL,
            regeneration_response_json = NULL,
            regeneration_cached_at = NULL
        WHERE id = ?
      """, (problem_id,))

  def clear_regeneration_cache_for_session(self, session_id: int) -> int:
    """Clear persisted regenerated-answer cache entries for one session."""
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        UPDATE problems
        SET regeneration_cache_key = NULL,
            regeneration_response_json = NULL,
            regeneration_cached_at = NULL
        WHERE session_id = ?
      """, (session_id,))
      return int(cursor.rowcount or 0)

  def get_counts_for_problem_number(self, session_id: int,
                                   problem_number: int,
                                   canvas_user_ids: Optional[List[int]] = None) -> Dict[str, int]:
    """
    Get various counts for a problem number.

    Used in problem display to show progress.

    Args:
      session_id: Session primary key
      problem_number: Problem number

    Returns:
      Dict with separate heuristic and handwriting-AI blank counts.
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      filter_sql, filter_params = self._canvas_user_filter_clause(canvas_user_ids)
      cursor.execute(f"""
        SELECT
          COUNT(*) as total,
          SUM(CASE WHEN graded = 1 THEN 1 ELSE 0 END) as graded,
          SUM(CASE WHEN graded = 0 AND transcription_is_blank = 1 THEN 1 ELSE 0 END) as ungraded_blank,
          SUM(CASE WHEN graded = 0 AND transcription_is_blank = 1 THEN 1 ELSE 0 END) as ungraded_ai_blank,
          SUM(CASE WHEN transcription_is_blank = 1 THEN 1 ELSE 0 END) as ai_blank,
          SUM(CASE WHEN transcription_is_blank IS NOT NULL THEN 1 ELSE 0 END) as ai_analyzed,
          SUM(CASE WHEN graded = 0 AND transcription_is_blank IS NOT NULL THEN 1 ELSE 0 END) as ungraded_ai_analyzed,
          SUM(CASE WHEN graded = 0 AND COALESCE(transcription_is_blank, 0) = 0
                   THEN 1 ELSE 0 END) as ungraded_nonblank,
          SUM(CASE WHEN graded = 0 AND COALESCE(transcription_is_blank, 0) = 0
                   THEN 1 ELSE 0 END) as ungraded_likely_nonblank
        FROM problems p
        JOIN submissions s ON s.id = p.submission_id
        WHERE p.session_id = ? AND p.problem_number = ?{filter_sql}
      """, (session_id, problem_number, *filter_params))

      row = cursor.fetchone()
      return {
        "total": row["total"] or 0,
        "graded": row["graded"] or 0,
        "ungraded_blank": row["ungraded_blank"] or 0,
        "ungraded_ai_blank": row["ungraded_ai_blank"] or 0,
        "ai_blank": row["ai_blank"] or 0,
        "ai_analyzed": row["ai_analyzed"] or 0,
        "ungraded_ai_analyzed": row["ungraded_ai_analyzed"] or 0,
        "ungraded_nonblank": row["ungraded_nonblank"] or 0,
        # Ungraded responses expected to need real grading: everything the
        # AI handwriting analysis has not judged blank. The import-time
        # heuristic blank flag is intentionally ignored.
        "ungraded_likely_nonblank": row["ungraded_likely_nonblank"] or 0,
      }

  def count_ungraded_for_problem_number(self, session_id: int, problem_number: int) -> int:
    """
    Count ungraded problems for specific problem number.

    Args:
      session_id: Session primary key
      problem_number: Problem number

    Returns:
      Count of ungraded problems
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute(
        """
        SELECT COUNT(*) as count
        FROM problems
        WHERE session_id = ? AND problem_number = ? AND graded = 0
        """,
        (session_id, problem_number)
      )
      return cursor.fetchone()["count"]

  def count_ungraded(self, session_id: int) -> int:
    """
    Count ungraded problems in session.

    Args:
      session_id: Session primary key

    Returns:
      Number of ungraded problems
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute(
        "SELECT COUNT(*) FROM problems WHERE session_id = ? AND graded = 0",
        (session_id,)
      )
      return cursor.fetchone()[0]

  def get_all_for_problem_number(self, session_id: int,
                                 problem_number: int,
                                 graded_only: bool = False) -> List[Problem]:
    """
    Get all instances of a specific problem number.

    Used for statistics and AI grading.

    Args:
      session_id: Session primary key
      problem_number: Problem number
      graded_only: Only return graded problems

    Returns:
      List of Problem objects
    """
    with self._get_connection() as conn:
      if graded_only:
        return self._execute_and_fetch_all(
          conn,
          """
          SELECT * FROM problems
          WHERE session_id = ? AND problem_number = ? AND graded = 1
          ORDER BY submission_id
          """,
          (session_id, problem_number)
        )
      else:
        return self._execute_and_fetch_all(
          conn,
          """
          SELECT * FROM problems
          WHERE session_id = ? AND problem_number = ?
          ORDER BY submission_id
          """,
          (session_id, problem_number)
        )

  def get_graded_with_student_names(self, session_id: int, problem_number: int,
                                     limit: int = 20, offset: int = 0) -> tuple[List[dict], int]:
    """
    Get graded problems with student names for review.

    Returns problems joined with submission data for display.

    Args:
      session_id: Session primary key
      problem_number: Problem number
      limit: Max number of problems to return
      offset: Pagination offset

    Returns:
      Tuple of (list of problem dicts with student_name, total count)
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()

      # Get total count
      cursor.execute("""
        SELECT COUNT(*) as count
        FROM problems
        WHERE session_id = ? AND problem_number = ? AND graded = 1
      """, (session_id, problem_number))

      total_count = cursor.fetchone()["count"]

      if total_count == 0:
        return ([], 0)

      # Get graded problems with student names
      cursor.execute("""
        SELECT p.*, s.student_name
        FROM problems p
        LEFT JOIN submissions s ON p.submission_id = s.id
        WHERE p.session_id = ? AND p.problem_number = ? AND p.graded = 1
        ORDER BY p.graded_at DESC
        LIMIT ? OFFSET ?
      """, (session_id, problem_number, limit, offset))

      problems = []
      for row in cursor.fetchall():
        problems.append(dict(row))

      return (problems, total_count)

  def delete_by_session(self, session_id: int) -> int:
    """
    Delete all problems for session.

    Args:
      session_id: Session primary key

    Returns:
      Number of problems deleted
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("DELETE FROM problems WHERE session_id = ?", (session_id,))
      return cursor.rowcount

  def delete_by_submission(self, submission_id: int) -> int:
    """
    Delete all problems for a submission.

    Args:
      submission_id: Submission primary key

    Returns:
      Number of problems deleted
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("DELETE FROM problems WHERE submission_id = ?",
                     (submission_id,))
      return cursor.rowcount

  def get_submission_ids_with_problems(self, session_id: int) -> set:
    """
    Get set of submission IDs that already have problems.
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        SELECT DISTINCT submission_id
        FROM problems
        WHERE session_id = ?
      """, (session_id,))
      return {row["submission_id"] for row in cursor.fetchall()}

  def get_distinct_problem_numbers(self,
                                   session_id: int,
                                   canvas_user_ids: Optional[List[int]] = None) -> List[int]:
    """
    Get list of all problem numbers in session.

    Args:
      session_id: Session primary key

    Returns:
      Sorted list of problem numbers
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      filter_sql, filter_params = self._canvas_user_filter_clause(canvas_user_ids)
      cursor.execute(f"""
        SELECT DISTINCT problem_number
        FROM problems p
        JOIN submissions s ON s.id = p.submission_id
        WHERE p.session_id = ?{filter_sql}
        ORDER BY problem_number
      """, (session_id, *filter_params))
      return [row["problem_number"] for row in cursor.fetchall()]

  def update_max_points_bulk(self, session_id: int, problem_number: int,
                            max_points: float) -> int:
    """
    Update max_points for all problems with given problem_number.

    Used when metadata max_points is updated.

    Args:
      session_id: Session primary key
      problem_number: Problem number
      max_points: New max points value

    Returns:
      Number of problems updated
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        UPDATE problems
        SET max_points = ?
        WHERE session_id = ? AND problem_number = ?
      """, (max_points, session_id, problem_number))
      return cursor.rowcount

  def get_session_overall_stats(self, session_id: int,
                                canvas_user_ids: Optional[List[int]] = None) -> Dict:
    """
    Get overall statistics for a session.

    Returns total_submissions, total_problems, problems_graded.

    Args:
      session_id: Session primary key

    Returns:
      Dict with overall statistics
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      filter_sql, filter_params = self._canvas_user_filter_clause(canvas_user_ids)
      cursor.execute(f"""
        SELECT
          COUNT(DISTINCT s.id) as total_submissions,
          COUNT(*) as total_problems,
          SUM(CASE WHEN p.graded = 1 THEN 1 ELSE 0 END) as problems_graded
        FROM problems p
        JOIN submissions s ON s.id = p.submission_id
        WHERE p.session_id = ?{filter_sql}
      """, (session_id, *filter_params))

      row = cursor.fetchone()
      return {
        "total_submissions": row["total_submissions"] or 0,
        "total_problems": row["total_problems"] or 0,
        "problems_graded": row["problems_graded"] or 0
      }

  def get_problem_scores_and_blanks(self, session_id: int, problem_number: int,
                                    canvas_user_ids: Optional[List[int]] = None) -> tuple[List[float], int]:
    """
    Get scores and manual blank count for a specific problem.

    Args:
      session_id: Session primary key
      problem_number: Problem number

    Returns:
      Tuple of (list of scores, num_manual_blank)
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      filter_sql, filter_params = self._canvas_user_filter_clause(canvas_user_ids)
      cursor.execute(f"""
        SELECT score, is_blank, blank_method, blank_reasoning
        FROM problems p
        JOIN submissions s ON s.id = p.submission_id
        WHERE p.session_id = ? AND p.problem_number = ? AND p.graded = 1{filter_sql}
      """, (session_id, problem_number, *filter_params))

      results = cursor.fetchall()
      scores = [row["score"] for row in results if row["score"] is not None]
      num_manual_blank = sum(
        1 for row in results
        if row["is_blank"] and (
          (row["blank_method"] or "").strip().lower() == "manual"
          or ((row["blank_method"] is None)
              and str(row["blank_reasoning"] or "").startswith(
                "Manually marked as blank"))
        ))
      return (scores, num_manual_blank)

  def get_manual_blank_counts_for_problem_number(self, session_id: int,
                                                 problem_number: int,
                                                 canvas_user_ids: Optional[List[int]] = None) -> Dict[str, int]:
    """
    Get graded/ungraded manual blank counts for a problem number.

    Manual blanks are explicit grader entries (dash input), not heuristic/AI flags.
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      filter_sql, filter_params = self._canvas_user_filter_clause(canvas_user_ids)
      cursor.execute(f"""
        SELECT
          SUM(
            CASE
              WHEN graded = 1
               AND is_blank = 1
               AND (
                 LOWER(COALESCE(blank_method, '')) = 'manual'
                 OR (
                   blank_method IS NULL
                   AND blank_reasoning LIKE 'Manually marked as blank%'
                 )
               )
              THEN 1 ELSE 0
            END
          ) as graded_manual_blank,
          SUM(
            CASE
              WHEN graded = 0
               AND is_blank = 1
               AND (
                 LOWER(COALESCE(blank_method, '')) = 'manual'
                 OR (
                   blank_method IS NULL
                   AND blank_reasoning LIKE 'Manually marked as blank%'
                 )
               )
              THEN 1 ELSE 0
            END
          ) as ungraded_manual_blank
        FROM problems p
        JOIN submissions s ON s.id = p.submission_id
        WHERE p.session_id = ? AND p.problem_number = ?{filter_sql}
      """, (session_id, problem_number, *filter_params))

      row = cursor.fetchone()
      return {
        "graded_manual_blank": row["graded_manual_blank"] or 0,
        "ungraded_manual_blank": row["ungraded_manual_blank"] or 0,
      }

  def get_blank_distribution(self, session_id: int) -> Dict[int, Dict]:
    """
    Get blank detection distribution across all problems.

    Used by debug endpoints to see how many submissions were marked blank
    for each problem number.

    Args:
      session_id: Session primary key

    Returns:
      Dict mapping problem_number to dict with: total, blank, percentage
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        SELECT
          p.problem_number,
          COUNT(*) as total_submissions,
          SUM(CASE WHEN p.is_blank = 1 THEN 1 ELSE 0 END) as blank_count,
          CAST(SUM(CASE WHEN p.is_blank = 1 THEN 1 ELSE 0 END) AS FLOAT) / COUNT(*) * 100 as blank_percentage
        FROM problems p
        JOIN submissions s ON p.submission_id = s.id
        WHERE s.session_id = ?
        GROUP BY p.problem_number
        ORDER BY p.problem_number
      """, (session_id,))

      distribution = {}
      for row in cursor.fetchall():
        distribution[row["problem_number"]] = {
          "total": row["total_submissions"],
          "blank": row["blank_count"] or 0,
          "percentage": row["blank_percentage"] or 0.0
        }

      return distribution

  def get_problems_with_submission_data(self, session_id: int, problem_number: int) -> List[Dict]:
    """
    Get all problems for a specific problem number with submission data.

    Used by debug endpoints for detailed analysis with submission info.

    Args:
      session_id: Session primary key
      problem_number: Problem number

    Returns:
      List of dicts with problem and submission data
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        SELECT
          p.id as problem_id,
          p.submission_id,
          p.problem_number,
          p.region_coords,
          p.is_blank,
          p.blank_confidence,
          p.blank_method,
          p.blank_reasoning,
          p.score,
          p.feedback,
          p.graded,
          s.exam_pdf_data,
          s.student_name,
          s.display_name
        FROM problems p
        JOIN submissions s ON p.submission_id = s.id
        WHERE s.session_id = ? AND p.problem_number = ?
        ORDER BY p.id
      """, (session_id, problem_number))

      results = []
      for row in cursor.fetchall():
        results.append({
          "problem_id": row["problem_id"],
          "submission_id": row["submission_id"],
          "problem_number": row["problem_number"],
          "region_coords": row["region_coords"],
          "is_blank": row["is_blank"],
          "blank_confidence": row["blank_confidence"],
          "blank_method": row["blank_method"],
          "blank_reasoning": row["blank_reasoning"],
          "score": row["score"],
          "feedback": row["feedback"],
          "graded": row["graded"],
          "exam_pdf_data": row["exam_pdf_data"],
          "student_name": row["student_name"],
          "display_name": row["display_name"]
        })

      return results

  def clear_blank_flags_for_session(self, session_id: int) -> int:
    """
    Clear all is_blank flags for ungraded problems in a session.

    Used by debug endpoints for testing blank detection from scratch.

    Args:
      session_id: Session primary key

    Returns:
      Number of problems updated
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        UPDATE problems
        SET is_blank = 0,
            blank_confidence = NULL,
            blank_method = NULL,
            blank_reasoning = NULL
        WHERE submission_id IN (
          SELECT id FROM submissions WHERE session_id = ?
        ) AND graded = 0
      """, (session_id,))

      return cursor.rowcount

  def get_grading_examples(self, session_id: int, problem_number: int, limit: int = 3) -> List[Dict]:
    """
    Get graded problems for few-shot learning examples.

    Returns random sample of graded, non-blank problems with feedback.
    Used by AI grading service.

    Args:
      session_id: Session primary key
      problem_number: Problem number
      limit: Maximum number of examples

    Returns:
      List of dicts with problem fields
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        SELECT p.id, p.region_coords, p.submission_id, p.score, p.feedback
        FROM problems p
        WHERE p.session_id = ? AND p.problem_number = ? AND p.graded = 1
              AND p.is_blank = 0 AND p.feedback IS NOT NULL AND p.feedback != ''
        ORDER BY RANDOM()
        LIMIT ?
      """, (session_id, problem_number, limit))

      results = []
      for row in cursor.fetchall():
        results.append({
          "id": row["id"],
          "region_coords": row["region_coords"],
          "submission_id": row["submission_id"],
          "score": row["score"],
          "feedback": row["feedback"]
        })

      return results

  def get_ungraded_for_problem_number(self, session_id: int, problem_number: int) -> List[Dict]:
    """
    Get all ungraded problems for a specific problem number.

    Used by AI autograding service.

    Args:
      session_id: Session primary key
      problem_number: Problem number

    Returns:
      List of dicts with problem fields (id, region_coords, submission_id,
      is_blank from AI handwriting analysis)
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        SELECT id, region_coords, submission_id, transcription_is_blank,
               qr_encrypted_data, max_points
        FROM problems
        WHERE session_id = ? AND problem_number = ? AND graded = 0
        ORDER BY id
      """, (session_id, problem_number))

      results = []
      for row in cursor.fetchall():
        results.append({
          "id": row["id"],
          "region_coords": row["region_coords"],
          "submission_id": row["submission_id"],
          # Only the AI handwriting judgment counts as blank for ungraded
          # work; the import-time heuristic flag is ignored.
          "is_blank": row["transcription_is_blank"] == 1,
          "qr_encrypted_data": row["qr_encrypted_data"],
          "max_points": row["max_points"]
        })

      return results

  def update_ai_grade(self, problem_id: int, score: float, feedback: str) -> None:
    """
    Update problem with AI-suggested grade.

    Sets score and feedback but leaves graded=0 for instructor review.
    Used by AI autograding service.

    Args:
      problem_id: Problem primary key
      score: Suggested score
      feedback: AI-generated feedback
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        UPDATE problems
        SET score = ?, feedback = ?, graded = 0
        WHERE id = ?
      """, (score, feedback, problem_id))

  def update_ai_blank(self, problem_id: int, feedback: str) -> None:
    """
    Mark a problem as blank based on AI detection but keep it ungraded.

    Args:
      problem_id: Problem primary key
      feedback: Feedback addressed to the student
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        UPDATE problems
        SET score = 0,
            feedback = ?,
            graded = 0,
            is_blank = 1,
            blank_method = 'ai',
            blank_reasoning = 'Marked blank by AI autograder'
        WHERE id = ?
      """, (feedback, problem_id))

  def accept_ai_blank(self, problem_id: int, feedback: Optional[str] = None) -> None:
    """
    Accept an AI-detected blank as a graded result.

    Sets score to 0, graded to 1, is_blank to 1, and records AI blank method.

    Args:
      problem_id: Problem primary key
      feedback: Feedback addressed to the student
    """
    with self._get_connection() as conn:
      cursor = conn.cursor()
      cursor.execute("""
        UPDATE problems
        SET score = 0,
            feedback = ?,
            graded = 1,
            graded_at = CURRENT_TIMESTAMP,
            is_blank = 1,
            blank_method = 'ai',
            blank_reasoning = 'Accepted as blank by AI autograder'
        WHERE id = ?
      """, (feedback, problem_id))
