"""Stage timing for upload pipelines."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from grading_web_ui.web_api.services import stage_timing


@pytest.fixture(autouse=True)
def _clean():
  stage_timing.clear()
  yield
  stage_timing.clear()


def test_stages_sum_busy_time_across_threads_and_report_wall_time():
  run_id = stage_timing.start_run("split", 7, exams=2)

  def work(_):
    with stage_timing.use_run(run_id):
      with stage_timing.stage("model call"):
        time.sleep(0.05)

  with stage_timing.stage("phase", wall=True):
    with ThreadPoolExecutor(max_workers=4) as pool:
      list(pool.map(work, range(4)))
  stage_timing.finish_run(run_id)

  run = stage_timing.snapshot(session_id=7)[0]
  stages = {s["stage"]: s for s in run["stages"]}
  assert run["running"] is False and run["details"] == {"exams": 2}
  assert stages["model call"]["count"] == 4
  # Four overlapping 50 ms calls: ~200 ms busy inside a ~50 ms phase.
  assert stages["model call"]["busy_seconds"] >= 0.19
  assert stages["phase"]["wall_seconds"] < stages["model call"]["busy_seconds"]
  assert stages["model call"]["wall_seconds"] is None


def test_stage_is_a_noop_without_a_run_and_runs_are_bounded():
  with stage_timing.stage("orphan"):
    pass
  assert stage_timing.snapshot() == []

  for index in range(25):
    stage_timing.start_run("alignment", index)
  assert len(stage_timing.snapshot(limit=100)) == 20
  assert stage_timing.snapshot(session_id=0) == []  # evicted oldest


def test_composite_build_reports_per_page_stages(tmp_path):
  import fitz
  from grading_web_ui.web_api.services.manual_alignment import ManualAlignmentService

  files = []
  for index in range(3):
    doc = fitz.open()
    for _ in range(2):
      doc.new_page().insert_text((72, 72), f"exam {index}")
    path = tmp_path / f"exam{index}.pdf"
    doc.save(path)
    files.append(path)

  run_id = stage_timing.start_run("alignment", 3)
  ManualAlignmentService().create_composite_images(files, timing_run=run_id)
  stage_timing.finish_run(run_id)

  stages = {s["stage"]: s for s in stage_timing.snapshot(session_id=3)[0]["stages"]}
  assert stages["alignment: composite page (per page)"]["count"] == 2
  assert stages["alignment: composite page render+blend"]["count"] == 2
  assert stages["alignment: composite page PNG encode"]["count"] == 2
