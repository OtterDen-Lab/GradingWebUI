"""In-process stage timing for long upload pipelines.

Answers "what is actually slow?" for alignment preparation and exam splitting
without a database round trip per event. Work runs on thread pools, so each
stage records summed *busy* time across threads (plus count and max), and
top-level phases also record *wall* time. A stage whose busy time is close to
its phase's wall time (divided by its worker count) is what sets the pace.

Runs are kept in memory (most recent first, bounded) and served by
GET /api/uploads/timings. Timing must never break the pipeline: every entry
point swallows its own errors.
"""
import contextlib
import contextvars
import threading
import time
from collections import OrderedDict
from typing import Dict, Iterator, List, Optional

_MAX_RUNS = 20
_lock = threading.Lock()
_runs: "OrderedDict[str, Dict]" = OrderedDict()
_current_run: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
  "stage_timing_run", default=None)


def start_run(kind: str, session_id: int, **details) -> str:
  """Begin a run and make it current for this thread/context."""
  run_id = f"{kind}:{session_id}:{int(time.time() * 1000)}"
  with _lock:
    _runs[run_id] = {
      "run_id": run_id,
      "kind": kind,
      "session_id": session_id,
      "details": dict(details),
      "started_at": time.time(),
      "wall_started": time.perf_counter(),
      "wall_seconds": None,
      "stages": {},
    }
    while len(_runs) > _MAX_RUNS:
      _runs.popitem(last=False)
  _current_run.set(run_id)
  return run_id


def finish_run(run_id: Optional[str]) -> None:
  if not run_id:
    return
  with _lock:
    run = _runs.get(run_id)
    if run and run["wall_seconds"] is None:
      run["wall_seconds"] = time.perf_counter() - run["wall_started"]


def current_run() -> Optional[str]:
  return _current_run.get()


@contextlib.contextmanager
def use_run(run_id: Optional[str]) -> Iterator[None]:
  """Make run_id current inside worker threads (contextvars do not cross
  ThreadPoolExecutor boundaries on their own)."""
  token = _current_run.set(run_id)
  try:
    yield
  finally:
    _current_run.reset(token)


def record(stage: str, seconds: float, run_id: Optional[str] = None,
           wall: bool = False) -> None:
  run_id = run_id or _current_run.get()
  if not run_id:
    return
  try:
    with _lock:
      run = _runs.get(run_id)
      if run is None:
        return
      entry = run["stages"].setdefault(stage, {
        "count": 0, "busy_seconds": 0.0, "max_seconds": 0.0,
        "wall_seconds": None})
      entry["count"] += 1
      entry["busy_seconds"] += seconds
      entry["max_seconds"] = max(entry["max_seconds"], seconds)
      if wall:
        entry["wall_seconds"] = (entry["wall_seconds"] or 0.0) + seconds
  except Exception:
    pass


@contextlib.contextmanager
def stage(name: str, wall: bool = False) -> Iterator[None]:
  """Time a block under the current run (no-op when there is none)."""
  if _current_run.get() is None:
    yield
    return
  started = time.perf_counter()
  try:
    yield
  finally:
    record(name, time.perf_counter() - started, wall=wall)


def snapshot(session_id: Optional[int] = None, limit: int = 5) -> List[Dict]:
  """Recent runs, newest first, with stages sorted by busy time."""
  with _lock:
    runs = [dict(run, stages={k: dict(v) for k, v in run["stages"].items()})
            for run in reversed(_runs.values())
            if session_id is None or run["session_id"] == session_id]
  result = []
  now = time.perf_counter()
  for run in runs[:limit]:
    wall = run["wall_seconds"]
    running = wall is None
    if running:
      wall = now - run["wall_started"]
    stages = []
    for name, entry in run["stages"].items():
      stages.append({
        "stage": name,
        "count": entry["count"],
        "busy_seconds": round(entry["busy_seconds"], 3),
        "mean_seconds": round(entry["busy_seconds"] / entry["count"], 4),
        "max_seconds": round(entry["max_seconds"], 3),
        "wall_seconds": (round(entry["wall_seconds"], 3)
                         if entry["wall_seconds"] is not None else None),
        "busy_pct_of_run_wall": (round(100 * entry["busy_seconds"] / wall, 1)
                                 if wall else None),
      })
    stages.sort(key=lambda item: item["busy_seconds"], reverse=True)
    result.append({
      "run_id": run["run_id"],
      "kind": run["kind"],
      "session_id": run["session_id"],
      "details": run["details"],
      "started_at": run["started_at"],
      "running": running,
      "wall_seconds": round(wall, 3),
      "stages": stages,
    })
  return result


def clear() -> None:
  with _lock:
    _runs.clear()
