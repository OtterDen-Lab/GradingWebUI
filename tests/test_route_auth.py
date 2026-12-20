"""
Guard against API routes that are reachable without authentication.

Every /api route must depend (directly or transitively) on get_current_user,
which every auth dependency (require_instructor, require_session_access, ...)
builds on, unless it is explicitly listed in PUBLIC_ROUTES.
"""
from fastapi.routing import APIRoute

from grading_web_ui.web_api import auth
from grading_web_ui.web_api.main import app


PUBLIC_ROUTES = {
  ("POST", "/api/auth/login"),
  ("GET", "/api/health"),
  ("GET", "/api/version"),
}


def _dependency_calls(dependant):
  for dep in dependant.dependencies:
    yield dep.call
    yield from _dependency_calls(dep)


def _api_routes():
  for route in app.routes:
    if isinstance(route, APIRoute) and route.path.startswith("/api/"):
      for method in route.methods:
        yield method, route.path, route


def test_all_api_routes_require_auth():
  unprotected = []
  for method, path, route in _api_routes():
    if (method, path) in PUBLIC_ROUTES:
      continue
    calls = set(_dependency_calls(route.dependant))
    if auth.get_current_user not in calls:
      unprotected.append(f"{method} {path}")

  assert not unprotected, (
    "API routes without an auth dependency (add one, or list in "
    f"PUBLIC_ROUTES if intentionally public): {sorted(unprotected)}")


def test_public_route_allowlist_is_current():
  """Keep the allowlist from silently accumulating stale entries."""
  registered = {(method, path) for method, path, _ in _api_routes()}
  assert PUBLIC_ROUTES <= registered
