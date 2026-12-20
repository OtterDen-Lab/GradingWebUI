"""Endpoints for a user to manage their own Canvas API keys."""
from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from ..auth import get_current_user
from ..services.canvas_credentials import (
  CanvasCredentialsError,
  delete_credential,
  get_credential_status,
  save_credential,
  configured_canvas_url,
  verify_credential,
)

router = APIRouter()


class CanvasCredentialRequest(BaseModel):
  environment: str = Field(pattern="^production$")
  api_key: str = Field(min_length=1, max_length=10000)


@router.get("")
async def get_canvas_credentials(current_user: dict = Depends(get_current_user)):
  return {"credentials": get_credential_status(current_user["user_id"]),
          "canvas_url": configured_canvas_url()}


@router.post("/verify")
async def verify_canvas_credentials(current_user: dict = Depends(get_current_user)):
  """Test the logged-in user's saved key against Canvas on explicit request.

  The outcome is cached on the credential row, so normal page loads read the
  status from the database instead of calling Canvas.
  """
  result = await run_in_threadpool(verify_credential, current_user["user_id"])
  return {**result, "credentials": get_credential_status(current_user["user_id"])}


@router.put("")
async def put_canvas_credential(
  request: CanvasCredentialRequest,
  current_user: dict = Depends(get_current_user),
):
  try:
    save_credential(current_user["user_id"], request.environment, request.api_key)
  except CanvasCredentialsError as exc:
    raise HTTPException(status_code=503, detail=str(exc)) from exc
  verification = await run_in_threadpool(verify_credential, current_user["user_id"])
  return {"credentials": get_credential_status(current_user["user_id"]),
          "verification": verification}


@router.delete("/{environment}", status_code=204)
async def remove_canvas_credential(
  environment: str,
  current_user: dict = Depends(get_current_user),
):
  if environment != "production":
    raise HTTPException(status_code=400, detail="Only the current Canvas key can be removed.")
  try:
    delete_credential(current_user["user_id"], environment)
  except CanvasCredentialsError as exc:
    raise HTTPException(status_code=400, detail=str(exc)) from exc
  return Response(status_code=204)
