"""
Pydantic models for request/response validation.
"""
from datetime import datetime
from typing import Optional, List, Union
from pydantic import BaseModel, ConfigDict, Field
from enum import Enum


class SessionStatus(str, Enum):
  """Session status states"""
  PREPROCESSING = "preprocessing"
  AWAITING_ALIGNMENT = "awaiting_alignment"
  NAME_MATCHING_NEEDED = "name_matching_needed"
  READY = "ready"
  GRADING = "grading"
  FINALIZING = "finalizing"
  FINALIZED = "finalized"
  COMPLETE = "complete"
  ERROR = "error"


class SessionCreate(BaseModel):
  """Request model for creating a new grading session"""
  course_id: int
  assignment_id: int
  assignment_name: str
  course_name: Optional[str] = None
  session_name: Optional[str] = None
  canvas_points: Optional[float] = None
  use_prod_canvas: bool = False
  use_mock_roster: bool = False
  use_ai_name_extraction: bool = True
  qr_scan_enabled: bool = False
  qr_scan_max_dpi: int = 300
  llm_blank_detection_enabled: bool = False


class SessionResponse(BaseModel):
  """Response model for session details"""
  id: int
  assignment_id: int
  assignment_name: str
  course_id: int
  course_name: Optional[str]
  session_name: Optional[str] = None
  status: SessionStatus
  created_at: datetime
  updated_at: datetime
  canvas_points: Optional[float]
  total_exams: int = 0
  processed_exams: int = 0
  matched_exams: int = 0
  processing_message: Optional[str] = None
  mock_roster: bool = False
  ai_name_extraction: bool = True
  qr_scan_enabled: bool = False
  qr_scan_max_dpi: int = 300
  llm_blank_detection_enabled: bool = False

  model_config = ConfigDict(from_attributes=True)


class SessionStatusUpdate(BaseModel):
  """Real-time status update for SSE"""
  session_id: int
  status: SessionStatus
  progress: Optional[float] = Field(None, ge=0.0, le=1.0)
  message: Optional[str] = None
  current_step: Optional[str] = None


class SessionStatusChange(BaseModel):
  """Simple status change for PATCH endpoint (no session_id needed)"""
  status: SessionStatus


class SessionCloneRequest(BaseModel):
  """Request model for cloning a grading session"""
  new_name: str
  clear_scores: bool = False
  clear_default_feedback: bool = False
  clear_ai_grading_notes: bool = False


class SessionCompareExportRequest(BaseModel):
  """Request model for comparing sessions"""
  session_ids: List[int]


class SubmissionResponse(BaseModel):
  """Response model for submission details"""
  id: int
  session_id: int
  document_id: int
  approximate_name: Optional[str]
  name_image_data: Optional[str]
  student_name: Optional[str]
  display_name: Optional[str]
  canvas_user_id: Optional[int]
  suggested_canvas_user_id: Optional[int] = None
  total_score: Optional[float]
  graded_at: Optional[datetime]

  model_config = ConfigDict(from_attributes=True)


class NameMatchRequest(BaseModel):
  """Request model for manual name matching"""
  submission_id: int
  canvas_user_id: int


class NameUnmatchRequest(BaseModel):
  """Request model for clearing a confirmed or suggested name match."""
  submission_id: int
  dismiss_suggestion: bool = False


class ProblemResponse(BaseModel):
  """Response model for problem data"""
  id: int
  problem_number: int
  submission_id: int
  image_data: str  # Base64 encoded PNG
  score: Optional[float]
  feedback: Optional[str]
  response_specific_feedback: Optional[str] = None
  graded: bool
  max_points: Optional[float] = None

  # Metadata for grading context
  current_index: int
  total_count: int
  ungraded_blank: int = 0
  ungraded_nonblank: int = 0
  ungraded_heuristic_blank: int = 0
  ungraded_ai_blank: int = 0
  ungraded_likely_nonblank: Optional[int] = None

  # Blank detection metadata
  is_blank: bool = False
  blank_confidence: float = 0.0
  blank_method: Optional[str] = None
  blank_reasoning: Optional[str] = None

  # AI grading metadata
  ai_reasoning: Optional[str] = None

  # Structured handwriting-analysis metadata. These are kept separate from
  # is_blank, which is the import/manual/AI grading blank flag.
  transcription_is_blank: Optional[bool] = None
  transcription_is_effectively_blank: Optional[bool] = None
  transcription_is_relevant: Optional[bool] = None
  transcription_model: Optional[str] = None

  # QR code availability flag (for "Show Answer" button)
  has_qr_data: bool = False

  # Subjective triage metadata
  grading_mode: str = "calculation"
  subjective_triaged: bool = False
  subjective_bucket_id: Optional[str] = None
  subjective_notes: Optional[str] = None
  subjective_triaged_count: int = 0
  subjective_untriaged_count: int = 0

  model_config = ConfigDict(from_attributes=True)


class GradeSubmission(BaseModel):
  """Request model for submitting a grade

    Score can be:
    - A numeric value (float) for normal grading
    - A dash string ("-") to mark as blank (sets score to 0 and is_blank flag)
    """
  score: Union[float, str]  # Accept float or "-" for blank
  feedback: Optional[str] = None


class ManualQRCodeSubmission(BaseModel):
  """Request model for manually pasting decoded QR payload JSON."""
  payload_text: str = Field(..., min_length=2, max_length=20000)


class SubjectiveBucket(BaseModel):
  """Subjective grading bucket configuration."""
  id: str = Field(..., min_length=1, max_length=80)
  label: str = Field(..., min_length=1, max_length=120)
  color: Optional[str] = Field(None, max_length=32)


class SubjectiveSettingsUpdate(BaseModel):
  """Update subjective grading mode/settings for a problem number."""
  problem_number: int
  grading_mode: str = Field(..., pattern="^(calculation|subjective|tag)$")
  buckets: List[SubjectiveBucket] = []


class SubjectiveTriageSubmission(BaseModel):
  """Assign one response to a subjective bucket or tag signature."""
  bucket_id: Optional[str] = Field(None, min_length=1, max_length=80)
  tag_ids: List[str] = Field(default_factory=list)
  notes: Optional[str] = Field(None, max_length=4000)


class SubjectiveBucketFinalizeScore(BaseModel):
  """Score assignment for one subjective bucket."""
  bucket_id: str = Field(..., min_length=1, max_length=80)
  score: Union[float, str]
  feedback: Optional[str] = Field(None, max_length=4000)


class SubjectiveFinalizeRequest(BaseModel):
  """Finalize subjective triage for a problem number into numeric scores."""
  problem_number: int
  bucket_scores: List[SubjectiveBucketFinalizeScore] = []


class SubjectiveReopenRequest(BaseModel):
  """Reopen a previously finalized subjective problem."""
  problem_number: int


class ProblemStatsResponse(BaseModel):
  """Response model for problem statistics"""
  problem_number: int
  avg_score: Optional[float]
  min_score: Optional[float]
  max_score: Optional[float]
  median_score: Optional[float]
  stddev_score: Optional[float]
  mean_normalized: Optional[float]  # Mean normalized to max_points (0-1 scale)
  stddev_normalized: Optional[
    float]  # Stddev normalized to max_points (0-1 scale)
  pct_blank: Optional[float]  # Percentage of submissions marked as blank
  num_blank: int = 0  # Number of graded submissions marked as blank
  num_blank_ungraded: int = 0  # Number of ungraded submissions marked as blank
  # Ungraded responses predicted blank (AI judgment, else heuristic flag)
  num_predicted_blank_remaining: int = 0
  num_ai_blank: int = 0
  num_ai_analyzed: int = 0
  num_ai_blank_remaining: int = 0
  num_ai_analyzed_remaining: int = 0
  pct_ai_blank: Optional[float] = None
  pct_ai_blank_remaining: Optional[float] = None
  num_graded: int
  num_total: int
  max_points: Optional[float]

  model_config = ConfigDict(from_attributes=True)


class SessionStatsResponse(BaseModel):
  """Response model for overall session statistics"""
  session_id: int
  total_submissions: int
  total_problems: int
  problems_graded: int
  problems_remaining: int
  progress_percentage: float
  problem_stats: List[ProblemStatsResponse]
  num_ai_blank: int = 0
  num_ai_analyzed: int = 0
  num_ai_blank_remaining: int = 0
  num_ai_analyzed_remaining: int = 0
  pct_ai_blank: Optional[float] = None
  pct_ai_blank_remaining: Optional[float] = None

  model_config = ConfigDict(from_attributes=True)


class UploadResponse(BaseModel):
  """Response model for file upload"""
  session_id: int
  files_uploaded: int
  status: str
  message: str
  composites: Optional[dict] = None  # page_num -> base64 image
  page_dimensions: Optional[dict] = None  # page_num -> {width, height}
  num_exams: Optional[int] = None
  auto_processed: Optional[bool] = None
  suggested_split_points: Optional[dict] = None  # page_num -> list of y positions


# Authentication Models

class LoginRequest(BaseModel):
  """Request model for user login"""
  username: str
  password: str


class LoginResponse(BaseModel):
  """Response model for login"""
  success: bool
  user: Optional[dict] = None
  message: str


class CreateUserRequest(BaseModel):
  """Request model for creating a new user"""
  username: str = Field(..., min_length=3, max_length=50)
  email: Optional[str] = Field(None, pattern=r'^[\w\.-]+@[\w\.-]+\.\w+$')
  password: str = Field(..., min_length=8)
  full_name: Optional[str] = None
  role: str = Field(..., pattern='^(instructor|ta)$')


class UserResponse(BaseModel):
  """Response model for user details"""
  id: int
  username: str
  email: Optional[str]
  full_name: Optional[str]
  role: str
  is_active: bool
  created_at: datetime

  model_config = ConfigDict(from_attributes=True)


class AssignUserRequest(BaseModel):
  """Request model for assigning TA to session"""
  user_id: int


class AssignmentResponse(BaseModel):
  """Response model for session assignment"""
  session_id: int
  user_id: int
  username: str
  full_name: Optional[str]
  assigned_at: str


class ChangePasswordRequest(BaseModel):
  """Request model for changing password"""
  current_password: str = Field(..., min_length=1)
  new_password: str = Field(..., min_length=8)
