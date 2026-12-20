"""
DTOs for exam processing operations.

These represent the output of ExamProcessor.process_exams() before
the data is persisted to the database.
"""
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator
from typing import List, Optional


class ProblemDTO(BaseModel):
  """
  A problem extracted from an exam PDF.

  This represents a problem BEFORE it's saved to the database.
  After processing, it will be converted to a domain.Problem and saved.
  """
  problem_number: int = Field(..., description="Problem number (1, 2, 3, etc.)")
  image_base64: str = Field(..., description="Base64 encoded PNG image")
  region_coords: dict = Field(..., description="PDF region coordinates")

  # Blank detection fields
  is_blank: bool = Field(default=False, description="Whether problem appears blank")
  blank_confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Confidence score 0-1")
  blank_method: Optional[str] = Field(default=None, description="Detection method used")
  blank_reasoning: Optional[str] = Field(default=None, description="Explanation of blank detection")

  # Max points (may be extracted from QR code or set manually)
  max_points: Optional[float] = Field(default=None, description="Maximum points for this problem")

  # QR code data (for answer regeneration)
  qr_encrypted_data: Optional[str] = Field(default=None, description="Encrypted QR code data for answer regeneration")
  transcription: Optional[str] = None
  transcription_model: Optional[str] = None
  transcription_is_blank: Optional[bool] = None
  transcription_is_relevant: Optional[bool] = None

  # Validation
  @field_validator('blank_confidence')
  @classmethod
  def validate_blank_confidence(cls, v: float, info: ValidationInfo) -> float:
    """Ensure blank problems have reasonable confidence"""
    if info.data.get('is_blank') and v < 0.5:
      # Allow it but could warn
      pass
    return v

  # Helper methods for cross-submission processing
  model_config = ConfigDict(
    # Allow mutation for in-place modifications during processing
    validate_assignment=True,
    # Keep dict keys when dumping to JSON
    use_enum_values=True,
    # Allow arbitrary types (for caching PIL Images if needed)
    arbitrary_types_allowed=True
  )


class SubmissionDTO(BaseModel):
  """
  A submission extracted from an exam PDF.

  This represents a submission BEFORE it's saved to the database.
  After user confirmation, it will be converted to a domain.Submission and saved.
  """
  document_id: int = Field(..., description="Unique document identifier")
  approximate_name: str = Field(..., description="Extracted student name (may be approximate)")
  name_image_data: str = Field(..., description="Base64 image of name region")

  # Student matching (initially None, filled after user confirmation)
  student_name: Optional[str] = Field(default=None, description="Confirmed student name")
  canvas_user_id: Optional[int] = Field(default=None, description="Confirmed Canvas user ID")
  suggested_canvas_user_id: Optional[int] = Field(default=None, description="AI-suggested Canvas user ID")

  # Problem shuffling (for randomized exams)
  page_mappings: List[int] = Field(default_factory=list, description="Page ordering for shuffled problems")

  # Problems in this submission
  problems: List[ProblemDTO] = Field(..., description="List of problems in this submission")

  # PDF data
  pdf_data: Optional[str] = Field(default=None, description="Base64 encoded original PDF")

  # File tracking
  file_hash: Optional[str] = Field(default=None, description="SHA256 hash for duplicate detection")
  original_filename: str = Field(..., description="Original uploaded filename")

  # Helper methods
  def is_matched(self) -> bool:
    """Check if submission has been matched to a student"""
    return self.canvas_user_id is not None

  model_config = ConfigDict(
    # Allow mutation for in-place modifications during processing
    validate_assignment=True,
    use_enum_values=True
  )
