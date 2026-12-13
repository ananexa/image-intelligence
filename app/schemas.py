from pydantic import BaseModel, Field


class Detection(BaseModel):
    """Schema for detected objects."""

    label: str

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    bbox: list[float] = Field(
        min_length=4,
        max_length=4,
    )


class OCRResult(BaseModel):
    """Schema for extracted text."""

    text: str

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    bbox: list[tuple[float, float]] = Field(
        min_length=4,
        max_length=4,
    )


class Analysis(BaseModel):
    """Schema for image analysis results."""

    total_objects: int = Field(ge=0)

    object_counts: dict[str, int]

    extracted_text: str

    summary: str


class ImageResponse(BaseModel):
    """Complete API response schema."""

    filename: str

    width: int = Field(gt=0)

    height: int = Field(gt=0)

    processing_time_ms: float = Field(ge=0)

    detections: list[Detection]

    text: list[OCRResult]

    analysis: Analysis
