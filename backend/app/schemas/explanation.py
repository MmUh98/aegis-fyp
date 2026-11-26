from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ExplanationItem(BaseModel):
    frame_index: Optional[int] = None
    timestamp: Optional[float] = None
    score: float = Field(ge=0.0, le=1.0)
    crop_kind: Literal["face", "center"]
    raw_peak: float = Field(ge=0.0)
    no_positive_evidence: bool
    crop_jpeg_b64: str
    heatmap_png_b64: str
    overlay_jpeg_b64: str


class ExplanationResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    method: str
    target: str
    grid: int = Field(gt=0)
    model_label: str
    caveat: str
    items: list[ExplanationItem]
