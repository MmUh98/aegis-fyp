import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.schemas.explanation import ExplanationResponse
from app.services.uploads import stage_upload
from spike_c import evaluator
from spike_c.analysis_slots import AnalysisBusyError, analysis_slot
from spike_c.explain import ExplanationError, explain_media

router = APIRouter(tags=["Explainability"])
logger = logging.getLogger(__name__)


@router.post("/api/v1/explain", response_model=ExplanationResponse)
def explain_endpoint(file: UploadFile = File(...)) -> ExplanationResponse:
    try:
        with stage_upload(file) as upload:
            if evaluator._model is None:
                raise HTTPException(status_code=503, detail="Visual detector is unavailable.")
            try:
                with analysis_slot(timeout=30):
                    explanation = explain_media(str(upload.path), upload.extension)
            except AnalysisBusyError as error:
                raise HTTPException(
                    status_code=503, detail="Server busy, try again shortly."
                ) from error
            except ExplanationError as error:
                raise HTTPException(
                    status_code=500, detail="Visual explanation failed."
                ) from error
            return ExplanationResponse.model_validate(explanation)
    except HTTPException:
        raise
    except Exception as error:
        logger.exception("Explain endpoint failed")
        raise HTTPException(status_code=500, detail="Visual explanation failed.") from error
