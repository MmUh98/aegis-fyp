from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
import os
import secrets

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response

from app.services.report import build_report_pdf
from app.services.uploads import stage_upload
from app.services.verification import run_verification
from spike_c import audio_evaluator, evaluator
from spike_c.analysis_slots import AnalysisBusyError, analysis_slot
from spike_c.explain import ExplanationError, explain_media

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Reports"])
APP_VERSION = "2.0.0"


def _read_json(path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        logger.exception("Could not read report methodology metadata from %s", path)
        return {}


@router.post("/api/v1/report")
def report_endpoint(file: UploadFile = File(...)) -> Response:
    try:
        with stage_upload(file) as upload:
            try:
                with analysis_slot(timeout=30):
                    evidence = {
                        "contract_address": os.getenv("AEGIS_REGISTRY_V2_ADDRESS"),
                    }
                    result = run_verification(
                        str(upload.path),
                        upload.extension,
                        evidence=evidence,
                    )
                    explanation = None
                    if (result.visual or {}).get("status") == "ran":
                        try:
                            explanation = explain_media(str(upload.path), upload.extension)
                        except ExplanationError:
                            logger.exception("Visual explanation unavailable while generating report")
                        except Exception:
                            logger.exception("Unexpected report explanation failure")

                    digest = hashlib.sha256()
                    with upload.path.open("rb") as source:
                        for chunk in iter(lambda: source.read(1024 * 1024), b""):
                            digest.update(chunk)
                    sha256 = digest.hexdigest()
                    generated = datetime.now(timezone.utc)
                    report_id = f"AEGIS-{generated:%Y%m%d}-{secrets.token_hex(4)}"
                    duration = result.media_duration_seconds
                    if upload.extension in evaluator.VIDEO_EXTS and duration is None:
                        try:
                            duration = evaluator.probe_media(str(upload.path)).duration
                        except Exception:
                            logger.exception("Could not determine report video duration")

                    report_data = {
                        "report_id": report_id,
                        "generated_at": generated.strftime("%Y-%m-%d %H:%M:%S"),
                        "app_version": APP_VERSION,
                        "file": {
                            "display_name": upload.filename,
                            "media_type": "video" if upload.extension in evaluator.VIDEO_EXTS else "image",
                            "size": upload.size,
                            "duration_seconds": duration,
                            "sha256": sha256,
                        },
                        "result": result.model_dump(mode="json"),
                        "evidence": evidence,
                        "methodology": {
                            "vision": _read_json(evaluator.META_PATH),
                            "audio": _read_json(audio_evaluator.META_PATH),
                        },
                    }
                    pdf = build_report_pdf(report_data, explanation)
            except AnalysisBusyError as error:
                raise HTTPException(
                    status_code=503, detail="Server busy, try again shortly."
                ) from error
            except HTTPException:
                raise
            except Exception as error:
                logger.exception("Report generation failed")
                raise HTTPException(status_code=500, detail="Report generation failed.") from error
    except HTTPException:
        raise
    except Exception as error:
        logger.exception("Report endpoint failed")
        raise HTTPException(status_code=500, detail="Report generation failed.") from error

    safe_filename = f"aegis-report-{sha256[:12]}.pdf"
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_filename}"',
            "X-Aegis-Report-Id": report_id,
            "Cache-Control": "no-store",
        },
    )
