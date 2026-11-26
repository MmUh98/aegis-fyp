from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.routers import explain, register, report
from spike_c import audio_evaluator
from spike_c.device import log_device_banner
from spike_c.evaluator import evaluate_multimodal_deepfake, load_detector
from app.services.c2pa_service import verify_c2pa_file
from app.services.chain_client import lookup_on_chain_by_manifest, lookup_on_chain_by_phash
from app.services.decide import DecisionResult
from app.services.fingerprint import compute_phash, hamming_distance
from app.services.uploads import stage_upload
from app.services.verification import run_verification

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    log_device_banner()
    load_detector()
    try:
        audio_evaluator.load_audio_detector()
        logger.info("Aegis detectors ready: visual=enabled audio=enabled")
    except Exception:
        logger.exception("Audio detector unavailable; continuing with audio disabled")
    yield


app = FastAPI(title="Aegis Media Provenance API", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin
        for origin in os.getenv(
            "AEGIS_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if origin
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition", "X-Aegis-Report-Id"],
)
app.include_router(register.router)
app.include_router(explain.router)
app.include_router(report.router)


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "Aegis Media Provenance API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/verify", response_model=DecisionResult)
def verify_media(file: UploadFile = File(...)) -> DecisionResult:
    with stage_upload(file) as upload:
        return run_verification(
            str(upload.path),
            upload.extension,
            compute_phash_fn=compute_phash,
            verify_c2pa_fn=verify_c2pa_file,
            lookup_manifest_fn=lookup_on_chain_by_manifest,
            lookup_phash_fn=lookup_on_chain_by_phash,
            hamming_distance_fn=hamming_distance,
            evaluate_fn=evaluate_multimodal_deepfake,
        )
