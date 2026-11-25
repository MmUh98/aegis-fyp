from __future__ import annotations

import base64
from contextlib import contextmanager, nullcontext
from datetime import datetime
from io import BytesIO
import re

from fastapi.testclient import TestClient
from PIL import Image
import pytest

pypdf = pytest.importorskip("pypdf")

from app.main import app
from app.services.decide import C2PAStatus, DecisionResult, Verdict
from app.services.report import DISCLAIMER, build_report_pdf
from spike_c.analysis_slots import AnalysisBusyError


def _encoded_image(fmt: str) -> str:
    buffer = BytesIO()
    Image.new("RGB", (32, 32), (100, 120, 140)).save(buffer, format=fmt)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _explanation(timestamp=None):
    return {
        "method": "Grad-CAM (ViT token-grid variant, last encoder layer)",
        "target": "synthetic-score logit",
        "grid": 14,
        "model_label": "SigLIP-2",
        "caveat": "Highlights evidence; not proof of manipulation location.",
        "items": [{
            "frame_index": 0 if timestamp is not None else None,
            "timestamp": timestamp,
            "score": 0.81,
            "crop_kind": "center",
            "raw_peak": 0.7,
            "no_positive_evidence": False,
            "crop_jpeg_b64": _encoded_image("JPEG"),
            "heatmap_png_b64": _encoded_image("PNG"),
            "overlay_jpeg_b64": _encoded_image("JPEG"),
        }],
    }


def _report(*, media_type="image", verdict="LIKELY_FAKE", diagnosis=None, visual=None, audio=None, c2pa="ABSENT"):
    return {
        "report_id": "AEGIS-20261125-0123abcd",
        "generated_at": "2026-11-25 12:00:00",
        "app_version": "2.0.0",
        "file": {
            "display_name": "sample-media.jpg" if media_type == "image" else "sample-video.mp4",
            "media_type": media_type,
            "size": 1234,
            "duration_seconds": 9.5 if media_type == "video" else None,
            "sha256": "a" * 64,
        },
        "result": {
            "verdict": verdict,
            "diagnosis": diagnosis,
            "reason": "Server computed reasoning.",
            "c2pa_status": c2pa,
            "on_chain_match": c2pa == "VALID",
            "registry_status": "MATCH" if c2pa == "VALID" else "NOT_FOUND",
            "media_type": media_type,
            "visual": visual or {"status": "error", "score": None},
            "audio": audio or ({"status": "not_applicable"} if media_type == "image" else {"status": "no_audio_track"}),
            "triggered_by": [],
        },
        "evidence": {
            "manifest_hash": "b" * 64 if c2pa == "VALID" else None,
            "phash": "abcdef0123456789",
            "registry_record": {
                "creator_address": "0x" + "1" * 40,
                "falcon_key_hash": "c" * 64,
                "manifest_hash": "b" * 64,
                "phash_hex": "abcdef0123456789",
                "timestamp": 1795600000,
            } if c2pa == "VALID" else None,
            "contract_address": "0x" + "2" * 40 if c2pa == "VALID" else None,
        },
        "methodology": {
            "vision": {
                "model_id": "google/siglip2-base-patch16-224",
                "revision": None,
                "thresholds": {"frame": 0.9545, "video": 0.6676},
                "metrics": {
                    "test_frame": {"n": 4640, "auc": 0.9021},
                    "test_video": {"n": 290, "auc": 0.9258},
                },
            },
            "audio": {
                "model_id": "Hemgg/Deepfake-audio-detection",
                "model_revision": "a" * 40,
            },
        },
    }


def _read_pdf(report, explanation=None):
    pdf = build_report_pdf(report, explanation)
    reader = pypdf.PdfReader(BytesIO(pdf))
    text = " ".join(page.extract_text() or "" for page in reader.pages)
    return pdf, reader, re.sub(r"\s+", " ", text)


@pytest.mark.parametrize(
    ("report", "explanation"),
    [
        (_report(verdict="VERIFIED_AUTHENTIC", c2pa="VALID"), None),
        (_report(visual={"status": "ran", "score": 0.8, "threshold_used": 0.7}), _explanation()),
        (_report(media_type="video", visual={"status": "ran", "score": 0.8, "threshold_used": 0.667, "frame_scores": [0.2, 0.9]},
                 audio={"status": "ran", "score": 0.7, "threshold_used": 0.5, "uncertain_margin": 0.15,
                        "calibration_status": "none", "model_label": "Wav2Vec2", "windows": [{"start": 0, "end": 4, "score": 0.8}],
                        "chunks_analyzed": 1, "windows_skipped_silent": 1}), _explanation(3.0)),
        (_report(media_type="video", visual={"status": "ran", "score": 0.4, "threshold_used": 0.667},
                 audio={"status": "no_audio_track"}), _explanation()),
        (_report(verdict="INCONCLUSIVE", visual={"status": "error", "score": None}), None),
    ],
)
def test_pdf_builder_covers_image_video_and_detector_states(report, explanation):
    pdf, reader, text = _read_pdf(report, explanation)

    assert pdf.startswith(b"%PDF")
    assert len(reader.pages) >= 1
    assert len(pdf) < 3 * 1024 * 1024
    assert report["report_id"] in text
    assert report["file"]["sha256"] in text
    assert report["result"]["verdict"] in text
    assert " ".join(DISCLAIMER.split()) in text
    assert "Methodology and limitations" in text


@pytest.mark.parametrize(
    ("diagnosis", "verdict"),
    [
        ("Authentic", "LIKELY_REAL"),
        ("Audio Substitution", "LIKELY_FAKE"),
        ("AI Visual", "LIKELY_FAKE"),
        ("Full Deepfake", "LIKELY_FAKE"),
    ],
)
def test_pdf_contains_each_diagnosis_and_uncertain_verdicts(diagnosis, verdict):
    for selected_verdict in (verdict, "UNCERTAIN", "INCONCLUSIVE"):
        report = _report(verdict=selected_verdict, diagnosis=diagnosis)
        _, _, text = _read_pdf(report)
        assert diagnosis in text
        assert selected_verdict in text


def test_pdf_sanitizes_hostile_dynamic_strings():
    report = _report()
    report["file"]["display_name"] = '<b>evil</b>&🙂' + "x" * 10000
    report["result"]["reason"] = '<b>bold</b></para>&🙂' + "x" * 10000
    report["result"]["diagnosis"] = '</para><img src="bad"/> &🙂'

    pdf, reader, text = _read_pdf(report, _explanation())

    assert pdf.startswith(b"%PDF")
    assert len(reader.pages) >= 1
    assert "evil" in text
    assert "x" * 10000 not in text
    assert "Methodology and limitations" in text


def test_report_endpoint_returns_pdf_headers_and_ignores_client_filename(tmp_path, monkeypatch):
    from app.routers import report as report_router
    from app.services import uploads

    monkeypatch.setattr(uploads, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(report_router, "run_verification", lambda *_args, **_kwargs: DecisionResult(
        verdict=Verdict.INCONCLUSIVE,
        confidence_score=None,
        reason="test result",
        c2pa_status=C2PAStatus.ABSENT,
        on_chain_match=False,
        registry_status="NOT_FOUND",
        visual={"status": "error", "score": None},
        audio={"status": "not_applicable"},
        media_type="image",
    ))
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post(
        "/api/v1/report",
        files={"file": ("malicious <filename>.jpg", b"sample bytes", "image/jpeg")},
    )

    assert response.status_code == 200
    assert response.content.startswith(b"%PDF")
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["cache-control"] == "no-store"
    assert re.fullmatch(r'attachment; filename="aegis-report-[0-9a-f]{12}\.pdf"', response.headers["content-disposition"])
    assert re.fullmatch(r"AEGIS-\d{8}-[0-9a-f]{8}", response.headers["x-aegis-report-id"])
    assert "malicious" not in response.headers["content-disposition"]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("endpoint", "filename", "content_type", "payload", "expected"),
    [
        ("/api/v1/report", "bad.txt", "text/plain", b"x", 400),
        ("/api/v1/report", "bad.jpg", "text/plain", b"x", 415),
        ("/api/v1/report", "large.mp4", "video/mp4", 50 * 1024 * 1024 + 1, 413),
    ],
)
def test_report_upload_validation_and_cleanup(tmp_path, monkeypatch, endpoint, filename, content_type, payload, expected):
    from app.services import uploads

    monkeypatch.setattr(uploads, "UPLOAD_DIR", tmp_path)
    content = b"x" * payload if isinstance(payload, int) else payload
    response = TestClient(app, raise_server_exceptions=False).post(
        endpoint, files={"file": (filename, content, content_type)}
    )
    assert response.status_code == expected
    assert list(tmp_path.iterdir()) == []


def test_report_busy_and_failure_are_client_safe(tmp_path, monkeypatch):
    from app.routers import report as report_router
    from app.services import uploads

    monkeypatch.setattr(uploads, "UPLOAD_DIR", tmp_path)

    @contextmanager
    def busy(*, timeout):
        raise AnalysisBusyError()
        yield

    monkeypatch.setattr(report_router, "analysis_slot", busy)
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post("/api/v1/report", files={"file": ("a.jpg", b"data", "image/jpeg")})
    assert response.status_code == 503
    assert response.json()["detail"] == "Server busy, try again shortly."

    monkeypatch.setattr(report_router, "analysis_slot", lambda **_kwargs: nullcontext())
    monkeypatch.setattr(report_router, "run_verification", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("private path")))
    response = client.post("/api/v1/report", files={"file": ("a.jpg", b"data", "image/jpeg")})
    assert response.status_code == 500
    assert response.json()["detail"] == "Report generation failed."
    assert "private path" not in response.text
    assert list(tmp_path.iterdir()) == []
