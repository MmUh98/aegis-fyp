from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from transformers import SiglipVisionConfig, SiglipVisionModel

from app.main import app
from spike_c.analysis_slots import AnalysisBusyError
from spike_c.explain import cam_from_inputs
from spike_c.models.siglip2_base.aegis_common import forward_backbone

BACKEND = Path(__file__).parents[1]
BUNDLE = BACKEND / "spike_c" / "models" / "siglip2_base"
SAMPLE = BACKEND / "spike_c" / "sample_data" / "test_face.png"


class TinyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = SiglipVisionModel(SiglipVisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=32,
            patch_size=8,
        ))
        self.classifier = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 1))
        self.eval()

    def forward(self, **inputs):
        pooled = forward_backbone(self.backbone, inputs)
        return self.classifier(pooled.float()).squeeze(-1)

    def forward_with_hidden(self, **inputs):
        embeddings = self.backbone.embeddings(inputs["pixel_values"])
        hidden = self.backbone.encoder(inputs_embeds=embeddings).last_hidden_state
        pooled = self.backbone.head(self.backbone.post_layernorm(hidden))
        return self.classifier(pooled.float()).squeeze(-1), hidden


def _inputs():
    torch.manual_seed(17)
    return {"pixel_values": torch.randn(1, 3, 32, 32)}


def test_cam_shape_normalization_and_score_match():
    torch.manual_seed(9)
    model = TinyDetector()
    inputs = _inputs()
    with torch.inference_mode():
        expected = float(torch.sigmoid(model(**inputs))[0])

    cam, peak, score = cam_from_inputs(model, inputs, grid=4)

    assert cam.shape == (4, 4)
    assert cam.dtype == np.float32
    assert np.isfinite(cam).all()
    assert np.all((cam >= 0.0) & (cam <= 1.0))
    if not cam.any():
        assert peak == 0.0
    else:
        assert float(cam.max()) == pytest.approx(1.0)
    assert score == pytest.approx(expected, abs=1e-5)
    second, second_peak, second_score = cam_from_inputs(model, inputs, grid=4)
    np.testing.assert_array_equal(cam, second)
    assert peak == second_peak
    assert score == second_score


def test_cam_does_not_mutate_shared_model_state():
    model = TinyDetector()
    flags = [parameter.requires_grad for parameter in model.parameters()]
    inputs = _inputs()

    cam_from_inputs(model, inputs, grid=4)

    assert model.training is False
    assert [parameter.requires_grad for parameter in model.parameters()] == flags
    assert all(parameter.grad is None for parameter in model.parameters())
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules())


def test_concurrent_cam_and_normal_forward_are_stable():
    model = TinyDetector()
    inputs = _inputs()
    sequential = [cam_from_inputs(model, inputs, grid=4) for _ in range(4)]

    def explain():
        return cam_from_inputs(model, inputs, grid=4)

    def normal_score():
        with torch.inference_mode():
            return float(torch.sigmoid(model(**inputs))[0])

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(explain) for _ in range(4)]
        score_future = pool.submit(normal_score)
        concurrent = [future.result() for future in futures]
        normal = score_future.result()

    for (expected_cam, expected_peak, expected_score), (actual_cam, actual_peak, actual_score) in zip(sequential, concurrent):
        np.testing.assert_array_equal(expected_cam, actual_cam)
        assert actual_peak == expected_peak
        assert actual_score == expected_score
    assert normal == pytest.approx(sequential[0][2], abs=1e-6)


def _client():
    return TestClient(app, raise_server_exceptions=False)


def test_explain_validation_and_temp_cleanup(tmp_path, monkeypatch):
    from app.services import uploads

    monkeypatch.setattr(uploads, "UPLOAD_DIR", tmp_path)
    client = _client()
    assert client.post("/api/v1/explain", files={"file": ("bad.txt", b"x", "text/plain")}).status_code == 400
    assert client.post("/api/v1/explain", files={"file": ("bad.jpg", b"x", "text/plain")}).status_code == 415
    oversized = b"x" * (15 * 1024 * 1024 + 1)
    response = client.post("/api/v1/explain", files={"file": ("large.jpg", oversized, "image/jpeg")})
    assert response.status_code == 413
    assert list(tmp_path.iterdir()) == []


def test_explain_endpoint_returns_response_contract_and_cleans_upload(tmp_path, monkeypatch):
    from app.routers import explain as explain_router
    from app.services import uploads
    from spike_c import evaluator

    monkeypatch.setattr(uploads, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(evaluator, "_model", object())
    monkeypatch.setattr(explain_router, "analysis_slot", lambda **_kwargs: nullcontext())
    monkeypatch.setattr(explain_router, "explain_media", lambda *_args: {
        "method": "test Grad-CAM",
        "target": "synthetic-score logit",
        "grid": 14,
        "model_label": "test model",
        "caveat": "Not proof of manipulation location.",
        "items": [{
            "frame_index": None,
            "timestamp": None,
            "score": 0.8,
            "crop_kind": "face",
            "raw_peak": 1.0,
            "no_positive_evidence": False,
            "crop_jpeg_b64": "Y3JvcA==",
            "heatmap_png_b64": "aGVhdG1hcA==",
            "overlay_jpeg_b64": "b3ZlcmxheQ==",
        }],
    })

    response = _client().post(
        "/api/v1/explain",
        files={"file": ("sample.jpg", b"sample bytes", "image/jpeg")},
    )

    assert response.status_code == 200
    assert response.json()["items"][0]["score"] == 0.8
    assert response.json()["items"][0]["crop_kind"] == "face"
    assert list(tmp_path.iterdir()) == []


def test_explain_returns_503_when_busy_and_500_generically(tmp_path, monkeypatch):
    from app.routers import explain as explain_router
    from app.services import uploads
    from spike_c import evaluator

    monkeypatch.setattr(uploads, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(evaluator, "_model", object())

    @contextmanager
    def busy(*, timeout):
        raise AnalysisBusyError()
        yield

    monkeypatch.setattr(explain_router, "analysis_slot", busy)
    client = _client()
    response = client.post("/api/v1/explain", files={"file": ("a.jpg", b"data", "image/jpeg")})
    assert response.status_code == 503
    assert response.json()["detail"] == "Server busy, try again shortly."

    monkeypatch.setattr(explain_router, "analysis_slot", lambda **_kwargs: nullcontext())
    monkeypatch.setattr(explain_router, "explain_media", lambda *_args: (_ for _ in ()).throw(RuntimeError("private path")))
    response = client.post("/api/v1/explain", files={"file": ("a.jpg", b"data", "image/jpeg")})
    assert response.status_code == 500
    assert response.json()["detail"] == "Visual explanation failed."
    assert "private path" not in response.text
    assert list(tmp_path.iterdir()) == []


def test_video_explanation_returns_three_highest_scoring_frames(tmp_path, monkeypatch):
    from spike_c import evaluator
    from spike_c.explain import explain_video

    monkeypatch.setattr(evaluator, "_model", SimpleNamespace(
        backbone=SimpleNamespace(config=SimpleNamespace(image_size=32, patch_size=8))
    ))
    monkeypatch.setattr("spike_c.explain.probe_media", lambda *_args: SimpleNamespace(duration=8.0))

    def make_frames(_path, directory, _duration):
        frame_paths = []
        for index in range(4):
            path = Path(directory) / f"frame-{index}.png"
            Image.new("RGB", (8, 8), (index, index, index)).save(path)
            frame_paths.append(path)
        return frame_paths

    monkeypatch.setattr("spike_c.explain.extract_frames", make_frames)
    monkeypatch.setattr(evaluator, "prepare_inputs", lambda image: ({}, image, "face"))
    scores = iter((0.2, 0.9, 0.5, 0.7))
    monkeypatch.setattr(evaluator, "score_inputs", lambda _inputs: next(scores))
    monkeypatch.setattr("spike_c.explain._model_label", lambda: "test model")
    monkeypatch.setattr(
        "spike_c.explain._explain_prepared",
        lambda _inputs, _crop, _kind, *, frame_index, timestamp: {
            "frame_index": frame_index,
            "timestamp": timestamp,
        },
    )

    result = explain_video(str(tmp_path / "input.mp4"))

    assert [item["frame_index"] for item in result["items"]] == [1, 3, 2]
    assert [item["timestamp"] for item in result["items"]] == [3.0, 7.0, 5.0]
    assert result["grid"] == 4


@pytest.mark.skipif(
    not (
        (BUNDLE / "vision_finetuned_tensors.pt").exists()
        and (BUNDLE / "head.pt").exists()
        and (BUNDLE / "aegis_meta.json").exists()
        and SAMPLE.exists()
    ),
    reason="Real SigLIP weights or sample image are unavailable.",
)
def test_real_model_cam_score_matches_normal_path():
    from spike_c import evaluator

    evaluator.load_detector()
    image = evaluator._load_image(str(SAMPLE))
    inputs, _, _ = evaluator.prepare_inputs(image)
    expected = evaluator.score_inputs(inputs)
    cam, _, explained_score = cam_from_inputs(evaluator._model, inputs, evaluator._model.backbone.config.image_size // evaluator._model.backbone.config.patch_size)
    assert cam.shape == (14, 14)
    assert np.isfinite(cam).all()
    assert explained_score == pytest.approx(expected, abs=1e-4)
