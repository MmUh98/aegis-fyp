from __future__ import annotations

import base64
from io import BytesIO
import json
import logging
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image
import torch

from spike_c import evaluator
from spike_c.analysis_slots import analysis_slot
from spike_c.media_utils import extract_frames, probe_media
from spike_c.models.siglip2_base.aegis_common import encode_jpeg, load_rgb

logger = logging.getLogger(__name__)

METHOD = "Grad-CAM (ViT token-grid variant, last encoder layer)"
CAVEAT = (
    "Highlights regions that raised the detector's synthetic score. "
    "It is not proof of where a manipulation occurred."
)
MAX_VIDEO_CAM_ITEMS = 3


class ExplanationError(Exception):
    """A client-safe explanation failure."""


def _grid_size() -> int:
    model = evaluator._model
    if model is None:
        raise ExplanationError("Visual detector is unavailable.")
    image_size = model.backbone.config.image_size
    patch_size = model.backbone.config.patch_size
    if isinstance(image_size, (tuple, list)) or isinstance(patch_size, (tuple, list)):
        raise ExplanationError("Visual detector does not expose a square patch grid.")
    if not image_size or not patch_size or image_size % patch_size:
        raise ExplanationError("Visual detector patch geometry is invalid.")
    return image_size // patch_size


def cam_from_inputs(model, inputs: dict, grid: int):
    """Return a normalized token-grid CAM, raw peak, and synthetic score."""
    with torch.inference_mode(False), torch.enable_grad():
        pixel_values = inputs["pixel_values"].detach().clone().requires_grad_(True)
        logit, hidden = model.forward_with_hidden(**{**inputs, "pixel_values": pixel_values})
        (gradients,) = torch.autograd.grad(logit.reshape(-1).sum(), hidden)

    features = hidden.detach()[0]
    gradients = gradients.detach()[0]
    if features.shape[0] != grid * grid:
        raise ValueError(f"token count {features.shape[0]} != grid^2 {grid * grid}")
    weights = gradients.mean(dim=0)
    cam = torch.relu((features * weights).sum(dim=-1)).reshape(grid, grid).float().cpu().numpy()
    score = float(torch.sigmoid(logit.detach()).reshape(-1)[0])
    peak = float(cam.max())
    if peak <= 1e-12:
        return cam * 0.0, 0.0, score
    return cam / peak, peak, score


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _render(crop: Image.Image, cam: np.ndarray) -> tuple[str, str, str]:
    rgb = load_rgb(crop)
    height, width = rgb.shape[:2]
    resized = cv2.resize(cam.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    resized = np.clip(resized, 0.0, 1.0)
    heatmap_bgr = cv2.applyColorMap(np.uint8(resized * 255), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    alpha = np.uint8(resized * 0.6 * 255)
    heatmap_rgba = np.dstack((heatmap_rgb, alpha))
    heatmap_bgra = cv2.cvtColor(heatmap_rgba, cv2.COLOR_RGBA2BGRA)
    encoded_heatmap, png = cv2.imencode(".png", heatmap_bgra)
    if not encoded_heatmap:
        raise RuntimeError("Could not encode heatmap image.")

    overlay = np.clip(rgb.astype(np.float32) * 0.55 + heatmap_rgb.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)
    overlay_jpeg = encode_jpeg(overlay)
    crop_jpeg = encode_jpeg(rgb)
    return _b64(crop_jpeg), _b64(png.tobytes()), _b64(overlay_jpeg)


def _model_label() -> str:
    metadata = json.loads(evaluator.META_PATH.read_text())
    return str(metadata.get("model_label") or metadata.get("model_id") or evaluator.MODEL_ID)


def _explain_prepared(
    inputs: dict,
    crop: Image.Image,
    crop_kind: str,
    *,
    frame_index: int | None,
    timestamp: float | None,
) -> dict:
    model = evaluator._model
    if model is None:
        raise ExplanationError("Visual detector is unavailable.")
    cam, raw_peak, score = cam_from_inputs(model, inputs, _grid_size())
    crop_jpeg_b64, heatmap_png_b64, overlay_jpeg_b64 = _render(crop, cam)
    return {
        "frame_index": frame_index,
        "timestamp": timestamp,
        "score": score,
        "crop_kind": crop_kind,
        "raw_peak": raw_peak,
        "no_positive_evidence": raw_peak <= 1e-12,
        "crop_jpeg_b64": crop_jpeg_b64,
        "heatmap_png_b64": heatmap_png_b64,
        "overlay_jpeg_b64": overlay_jpeg_b64,
    }


def explain_image(path: str) -> dict:
    with analysis_slot():
        if evaluator._model is None:
            raise ExplanationError("Visual detector is unavailable.")
        try:
            image = evaluator._load_image(path)
            inputs, crop, crop_kind = evaluator.prepare_inputs(image)
            item = _explain_prepared(inputs, crop, crop_kind, frame_index=None, timestamp=None)
        except Exception as error:
            logger.exception("Image explanation failed")
            raise ExplanationError("Visual explanation could not be generated.") from error
        return {
            "method": METHOD,
            "target": "synthetic-score logit",
            "grid": _grid_size(),
            "model_label": _model_label(),
            "caveat": CAVEAT,
            "items": [item],
        }


def explain_video(path: str) -> dict:
    with analysis_slot():
        if evaluator._model is None:
            raise ExplanationError("Visual detector is unavailable.")
        try:
            with tempfile.TemporaryDirectory(prefix="aegis_explain_") as workdir:
                media = probe_media(path)
                frames = extract_frames(path, workdir, media.duration)
                scored = []
                frame_count = len(frames)
                for frame_index, frame_path in enumerate(frames):
                    try:
                        with Image.open(frame_path) as source:
                            image = source.convert("RGB")
                        inputs, crop, crop_kind = evaluator.prepare_inputs(image)
                        score = evaluator.score_inputs(inputs)
                        timestamp = media.duration * (frame_index + 0.5) / frame_count
                        scored.append((score, frame_index, timestamp, inputs, crop, crop_kind))
                    except Exception:
                        logger.exception("Could not score video frame %d for explanation", frame_index)

                items = []
                for _, frame_index, timestamp, inputs, crop, crop_kind in sorted(
                    scored, key=lambda row: row[0], reverse=True
                )[:MAX_VIDEO_CAM_ITEMS]:
                    try:
                        items.append(
                            _explain_prepared(
                                inputs,
                                crop,
                                crop_kind,
                                frame_index=frame_index,
                                timestamp=timestamp,
                            )
                        )
                    except Exception:
                        logger.exception("Could not explain video frame %d", frame_index)
        except ExplanationError:
            raise
        except Exception as error:
            logger.exception("Video explanation failed")
            raise ExplanationError("Video explanation could not be generated.") from error
        if not items:
            raise ExplanationError("No video frames could be explained.")
        return {
            "method": METHOD,
            "target": "synthetic-score logit",
            "grid": _grid_size(),
            "model_label": _model_label(),
            "caveat": CAVEAT,
            "items": items,
        }


def explain_media(path: str, extension: str) -> dict:
    if extension in evaluator.IMAGE_EXTS:
        return explain_image(path)
    if extension in evaluator.VIDEO_EXTS:
        return explain_video(path)
    raise ExplanationError("Unsupported media type.")
