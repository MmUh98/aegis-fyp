# Explainability and PDF reports

## Endpoints

All endpoints accept a multipart form field named `file`. They accept the same media types and size/duration limits as `/api/v1/verify`.

### `POST /api/v1/explain`

Returns a JSON explanation from the fine-tuned SigLIP-2 visual detector:

- Images return one analyzed crop, its heatmap and overlay, model score, crop type, and patch-grid metadata.
- Videos return up to three of the highest-scoring sampled frames, with their timestamps and the same visual artifacts.
- When a face is not detected, the detector's center crop is explained and identified as such.
- `no_positive_evidence` identifies an all-zero positive Grad-CAM map.

This is a ViT token-grid Grad-CAM variant using the final encoder layer and targeting the synthetic-score logit. The endpoint does not claim that a highlighted region is where an image or video was manipulated. An explanation is unavailable if the visual detector is unavailable or no video frame can be explained.

The implementation computes gradients only with respect to a cloned input tensor. It does not call `.backward()`, alter shared model parameter gradient flags, or register forward hooks on the shared model.

### `POST /api/v1/report`

Re-runs server-side verification on the uploaded file and returns an `application/pdf` attachment. The report may contain:

- A generated report ID, file name, media type, byte size, duration when available, and SHA-256 digest.
- Server-computed provenance and registry findings, detector results, reasoning, and available methodology metadata.
- Visual score plots, audio score timelines, and Grad-CAM crops/overlays when those results are available.
- Model, threshold, calibration, benchmark, and interpretation limitations.

The PDF is generated in memory and is unsigned. It is an informational summary, not proof of authenticity, ownership, or manipulation. A registry match reports a matching record, not ownership. Detector scores are evidence, not proof; a Grad-CAM map is not evidence of a manipulation location. Report generation re-uploads and re-analyzes the media rather than relying on client-supplied result data.

Both endpoints stage uploads temporarily and remove them after processing. Concurrent analysis is bounded; when capacity is unavailable, the endpoint responds with HTTP 503. Client-facing errors do not include local file paths or exception details.

## Requirement traceability

| Requirement | Implementation | Focused verification |
| --- | --- | --- |
| FR-14 · Visual explanations | `/api/v1/explain`, Grad-CAM service, and `HeatmapPanel` | `tests/test_explain.py` |
| FR-16 · Downloadable report | `/api/v1/report` and in-memory PDF builder | `tests/test_report.py` |
| D-02 · Separate image/video thresholds | Evaluator threshold selection and runtime-mismatch indicator | `tests/test_spike_c_multimodal.py` |
| D-03 · Confidence reflects detector output | AI confidence mirrors `ai_score`; provenance-only or scoreless paths return `null` | `tests/test_spike_c_evaluator.py` |

## Visual thresholds

Image and video decisions use separate validation thresholds. A visual score below `0.50` is `LIKELY_REAL`; scores from `0.50` through the applicable threshold are `UNCERTAIN`; scores strictly above the threshold are `LIKELY_FAKE`. The active threshold is returned with the detector result.

The bundled video threshold was validated with median aggregation over 16 frames, while runtime uses the mean of the top three scores from up to eight sampled frames. Video results expose `threshold_validation_matches_runtime: false`; this mismatch is also logged during detector initialization and shown in the verification UI. The flag is not an adjustment to the threshold.

For AI decisions, `confidence_score` mirrors `ai_score`. It is `null` when no AI score was produced (including provenance-only decisions), rather than using a misleading zero.

## Frontend

After verification, **Explain visual score** requests and displays Grad-CAM evidence when the visual detector ran. The heatmap opacity control affects display only; it does not modify the uploaded file or analysis. **Download PDF report** requests a new server-side report and saves the returned PDF. Changing the selected file cancels outstanding explanation/report requests and clears stale results.

## Validation

Run the focused endpoint and PDF tests from `backend/`:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/test_explain.py tests/test_report.py
```

Install development test dependencies with:

```bash
pip install -r requirements-dev.txt
```

Run the local deletion diagnostic from `backend/` with provisioned detector weights:

```bash
PYTHONPATH=. .venv/bin/python scripts/eval_gradcam_faithfulness.py /path/to/image.jpg
```

The script compares the detector score after deleting the highest-CAM patch fraction with the average score after seeded random patch deletions. A positive gap means the top-CAM deletion score was lower than the random-deletion score; it need not be lower than the original score. The gap is a diagnostic on the supplied images, not a localization guarantee or benchmark result.
