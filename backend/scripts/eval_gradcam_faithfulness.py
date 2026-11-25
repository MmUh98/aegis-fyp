from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from spike_c import evaluator
from spike_c.explain import cam_from_inputs


def _score_after_deletion(inputs: dict, indices: np.ndarray, grid: int) -> float:
    pixel_values = inputs["pixel_values"].detach().clone()
    _, _, height, width = pixel_values.shape
    patch_height, patch_width = height // grid, width // grid
    for index in indices:
        row, column = divmod(int(index), grid)
        pixel_values[
            :,
            :,
            row * patch_height:(row + 1) * patch_height,
            column * patch_width:(column + 1) * patch_width,
        ] = 0
    return evaluator.score_inputs({**inputs, "pixel_values": pixel_values})


def evaluate_image(
    path: Path,
    *,
    fraction: float,
    random_repeats: int,
    rng: np.random.Generator,
) -> dict:
    image = evaluator._load_image(str(path))
    inputs, _, _ = evaluator.prepare_inputs(image)
    model = evaluator._model
    if model is None:
        raise RuntimeError("Visual detector is unavailable.")
    image_size = model.backbone.config.image_size
    patch_size = model.backbone.config.patch_size
    if isinstance(image_size, (tuple, list)) or isinstance(patch_size, (tuple, list)):
        raise RuntimeError("Visual detector does not expose a square patch grid.")
    grid = image_size // patch_size
    cam, _, baseline_score = cam_from_inputs(model, inputs, grid)
    patch_count = grid * grid
    deleted_count = max(1, int(np.ceil(patch_count * fraction)))
    ranked = np.argsort(cam.reshape(-1))[::-1]
    top_indices = ranked[:deleted_count]
    top_score = _score_after_deletion(inputs, top_indices, grid)
    random_scores = [
        _score_after_deletion(inputs, rng.choice(patch_count, deleted_count, replace=False), grid)
        for _ in range(random_repeats)
    ]
    top_drop = baseline_score - top_score
    random_drop = baseline_score - float(np.mean(random_scores))
    return {
        "file": path.name,
        "baseline_score": baseline_score,
        "top_cam_deleted_score": top_score,
        "mean_random_deleted_score": float(np.mean(random_scores)),
        "top_cam_score_drop": top_drop,
        "mean_random_score_drop": random_drop,
        "faithfulness_gap": top_drop - random_drop,
        "patches_deleted": deleted_count,
        "total_patches": patch_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare synthetic scores after deleting top-CAM patches against "
            "random patch deletions. This is a diagnostic, not a model-quality guarantee."
        )
    )
    parser.add_argument("images", nargs="+", type=Path, help="Local image files to evaluate")
    parser.add_argument("--fraction", type=float, default=0.2, help="Fraction of patches to delete (default: 0.2)")
    parser.add_argument("--random-repeats", type=int, default=10, help="Random deletion trials per image (default: 10)")
    parser.add_argument("--seed", type=int, default=0, help="Random sampling seed (default: 0)")
    args = parser.parse_args()
    if not 0 < args.fraction <= 1:
        parser.error("--fraction must be in (0, 1]")
    if args.random_repeats < 1:
        parser.error("--random-repeats must be at least 1")
    missing = [str(path) for path in args.images if not path.is_file()]
    if missing:
        parser.error("image file(s) not found: " + ", ".join(missing))

    evaluator.load_detector()
    rng = np.random.default_rng(args.seed)
    results = [
        evaluate_image(path, fraction=args.fraction, random_repeats=args.random_repeats, rng=rng)
        for path in args.images
    ]
    print(json.dumps({
        "method": "deletion test: top Grad-CAM patches versus random patches",
        "deletion_fraction": args.fraction,
        "random_repeats": args.random_repeats,
        "results": results,
        "mean_faithfulness_gap": float(np.mean([item["faithfulness_gap"] for item in results])),
        "interpretation": (
            "A positive gap means the score after deleting top-CAM patches was lower than "
            "after random deletion on this sample set. It need not be lower than the original "
            "score and is not proof of localization."
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
