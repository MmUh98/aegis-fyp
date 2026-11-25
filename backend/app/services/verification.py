from __future__ import annotations

from typing import Any, Callable

from app.services.decide import C2PAStatus, DecisionResult, decide
from app.services.fingerprint import compute_phash, hamming_distance
from app.services.c2pa_service import verify_c2pa_file
from app.services.chain_client import lookup_on_chain_by_manifest, lookup_on_chain_by_phash
from spike_c.evaluator import evaluate_multimodal_deepfake


def run_verification(
    file_path: str,
    extension: str,
    *,
    evidence: dict[str, Any] | None = None,
    compute_phash_fn: Callable[[str], str] = compute_phash,
    verify_c2pa_fn: Callable[[str], dict[str, Any]] = verify_c2pa_file,
    lookup_manifest_fn: Callable[[str], Any] = lookup_on_chain_by_manifest,
    lookup_phash_fn: Callable[[str], Any] = lookup_on_chain_by_phash,
    hamming_distance_fn: Callable[[str, str], int] = hamming_distance,
    evaluate_fn: Callable[[str], dict[str, Any]] = evaluate_multimodal_deepfake,
) -> DecisionResult:
    is_video = extension in {".mp4", ".mov", ".webm"}
    c2pa_status = C2PAStatus.ABSENT
    manifest_hash: str | None = None
    falcon_key_hash: str | None = None
    computed_phash: str | None = None
    on_chain_record = None
    registry_status = "NOT_APPLICABLE" if is_video else "NOT_FOUND"

    if not is_video:
        try:
            computed_phash = compute_phash_fn(file_path)
        except Exception:
            pass
        try:
            c2pa_result = verify_c2pa_fn(file_path)
            c2pa_status = c2pa_result.get("status", C2PAStatus.ABSENT)
            manifest_hash = c2pa_result.get("manifest_hash")
            falcon_key_hash = c2pa_result.get("falcon_key_hash")
        except Exception:
            c2pa_status = C2PAStatus.ABSENT
        on_chain_record = lookup_manifest_fn(manifest_hash) if manifest_hash else None
        if on_chain_record is not None:
            registry_status = "MATCH"

    phash_distance = None
    if on_chain_record is None and computed_phash:
        on_chain_record = lookup_phash_fn(computed_phash)
        if on_chain_record:
            registry_status = "MATCH"
            try:
                phash_distance = hamming_distance_fn(computed_phash, on_chain_record.phash_hex)
            except ValueError:
                on_chain_record = None

    if evidence is not None:
        evidence.update(
            manifest_hash=manifest_hash,
            falcon_key_hash=falcon_key_hash,
            phash=computed_phash,
            registry_record=(
                on_chain_record.model_dump(mode="json")
                if on_chain_record is not None
                else None
            ),
        )

    if c2pa_status == C2PAStatus.ABSENT and on_chain_record is None:
        multimodal = evaluate_fn(file_path)
        return DecisionResult(
            **multimodal,
            confidence_score=multimodal.get("ai_score"),
            c2pa_status=c2pa_status,
            on_chain_match=False,
            phash_distance=phash_distance,
            registry_status=registry_status,
        )

    result = decide(
        c2pa_status=c2pa_status,
        manifest_hash=manifest_hash,
        falcon_key_hash=falcon_key_hash,
        on_chain_record=on_chain_record,
        phash_distance=phash_distance,
    )
    result.registry_status = registry_status
    return result
