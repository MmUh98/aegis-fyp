from __future__ import annotations

from typing import Any, Callable

from app.services.decide import C2PAStatus, DecisionResult, decide
from app.services.fingerprint import compute_phash, hamming_distance
from app.services.c2pa_service import verify_c2pa_file
from app.services.chain_client import lookup_on_chain_by_manifest, lookup_on_chain_by_phash
from app.services.trust_policy import SignerTrust, evaluate_signer_trust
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
    c2pa_result: dict[str, Any] | None = None
    c2pa_error: str | None = None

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
            c2pa_error = c2pa_result.get("error")
        except Exception:
            c2pa_status = C2PAStatus.ABSENT
            c2pa_error = "ReaderError"
            c2pa_result = {"error": c2pa_error}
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
            c2pa=c2pa_result,
            registry_record=(
                on_chain_record.model_dump(mode="json")
                if on_chain_record is not None
                else None
            ),
        )

    signer_trust = evaluate_signer_trust(
        c2pa_status=c2pa_status,
        c2pa_result=c2pa_result,
        on_chain_record=on_chain_record,
    )
    signer = (c2pa_result or {}).get("signer") or {}
    declared_ai_generated = bool((c2pa_result or {}).get("declared_ai_generated"))

    provenance_note = None
    if signer_trust == SignerTrust.EXTERNAL_VALID:
        provenance_note = "Valid C2PA signature; signer is not in the Aegis trusted-signer allowlist."
        if declared_ai_generated:
            provenance_note += " The creator tool declares AI-generated content; this is creator metadata, not detector evidence."
    elif signer_trust == SignerTrust.INVALID_OR_TAMPERED:
        provenance_note = "C2PA provenance is tampered or cryptographically invalid."
    elif signer_trust == SignerTrust.UNREADABLE:
        provenance_note = "C2PA provenance could not be read; this is not the same as no manifest."
    elif signer_trust == SignerTrust.ABSENT:
        provenance_note = "No C2PA manifest was found."

    if signer_trust == SignerTrust.TRUSTED_INTERNAL:
        result = decide(
            c2pa_status=C2PAStatus.VALID,
            manifest_hash=manifest_hash,
            falcon_key_hash=falcon_key_hash,
            on_chain_record=on_chain_record,
            phash_distance=phash_distance,
        )
        result.registry_status = registry_status
        result.signer = signer
        result.signer_trust = signer_trust.value
        result.declared_ai_generated = declared_ai_generated
        result.provenance_note = provenance_note
        return result

    if c2pa_status == C2PAStatus.ABSENT and phash_distance is not None and phash_distance <= 10:
        result = decide(
            c2pa_status=C2PAStatus.ABSENT,
            on_chain_record=on_chain_record,
            phash_distance=phash_distance,
        )
        result.registry_status = registry_status
        result.signer = signer
        result.signer_trust = SignerTrust.ABSENT.value
        result.declared_ai_generated = False
        result.provenance_note = provenance_note
        return result

    multimodal = evaluate_fn(file_path)
    if not isinstance(multimodal, dict):
        multimodal = {
            "verdict": "INCONCLUSIVE",
            "reason": "AI analysis failed or returned malformed output.",
            "ai_score": None,
            "visual": {"status": "error", "score": None},
            "audio": {"status": "not_applicable"},
        }

    ai_score = multimodal.get("ai_score")
    if ai_score is not None:
        confidence_score = ai_score
    else:
        confidence_score = None

    if signer_trust == SignerTrust.INVALID_OR_TAMPERED:
        result_verdict = "TAMPERED"
        reason = "C2PA provenance is tampered or cryptographically invalid."
    elif signer_trust == SignerTrust.UNREADABLE:
        result_verdict = "INCONCLUSIVE"
        reason = "C2PA provenance could not be read, and detector evidence was insufficient or unavailable."
        if multimodal.get("verdict") == "LIKELY_FAKE":
            result_verdict = "LIKELY_FAKE"
            reason = "C2PA provenance could not be read; SigLIP-2 evidence flagged the media."
        elif multimodal.get("verdict") == "LIKELY_REAL":
            result_verdict = "LIKELY_REAL"
            reason = "C2PA provenance could not be read; SigLIP-2 evidence leaned real."
    else:
        result_verdict = multimodal.get("verdict") or "INCONCLUSIVE"
        reason = multimodal.get("reason") or "No usable detector result was produced."
        if signer_trust == SignerTrust.EXTERNAL_VALID:
            reason = f"{provenance_note} SigLIP-2 result: {reason}"

    result_fields = {
        key: value
        for key, value in multimodal.items()
        if key not in {
            "verdict",
            "confidence_score",
            "reason",
            "c2pa_status",
            "on_chain_match",
            "phash_distance",
            "registry_status",
            "signer",
            "signer_trust",
            "declared_ai_generated",
            "provenance_note",
        }
    }
    result = DecisionResult(
        **result_fields,
        verdict=result_verdict,
        confidence_score=confidence_score,
        reason=reason,
        c2pa_status=c2pa_status,
        on_chain_match=False,
        phash_distance=phash_distance,
        registry_status=registry_status,
        signer=signer,
        signer_trust=signer_trust.value,
        declared_ai_generated=declared_ai_generated,
        provenance_note=provenance_note,
    )
    return result
