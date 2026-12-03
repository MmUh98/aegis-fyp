from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

from app.services.decide import C2PAStatus


def _load_spike_a() -> tuple[Any, Any, Any, Any]:
    from spike_a import spike_a_falcon_c2pa as spike_a_module

    return (
        spike_a_module.c2pa,
        spike_a_module.active_manifest,
        spike_a_module.find_assertion,
        spike_a_module.verify_assertion,
    )


def _manifest_hash(manifest: dict[str, Any]) -> str:
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def crypto_validation_is_valid(validation_state: object, validation_codes: list[str]) -> bool:
    forbidden = (
        "mismatch",
        "invalid",
        "hash.fail",
        "hash_mismatch",
        "tamper",
        "malformed",
        "assertion.replaced",
    )
    state_valid = validation_state in {None, "Valid", "Trusted"}
    no_forbidden_codes = not any(
        any(marker in code.lower() for marker in forbidden)
        for code in validation_codes
    )
    return state_valid and no_forbidden_codes


def verify_c2pa_file(file_path: str) -> dict[str, Any]:
    """Read and validate the C2PA report plus Aegis Falcon assertion.

    Missing optional C2PA dependencies are represented as ABSENT by the caller.
    A report with validation errors is explicitly marked TAMPERED.
    """
    c2pa, active_manifest, find_assertion, verify_assertion = _load_spike_a()
    path = Path(file_path)
    try:
        with c2pa.Context() as context, path.open("rb") as handle:
            media_type = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}.get(
                path.suffix.lower(), "video/mp4"
            )
            with c2pa.Reader(media_type, handle, context=context) as reader:
                report = json.loads(reader.json())
    except Exception as error:
        if type(error).__name__ == "_C2paManifestNotFound":
            return {
                "status": C2PAStatus.ABSENT,
                "valid": False,
                "tampered": False,
                "crypto_valid": False,
                "signer": {},
                "claim_generators": [],
                "digital_source_types": [],
                "declared_ai_generated": False,
                "validation_codes": [],
                "has_aegis_assertion": False,
                "aegis_assertion_valid": False,
            }
        return {
            "status": C2PAStatus.ABSENT,
            "valid": False,
            "tampered": False,
            "crypto_valid": False,
            "error": type(error).__name__,
            "signer": {},
            "claim_generators": [],
            "digital_source_types": [],
            "declared_ai_generated": False,
            "validation_codes": [],
            "has_aegis_assertion": False,
            "aegis_assertion_valid": False,
        }

    manifests = report.get("manifests") or {}
    if not manifests:
        return {
            "status": C2PAStatus.ABSENT,
            "valid": False,
            "tampered": False,
            "crypto_valid": False,
            "signer": {},
            "claim_generators": [],
            "digital_source_types": [],
            "declared_ai_generated": False,
            "validation_codes": [],
            "has_aegis_assertion": False,
            "aegis_assertion_valid": False,
        }

    validation_status = report.get("validation_status") or []
    validation_codes: list[str] = []
    for item in validation_status:
        if isinstance(item, dict) and item.get("code"):
            code = str(item["code"])
            if code not in validation_codes:
                validation_codes.append(code)
    def collect_failure_codes(value: Any) -> None:
        if isinstance(value, dict):
            failure = value.get("failure")
            if isinstance(failure, list):
                for item in failure:
                    if isinstance(item, dict) and item.get("code"):
                        code = str(item["code"])
                        if code not in validation_codes:
                            validation_codes.append(code)
            for nested in value.values():
                collect_failure_codes(nested)
        elif isinstance(value, list):
            for nested in value:
                collect_failure_codes(nested)
    collect_failure_codes(report.get("validation_results") or {})
    state = report.get("validation_state")
    crypto_valid = crypto_validation_is_valid(state, validation_codes)

    claim_generators: list[str] = []
    digital_source_types: list[str] = []
    for manifest in manifests.values():
        if not isinstance(manifest, dict):
            continue
        for generator in manifest.get("claim_generator_info") or []:
            if isinstance(generator, dict):
                name = str(generator.get("name") or "").strip()
                version = str(generator.get("version") or "").strip()
                label = f"{name} {version}".strip()
                if label and label not in claim_generators:
                    claim_generators.append(label)
            elif generator:
                label = str(generator).strip()
                if label and label not in claim_generators:
                    claim_generators.append(label)
        for assertion in manifest.get("assertions") or []:
            if not isinstance(assertion, dict):
                continue
            label = str(assertion.get("label") or "")
            if label not in {"c2pa.actions", "c2pa.actions.v2"}:
                continue
            data = assertion.get("data") or {}
            actions = data.get("actions") or []
            if isinstance(actions, list):
                for action in actions:
                    if isinstance(action, dict):
                        source_type = str(
                            action.get("digitalSourceType")
                            or action.get("digital_source_type")
                            or ""
                        ).strip()
                        if source_type and source_type not in digital_source_types:
                            digital_source_types.append(source_type)

    ai_source_names = {
        "trainedAlgorithmicMedia",
        "compositeWithTrainedAlgorithmicMedia",
        "algorithmicMedia",
    }
    declared_ai_generated = any(
        any(source_name in source_type for source_name in ai_source_names)
        for source_type in digital_source_types
    )

    manifest = active_manifest(report)
    signature_info = manifest.get("signature_info") or {}
    signer = {
        "issuer": str(signature_info.get("issuer") or "")[:200],
        "common_name": str(signature_info.get("common_name") or "")[:200],
        "alg": str(signature_info.get("alg") or "")[:50],
        "cert_serial_number": str(signature_info.get("cert_serial_number") or "")[:100],
        "cert_sha256": None,
    }
    composite = "|".join(
        (
            signer["issuer"],
            signer["common_name"],
            signer["alg"],
            signer["cert_serial_number"],
        )
    )
    if composite.strip("|"):
        signer["cert_sha256"] = hashlib.sha256(composite.encode("utf-8")).hexdigest()

    assertion = find_assertion(report, "com.aegis.falcon512")
    if assertion is None:
        for candidate_manifest in manifests.values():
            if not isinstance(candidate_manifest, dict):
                continue
            for candidate in candidate_manifest.get("assertions") or []:
                if not isinstance(candidate, dict):
                    continue
                if str(candidate.get("label") or "").startswith("com.aegis.falcon512"):
                    assertion = candidate.get("data")
                    break
            if assertion is not None:
                break
    has_aegis_assertion = assertion is not None
    aegis_assertion_valid = False
    falcon_key_hash = None
    if assertion:
        try:
            aegis_assertion_valid, _ = verify_assertion(assertion)
            payload = json.loads(base64.b64decode(assertion["payload_b64"]))
            falcon_key_hash = payload.get("vk_sha256")
        except Exception:
            aegis_assertion_valid = False

    if not crypto_valid or (has_aegis_assertion and not aegis_assertion_valid):
        return {
            "status": C2PAStatus.TAMPERED,
            "valid": False,
            "tampered": True,
            "crypto_valid": False,
            "signer": signer,
            "claim_generators": claim_generators,
            "digital_source_types": digital_source_types,
            "declared_ai_generated": declared_ai_generated,
            "validation_codes": validation_codes,
            "has_aegis_assertion": has_aegis_assertion,
            "aegis_assertion_valid": aegis_assertion_valid,
            "manifest_hash": _manifest_hash(manifest),
            "falcon_key_hash": falcon_key_hash,
        }

    return {
        "status": C2PAStatus.VALID,
        "valid": True,
        "tampered": False,
        "crypto_valid": True,
        "manifest_hash": _manifest_hash(manifest),
        "falcon_key_hash": falcon_key_hash,
        "signer": signer,
        "claim_generators": claim_generators,
        "digital_source_types": digital_source_types,
        "declared_ai_generated": declared_ai_generated,
        "validation_codes": validation_codes,
        "has_aegis_assertion": has_aegis_assertion,
        "aegis_assertion_valid": aegis_assertion_valid,
    }
