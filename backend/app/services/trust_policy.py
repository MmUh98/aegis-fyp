from __future__ import annotations

import os
from enum import Enum
from typing import Iterable, Mapping


class SignerTrust(str, Enum):
    TRUSTED_INTERNAL = "TRUSTED_INTERNAL"
    EXTERNAL_VALID = "EXTERNAL_VALID"
    INVALID_OR_TAMPERED = "INVALID_OR_TAMPERED"
    ABSENT = "ABSENT"
    UNREADABLE = "UNREADABLE"


def parse_allowlist(value: str | None) -> set[str]:
    if not value:
        return set()
    return {item.strip().casefold() for item in value.split(",") if item.strip()}


def trusted_signer_allowlists() -> tuple[set[str], set[str]]:
    return (
        parse_allowlist(os.getenv("AEGIS_TRUSTED_SIGNER_CERT_SHA256")),
        parse_allowlist(os.getenv("AEGIS_TRUSTED_SIGNER_ISSUERS")),
    )


def signer_is_allowlisted(
    signer: Mapping[str, object] | None,
    cert_fingerprints: Iterable[str] = (),
    issuers: Iterable[str] = (),
) -> bool:
    signer = signer or {}
    cert_allowed = parse_allowlist(",".join(cert_fingerprints))
    issuer_allowed = parse_allowlist(",".join(issuers))
    fingerprint = str(signer.get("cert_sha256") or "").strip().casefold()
    issuer = str(signer.get("issuer") or "").strip().casefold()
    return (bool(fingerprint) and fingerprint in cert_allowed) or (
        bool(issuer) and issuer in issuer_allowed
    )


def evaluate_signer_trust(
    *,
    c2pa_status: object,
    c2pa_result: Mapping[str, object] | None,
    on_chain_record: object | None,
    cert_fingerprints: Iterable[str] | None = None,
    issuers: Iterable[str] | None = None,
) -> SignerTrust:
    c2pa_result = c2pa_result or {}
    if c2pa_result.get("error"):
        return SignerTrust.UNREADABLE

    status = getattr(c2pa_status, "value", str(c2pa_status))
    if status == "ABSENT":
        return SignerTrust.ABSENT
    if status == "TAMPERED":
        return SignerTrust.INVALID_OR_TAMPERED
    if status != "VALID":
        return SignerTrust.EXTERNAL_VALID

    if cert_fingerprints is None or issuers is None:
        configured_fingerprints, configured_issuers = trusted_signer_allowlists()
        cert_fingerprints = cert_fingerprints if cert_fingerprints is not None else configured_fingerprints
        issuers = issuers if issuers is not None else configured_issuers

    signer = c2pa_result.get("signer")
    signer_mapping = signer if isinstance(signer, dict) else {}
    if not bool(c2pa_result.get("crypto_valid")):
        return SignerTrust.INVALID_OR_TAMPERED
    if not signer_is_allowlisted(signer_mapping, cert_fingerprints, issuers):
        return SignerTrust.EXTERNAL_VALID
    if not bool(c2pa_result.get("has_aegis_assertion")):
        return SignerTrust.EXTERNAL_VALID
    if not bool(c2pa_result.get("aegis_assertion_valid")):
        return SignerTrust.EXTERNAL_VALID
    if on_chain_record is None:
        return SignerTrust.EXTERNAL_VALID
    if not c2pa_result.get("manifest_hash") or not c2pa_result.get("falcon_key_hash"):
        return SignerTrust.EXTERNAL_VALID
    record = on_chain_record
    record_manifest = getattr(record, "manifest_hash", None)
    record_falcon = getattr(record, "falcon_key_hash", None)
    if str(record_manifest).casefold() != str(c2pa_result["manifest_hash"]).casefold():
        return SignerTrust.EXTERNAL_VALID
    if str(record_falcon).casefold() != str(c2pa_result["falcon_key_hash"]).casefold():
        return SignerTrust.EXTERNAL_VALID
    return SignerTrust.TRUSTED_INTERNAL
