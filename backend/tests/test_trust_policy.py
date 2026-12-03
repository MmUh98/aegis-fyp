from app.services.trust_policy import (
    SignerTrust,
    evaluate_signer_trust,
    parse_allowlist,
)
from app.services.decide import C2PAStatus, OnChainRecord
from app.services.c2pa_service import crypto_validation_is_valid


def test_empty_allowlist_trusts_nothing():
    trust = evaluate_signer_trust(
        c2pa_status=C2PAStatus.VALID,
        c2pa_result={
            "crypto_valid": True,
            "signer": {"issuer": "Example"},
            "has_aegis_assertion": True,
            "aegis_assertion_valid": True,
            "manifest_hash": "manifest",
            "falcon_key_hash": "falcon",
        },
        on_chain_record=OnChainRecord(
            creator_address="0x1",
            falcon_key_hash="falcon",
            manifest_hash="manifest",
            phash_hex="hash",
            timestamp=1,
        ),
        cert_fingerprints=set(),
        issuers=set(),
    )
    assert trust == SignerTrust.EXTERNAL_VALID


def test_allowlist_parsing_normalizes_whitespace_and_empty_entries():
    assert parse_allowlist(" Cert-A, ,ISSUER-B,, ") == {"cert-a", "issuer-b"}
    assert parse_allowlist("") == set()
    assert parse_allowlist(None) == set()


def test_allowlisted_signer_needs_registry_and_valid_falcon_assertion():
    base = {
        "crypto_valid": True,
        "signer": {"issuer": "Aegis Test Issuer", "cert_sha256": "cert"},
        "has_aegis_assertion": True,
        "aegis_assertion_valid": True,
        "manifest_hash": "manifest",
        "falcon_key_hash": "falcon",
    }
    record = OnChainRecord(
        creator_address="0x1",
        falcon_key_hash="falcon",
        manifest_hash="manifest",
        phash_hex="hash",
        timestamp=1,
    )
    assert evaluate_signer_trust(
        c2pa_status=C2PAStatus.VALID,
        c2pa_result=base,
        on_chain_record=record,
        cert_fingerprints={"cert"},
        issuers=set(),
    ) == SignerTrust.TRUSTED_INTERNAL
    assert evaluate_signer_trust(
        c2pa_status=C2PAStatus.VALID,
        c2pa_result=base,
        on_chain_record=None,
        cert_fingerprints={"cert"},
        issuers=set(),
    ) == SignerTrust.EXTERNAL_VALID
    invalid_assertion = {**base, "aegis_assertion_valid": False}
    assert evaluate_signer_trust(
        c2pa_status=C2PAStatus.VALID,
        c2pa_result=invalid_assertion,
        on_chain_record=record,
        cert_fingerprints={"cert"},
        issuers=set(),
    ) == SignerTrust.EXTERNAL_VALID


def test_trusted_state_accepts_valid_and_trusted_but_rejects_tamper_codes():
    assert crypto_validation_is_valid("Trusted", []) is True
    assert crypto_validation_is_valid("Valid", ["signingCredential.untrusted"]) is True
    assert crypto_validation_is_valid("Valid", ["assertion.hashMismatch"]) is False
    assert crypto_validation_is_valid("Unknown", []) is False
