from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.main import app
from app.services.registration import get_transaction_fees, signed_transaction_raw_bytes
from app.services.decide import DecisionResult, Verdict, C2PAStatus
from app.services.trust_policy import SignerTrust


class _FeeEth:
    gas_price = 10

    def fee_history(self, *_args):
        return {"baseFeePerGas": [100, 200]}


class _FallbackFeeEth(_FeeEth):
    def fee_history(self, *_args):
        raise RuntimeError("fee unavailable")


class _MockW3:
    def __init__(self, eth):
        self.eth = eth

    def to_wei(self, value, unit):
        assert unit == "gwei"
        return value * 1_000_000_000


def test_fee_history_helper_and_fallback():
    max_fee, priority_fee = get_transaction_fees(_MockW3(_FeeEth()))
    assert max_fee == 200 * 2 + priority_fee

    fallback_max_fee, fallback_priority = get_transaction_fees(_MockW3(_FallbackFeeEth()))
    assert fallback_max_fee == 10 * 2 + fallback_priority


def test_signed_transaction_bytes_support_web3_v6_and_v7_names():
    assert signed_transaction_raw_bytes(SimpleNamespace(rawTransaction=b"v6")) == b"v6"
    assert signed_transaction_raw_bytes(SimpleNamespace(raw_transaction=b"v7")) == b"v7"
    assert signed_transaction_raw_bytes(
        SimpleNamespace(raw_transaction=None, rawTransaction=b"fallback")
    ) == b"fallback"


def test_signed_transaction_bytes_reject_missing_or_invalid_value():
    import pytest

    with pytest.raises(TypeError):
        signed_transaction_raw_bytes(SimpleNamespace())
    with pytest.raises(TypeError):
        signed_transaction_raw_bytes(SimpleNamespace(raw_transaction="not bytes"))


def test_register_source_no_old_fee_method():
    source = Path(__file__).parents[1] / "app" / "routers" / "register.py"
    assert "get_fee_history" not in source.read_text()


def test_registration_external_declared_ai_requires_confirmation(tmp_path, monkeypatch):
    from app.routers import register as register_router
    from app.services import uploads

    monkeypatch.setattr(register_router, "UPLOAD_DIR", tmp_path)
    monkeypatch.setenv("PRIVATE_KEY", "1" * 64)
    monkeypatch.setenv("AEGIS_REGISTRY_V2_ADDRESS", "0x" + "1" * 40)
    monkeypatch.setattr(register_router, "PRIVATE_KEY", "1" * 64)
    monkeypatch.setattr(register_router, "CONTRACT_ADDRESS", "0x" + "1" * 40)
    monkeypatch.setattr(
        register_router,
        "run_verification",
        lambda *_args: DecisionResult(
            verdict=Verdict.LIKELY_REAL,
            confidence_score=0.2,
            reason="real",
            c2pa_status=C2PAStatus.VALID,
            on_chain_match=False,
            signer_trust=SignerTrust.EXTERNAL_VALID.value,
            declared_ai_generated=True,
            visual={"status": "ran", "score": 0.2, "verdict": "LIKELY_REAL"},
        ),
    )

    response = TestClient(app, raise_server_exceptions=False).post(
        "/api/v1/register",
        files={"file": ("sample.jpg", b"jpeg", "image/jpeg")},
    )
    assert response.status_code == 409
    assert "raw exception" not in response.text.lower()
    assert "PRIVATE_KEY" not in response.text
    assert list(tmp_path.iterdir()) == []


def test_registration_tampered_fake_and_detector_error_states(tmp_path, monkeypatch):
    from app.routers import register as register_router

    monkeypatch.setattr(register_router, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(register_router, "PRIVATE_KEY", "1" * 64)
    monkeypatch.setattr(register_router, "CONTRACT_ADDRESS", "0x" + "1" * 40)

    cases = [
        (
            SignerTrust.INVALID_OR_TAMPERED.value,
            Verdict.TAMPERED,
            {"status": "ran", "score": 0.8, "verdict": "LIKELY_FAKE"},
            422,
        ),
        (
            SignerTrust.ABSENT.value,
            Verdict.LIKELY_FAKE,
            {"status": "ran", "score": 0.9, "verdict": "LIKELY_FAKE"},
            422,
        ),
        (
            SignerTrust.ABSENT.value,
            Verdict.INCONCLUSIVE,
            {"status": "error", "score": None},
            503,
        ),
    ]
    for signer_trust, verdict, visual, expected_status in cases:
        monkeypatch.setattr(
            register_router,
            "run_verification",
            lambda *_args, signer_trust=signer_trust, verdict=verdict, visual=visual: DecisionResult(
                verdict=verdict,
                confidence_score=0.8 if verdict == Verdict.LIKELY_FAKE else None,
                reason="test",
                c2pa_status=C2PAStatus.TAMPERED if signer_trust == SignerTrust.INVALID_OR_TAMPERED.value else C2PAStatus.ABSENT,
                on_chain_match=False,
                signer_trust=signer_trust,
                visual=visual,
            ),
        )
        response = TestClient(app, raise_server_exceptions=False).post(
            "/api/v1/register",
            files={"file": ("sample.jpg", b"jpeg", "image/jpeg")},
        )
        assert response.status_code == expected_status
        assert "PRIVATE_KEY" not in response.text
        assert "1" * 64 not in response.text
        assert list(tmp_path.iterdir()) == []


def test_registration_malformed_verification_output_is_controlled(tmp_path, monkeypatch):
    from app.routers import register as register_router

    monkeypatch.setattr(register_router, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(register_router, "PRIVATE_KEY", "1" * 64)
    monkeypatch.setattr(register_router, "CONTRACT_ADDRESS", "0x" + "1" * 40)
    monkeypatch.setattr(register_router, "run_verification", lambda *_args: None)
    response = TestClient(app, raise_server_exceptions=False).post(
        "/api/v1/register",
        files={"file": ("sample.jpg", b"jpeg", "image/jpeg")},
    )
    assert response.status_code == 422
    assert "malformed" not in response.text.lower()
    assert list(tmp_path.iterdir()) == []
