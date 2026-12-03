from pathlib import Path
from types import SimpleNamespace
import json
from io import BytesIO

from fastapi.testclient import TestClient
from pypdf import PdfReader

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


def test_registration_artifacts_can_be_downloaded(tmp_path, monkeypatch):
    from app.routers import register as register_router

    artifact_id = "a" * 32
    monkeypatch.setattr(register_router, "REGISTERED_DIR", tmp_path)
    media_path = tmp_path / f"{artifact_id}_signed.jpg"
    media_path.write_bytes(b"signed jpeg content")
    (tmp_path / f"{artifact_id}_report.json").write_text(json.dumps({
        "report_id": "AEGIS-20261203-1234abcd",
        "generated_at": "2026-12-03 12:00:00",
        "app_version": "2.0.0",
        "file": {
            "display_name": "sample.jpg",
            "media_type": "image",
            "size": len(media_path.read_bytes()),
            "sha256": "a" * 64,
        },
        "result": {
            "verdict": "LIKELY_REAL",
            "reason": "Detector result before signing.",
            "c2pa_status": "ABSENT",
            "registry_status": "NOT_FOUND",
            "visual": {"status": "ran", "score": 0.1},
            "audio": {"status": "not_applicable"},
        },
        "evidence": {
            "manifest_hash": "b" * 64,
            "falcon_key_hash": "c" * 64,
            "tx_hash": "0x" + "d" * 64,
        },
        "registration": {
            "status": "REGISTERED",
            "network": "Polygon Amoy",
            "block_number": 123,
            "tx_hash": "0x" + "d" * 64,
            "manifest_hash": "b" * 64,
            "falcon_key_hash": "c" * 64,
            "phash": "abcdef0123456789",
        },
        "methodology": {},
    }))

    client = TestClient(app, raise_server_exceptions=False)
    media_response = client.get(f"/api/v1/registration/{artifact_id}/media")
    report_response = client.get(f"/api/v1/registration/{artifact_id}/report")

    assert media_response.status_code == 200
    assert media_response.content == b"signed jpeg content"
    assert media_response.headers["content-type"] == "image/jpeg"
    assert "aegis-signed-" in media_response.headers["content-disposition"]
    assert media_response.headers["cache-control"] == "no-store"
    assert report_response.status_code == 200
    assert report_response.content.startswith(b"%PDF")
    assert report_response.headers["content-type"] == "application/pdf"
    assert report_response.headers["cache-control"] == "no-store"
    report_text = " ".join(
        page.extract_text() or "" for page in PdfReader(BytesIO(report_response.content)).pages
    )
    assert "Testnet registration" in report_text
    assert "Polygon Amoy" in report_text
    assert "0x" + "d" * 64 in report_text

    invalid_id = client.get("/api/v1/registration/../media")
    assert invalid_id.status_code in {404, 405}
    unknown_id = client.get(f"/api/v1/registration/{'b' * 32}/media")
    assert unknown_id.status_code == 404


def test_successful_registration_returns_downloadable_media_and_report(tmp_path, monkeypatch):
    from app.routers import register as register_router
    from app.services import uploads

    class TxHash:
        def hex(self):
            return "0x" + "e" * 64

    class RegisterCall:
        def build_transaction(self, transaction):
            return dict(transaction)

    class Wallet:
        address = "0x" + "1" * 40

        def sign_transaction(self, *_args, **_kwargs):
            return SimpleNamespace(rawTransaction=b"signed-tx")

    class FakeEth:
        gas_price = 10
        account = SimpleNamespace(
            from_key=lambda _key: Wallet(),
            sign_transaction=lambda *_args, **_kwargs: SimpleNamespace(rawTransaction=b"signed-tx"),
        )
        functions = None

        def __init__(self):
            self.functions = SimpleNamespace(registerContent=lambda *_args: RegisterCall())

        def is_connected(self):
            return True

        def contract(self, **_kwargs):
            return SimpleNamespace(functions=self.functions)

        def get_transaction_count(self, _address):
            return 1

        def fee_history(self, *_args):
            return {"baseFeePerGas": [100, 200]}

        def estimate_gas(self, _tx):
            return 21_000

        def send_raw_transaction(self, raw):
            assert raw == b"signed-tx"
            return TxHash()

        def wait_for_transaction_receipt(self, *_args, **_kwargs):
            return {"status": 1, "blockNumber": 123}

    class FakeWeb3:
        HTTPProvider = staticmethod(lambda _url: object())
        to_checksum_address = staticmethod(lambda address: address)

        def __init__(self, _provider):
            self.eth = FakeEth()

        def is_connected(self):
            return self.eth.is_connected()

        def to_wei(self, amount, unit):
            assert unit == "gwei"
            return amount * 1_000_000_000

    monkeypatch.setattr(register_router, "REGISTERED_DIR", tmp_path / "registered")
    monkeypatch.setattr(register_router, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(uploads, "UPLOAD_DIR", tmp_path / "uploads")
    register_router.REGISTERED_DIR.mkdir()
    register_router.UPLOAD_DIR.mkdir()
    monkeypatch.setattr(register_router, "PRIVATE_KEY", "1" * 64)
    monkeypatch.setattr(register_router, "CONTRACT_ADDRESS", "0x" + "2" * 40)
    monkeypatch.setattr(register_router, "Web3", FakeWeb3)
    monkeypatch.setattr(register_router, "lookup_on_chain_by_manifest", lambda _hash: None)
    monkeypatch.setattr(register_router, "lookup_on_chain_by_phash", lambda _hash: None)
    monkeypatch.setattr(register_router, "compute_phash", lambda _path: "abcdef0123456789")
    monkeypatch.setattr(register_router, "_read_methodology_json", lambda _modality: {})
    monkeypatch.setattr(
        register_router,
        "run_verification",
        lambda *_args: DecisionResult(
            verdict=Verdict.LIKELY_REAL,
            confidence_score=0.1,
            reason="Detector result before signing.",
            c2pa_status=C2PAStatus.ABSENT,
            on_chain_match=False,
            registry_status="NOT_FOUND",
            signer_trust=SignerTrust.ABSENT.value,
            visual={"status": "ran", "score": 0.1, "verdict": "LIKELY_REAL"},
        ),
    )

    def fake_sign(source_path, output_path):
        Path(output_path).write_bytes(b"signed jpeg content")
        return {
            "success": True,
            "falcon_key_hash": "c" * 64,
            "manifest_hash": "b" * 64,
        }

    monkeypatch.setattr(register_router, "sign_and_embed_c2pa", fake_sign)

    client = TestClient(app, raise_server_exceptions=False)
    response = client.post(
        "/api/v1/register",
        files={"file": ("sample.jpg", b"source jpeg content", "image/jpeg")},
    )

    assert response.status_code == 200
    body = response.json()
    artifact_id = body["artifact_id"]
    assert body["media_download_url"] == f"/api/v1/registration/{artifact_id}/media"
    assert body["report_download_url"] == f"/api/v1/registration/{artifact_id}/report"
    media_response = client.get(body["media_download_url"])
    report_response = client.get(body["report_download_url"])
    assert media_response.status_code == 200
    assert media_response.content == b"signed jpeg content"
    assert report_response.status_code == 200
    assert report_response.content.startswith(b"%PDF")
    assert list((tmp_path / "uploads").iterdir()) == []
