from __future__ import annotations

import os
import uuid
import logging
from pathlib import Path

from dotenv import load_dotenv
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from web3 import Web3

from app.schemas.registration import RegistrationResponse
from app.services.fingerprint import compute_phash
from app.services.registration import (
    get_transaction_fees,
    sign_and_embed_c2pa,
    signed_transaction_raw_bytes,
)
from app.services.verification import run_verification
from app.services.chain_client import lookup_on_chain_by_manifest, lookup_on_chain_by_phash
from app.services.trust_policy import SignerTrust

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

router = APIRouter(prefix="/api/v1", tags=["Registration"])
logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parents[2]
UPLOAD_DIR = BACKEND_DIR / "secure_temp_uploads"
REGISTERED_DIR = BACKEND_DIR / "registered_media"
UPLOAD_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
REGISTERED_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg"}
ALLOWED_CONTENT_TYPES = {"image/jpeg"}
MAX_FILE_SIZE = 50 * 1024 * 1024
RPC_URL = os.getenv("AMOY_RPC_URL", "https://polygon-amoy.drpc.org")
PRIVATE_KEY = os.getenv("PRIVATE_KEY")
CONTRACT_ADDRESS = os.getenv("AEGIS_REGISTRY_V2_ADDRESS")

V2_ABI = [
    {
        "inputs": [
            {"internalType": "string", "name": "falconKeyHash", "type": "string"},
            {"internalType": "string", "name": "manifestHash", "type": "string"},
            {"internalType": "string", "name": "pHash", "type": "string"},
        ],
        "name": "registerContent",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function",
    }
]


@router.post("/register", response_model=RegistrationResponse)
def register_media(
    file: UploadFile = File(...),
    allow_ai_generated: bool = Form(False),
) -> RegistrationResponse:
    correlation_id = uuid.uuid4().hex[:12]
    if not PRIVATE_KEY or not CONTRACT_ADDRESS:
        missing = "PRIVATE_KEY" if not PRIVATE_KEY else "AEGIS_REGISTRY_V2_ADDRESS"
        logger.error("Registration configuration missing %s; correlation_id=%s", missing, correlation_id)
        raise HTTPException(status_code=500, detail="Server registration configuration is incomplete")

    filename = file.filename or ""
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS or file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Registration currently supports JPEG uploads only")

    safe_id = uuid.uuid4().hex
    temp_input_path = UPLOAD_DIR / f"{safe_id}_raw{extension}"
    output_signed_path = REGISTERED_DIR / f"{safe_id}_signed{extension}"

    try:
        size = 0
        with temp_input_path.open("xb") as output:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_FILE_SIZE:
                    raise HTTPException(status_code=413, detail="File size exceeds 50 MB")
                output.write(chunk)

        try:
            verification = run_verification(str(temp_input_path), extension)
        except Exception:
            logger.exception("Detector or verification unavailable during registration; correlation_id=%s", correlation_id)
            raise HTTPException(
                status_code=503,
                detail="Media verification is unavailable; registration was not performed.",
            )

        if verification is None:
            raise HTTPException(status_code=422, detail="Media verification returned no usable result.")
        try:
            signer_trust = verification.signer_trust
            declared_ai_generated = bool(verification.declared_ai_generated)
            verdict = verification.verdict.value if hasattr(verification.verdict, "value") else str(verification.verdict)
        except Exception:
            raise HTTPException(status_code=422, detail="Media verification returned malformed output.")

        if signer_trust == SignerTrust.TRUSTED_INTERNAL.value:
            raise HTTPException(status_code=409, detail="This trusted Aegis media is already registered.")
        if signer_trust in {"INVALID_OR_TAMPERED", "UNREADABLE"}:
            raise HTTPException(
                status_code=422,
                detail="The upload cannot be registered while its provenance is invalid or unreadable.",
            )
        if signer_trust == SignerTrust.EXTERNAL_VALID.value and declared_ai_generated and not allow_ai_generated:
            raise HTTPException(
                status_code=409,
                detail="The file declares AI generation by an external tool. Explicit confirmation is required.",
            )

        visual = verification.visual or {}
        visual_status = visual.get("status") if isinstance(visual, dict) else None
        if visual_status in {"error", "disabled"} or (visual_status == "ran" and verdict == "LIKELY_FAKE"):
            if visual_status in {"error", "disabled"}:
                raise HTTPException(
                    status_code=503,
                    detail="The visual detector is unavailable; registration was not performed.",
                )
            raise HTTPException(status_code=422, detail="The detector flagged the media as likely fake.")
        if verdict == "LIKELY_FAKE":
            raise HTTPException(status_code=422, detail="The detector flagged the media as likely fake.")

        c2pa_result = sign_and_embed_c2pa(str(temp_input_path), str(output_signed_path))
        if not c2pa_result.get("success"):
            raise HTTPException(
                status_code=500,
                detail="C2PA signing failed.",
                headers={"X-Aegis-Correlation-ID": correlation_id},
            )

        manifest_hash = c2pa_result.get("manifest_hash")
        falcon_key_hash = c2pa_result.get("falcon_key_hash")
        if not isinstance(manifest_hash, str) or not isinstance(falcon_key_hash, str):
            raise HTTPException(
                status_code=422,
                detail="C2PA signing produced malformed verification output.",
                headers={"X-Aegis-Correlation-ID": correlation_id},
            )
        if lookup_on_chain_by_manifest(manifest_hash) is not None:
            raise HTTPException(status_code=409, detail="This manifest is already registered.")

        phash = compute_phash(str(output_signed_path))
        if lookup_on_chain_by_phash(phash) is not None:
            raise HTTPException(status_code=409, detail="This perceptual fingerprint is already registered.")

        w3 = Web3(Web3.HTTPProvider(RPC_URL))
        if not w3.is_connected():
            raise HTTPException(status_code=503, detail="Polygon Amoy RPC is unreachable.")

        account = w3.eth.account.from_key(PRIVATE_KEY)
        contract = w3.eth.contract(address=Web3.to_checksum_address(CONTRACT_ADDRESS), abi=V2_ABI)
        nonce = w3.eth.get_transaction_count(account.address)
        max_fee, priority_fee = get_transaction_fees(w3)
        tx = contract.functions.registerContent(
            falcon_key_hash, manifest_hash, phash
        ).build_transaction(
            {
                "from": account.address,
                "nonce": nonce,
                "chainId": 80002,
                "maxFeePerGas": max_fee,
                "maxPriorityFeePerGas": priority_fee,
            }
        )
        tx["gas"] = (w3.eth.estimate_gas(tx) * 110) // 100
        signed_tx = w3.eth.account.sign_transaction(tx, private_key=PRIVATE_KEY)
        tx_hash = w3.eth.send_raw_transaction(signed_transaction_raw_bytes(signed_tx))
        receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=120)
        if receipt["status"] != 1:
            raise HTTPException(status_code=502, detail="Registration transaction failed on-chain")

        tx_hex = tx_hash.hex()
        return RegistrationResponse(
            success=True,
            filename=filename,
            falcon_key_hash=c2pa_result["falcon_key_hash"],
            manifest_hash=c2pa_result["manifest_hash"],
            phash=phash,
            tx_hash=tx_hex,
            block_number=int(receipt["blockNumber"]),
            explorer_url=f"https://amoy.polygonscan.com/tx/{tx_hex}",
            message="Content successfully signed, fingerprinted, and anchored on Polygon Amoy.",
            signer_trust=signer_trust,
            declared_ai_generated=declared_ai_generated,
            detector_verdict=verdict,
        )
    except HTTPException:
        output_signed_path.unlink(missing_ok=True)
        raise
    except Exception as error:
        output_signed_path.unlink(missing_ok=True)
        name = type(error).__name__.casefold()
        text = str(error).casefold()
        logger.exception("Registration pipeline failed; correlation_id=%s", correlation_id)
        if "timeout" in name or "timeout" in text or "timeexhausted" in name:
            raise HTTPException(status_code=502, detail="The on-chain registration receipt timed out.") from None
        if "revert" in name or "revert" in text or "contractlogic" in name:
            raise HTTPException(status_code=502, detail="The on-chain transaction could not be completed.") from None
        if "connection" in name or "provider" in name or "network" in text or "rpc" in text:
            raise HTTPException(status_code=503, detail="Polygon Amoy RPC is unavailable.") from None
        raise HTTPException(
            status_code=500,
            detail="Registration could not be completed.",
            headers={"X-Aegis-Correlation-ID": correlation_id},
        ) from None
    finally:
        file.file.close()
        temp_input_path.unlink(missing_ok=True)
