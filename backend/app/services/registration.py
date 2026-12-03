from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def get_transaction_fees(w3: Any) -> tuple[int, int]:
    """Return (max_fee_per_gas, priority_fee_per_gas) for an EIP-1559 transaction."""
    priority_fee = w3.to_wei(30, "gwei")
    try:
        fee = w3.eth.fee_history(1, "latest", [50])
        base_fees = fee.get("baseFeePerGas") if hasattr(fee, "get") else getattr(fee, "baseFeePerGas", None)
        if not isinstance(base_fees, (list, tuple)) or not base_fees:
            raise ValueError("fee_history did not return baseFeePerGas")
        base_fee = base_fees[-1]
        if base_fee is None:
            raise ValueError("fee_history returned no usable base fee")
        base_fee = int(base_fee)
        max_fee = base_fee * 2 + priority_fee
        return max_fee, priority_fee
    except Exception:
        return int(w3.eth.gas_price) * 2 + priority_fee, priority_fee


def signed_transaction_raw_bytes(signed_transaction: Any) -> bytes:
    """Support Web3.py versions exposing either raw transaction attribute spelling."""
    raw_transaction = getattr(signed_transaction, "raw_transaction", None)
    if raw_transaction is None:
        raw_transaction = getattr(signed_transaction, "rawTransaction", None)
    if not isinstance(raw_transaction, (bytes, bytearray)):
        raise TypeError("Signed transaction does not expose raw transaction bytes")
    return bytes(raw_transaction)


def sign_and_embed_c2pa(source_path: str, output_path: str) -> dict[str, Any]:
    """Create the Spike A Falcon assertion and embed it in a signed JPEG."""
    from spike_a import spike_a_falcon_c2pa as spike_a

    source = Path(source_path)
    output = Path(output_path)
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    secret_key, verification_key = spike_a.FALCON.keygen()
    try:
        payload = spike_a.build_payload(verification_key, source_sha256)
        signature = spike_a.FALCON.sign(secret_key, payload)
    finally:
        del secret_key

    assertion = {
        "alg": "Falcon-512",
        "vk_b64": spike_a.b64e(verification_key),
        "payload_b64": spike_a.b64e(payload),
        "sig_b64": spike_a.b64e(signature),
    }
    spike_a.sign_with_c2pa(source, output, assertion, None)
    report = spike_a.read_report(output)
    manifest = spike_a.active_manifest(report)
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")

    return {
        "success": True,
        "falcon_key_hash": hashlib.sha256(verification_key).hexdigest(),
        "manifest_hash": hashlib.sha256(manifest_bytes).hexdigest(),
    }
