from typing import Optional

from pydantic import BaseModel


class RegistrationResponse(BaseModel):
    success: bool
    filename: str
    falcon_key_hash: str
    manifest_hash: str
    phash: str
    tx_hash: str
    block_number: int
    explorer_url: str
    message: str
    signer_trust: Optional[str] = None
    declared_ai_generated: Optional[bool] = None
    detector_verdict: Optional[str] = None
    artifact_id: Optional[str] = None
    media_download_url: Optional[str] = None
    report_download_url: Optional[str] = None
