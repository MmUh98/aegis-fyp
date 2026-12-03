# Aegis Project Context

## 1. Project purpose

Aegis is a research prototype for digital-media provenance and manipulation assessment. It combines:

1. C2PA content credentials.
2. A Falcon-512 custom assertion inside a C2PA manifest.
3. Perceptual image hashing.
4. Polygon Amoy registry lookups.
5. Fine-tuned SigLIP-2 visual deepfake detection.
6. Wav2Vec2 synthetic-speech detection.
7. A React dashboard for verification and registration.

The system is evidence-oriented, not a single authenticity oracle. A valid registered provenance record is stronger evidence than an AI detector score, and detector outputs are explicitly treated as uncalibrated evidence.

## 2. Repository layout

- `frontend/`: React 19 + Vite dashboard.
- `backend/app/`: FastAPI verification and registration API.
- `backend/spike_a/`: Falcon-512 and C2PA feasibility implementation.
- `backend/spike_b/`: standalone Web3 experiment.
- `backend/spike_c/`: visual/audio detectors and media processing.
- `backend/third_party/falcon_py/`: vendored Falcon implementation.
- `backend/tests/`: pytest coverage for the API, visual detector, audio, and fusion.
- `backend/scripts/`: VRAM and audio evaluation utilities.
- `contracts/`: Solidity contracts and Hardhat scripts.
- `docs/`: project-level documentation.
- `ml/`: reserved machine-learning workspace.
- `README.md`: setup and usage overview.

Generated and dependency directories such as `backend/.venv/`, `frontend/node_modules/`, `frontend/dist/`, `contracts/node_modules/`, `contracts/artifacts/`, `contracts/cache/`, model checkpoints, reports, and environment files are not source of truth.

## 3. System architecture

```text
React/Vite frontend
        |
        | multipart HTTP
        v
FastAPI backend
        |
        +--> C2PA reader / Falcon assertion verifier
        |
        +--> perceptual hash
        |
        +--> Polygon Amoy RPC / AegisRegistryV2
        |
        +--> SigLIP-2 visual detector
        |
        +--> Wav2Vec2 audio detector

Registration path
JPEG -> Falcon key/signature -> C2PA ES256 manifest -> pHash -> Polygon transaction
```

The frontend does not sign registration transactions. It can optionally connect a browser wallet, but the backend wallet is what builds and broadcasts the registration transaction.

## 4. Verification API

### FastAPI entry point

`backend/app/main.py` creates the FastAPI application and loads both detector families during application lifespan startup.

- API title: `Aegis Media Provenance API`
- Version: `2.0.0`
- `GET /`: service identity.
- `GET /health`: health status.
- `POST /api/v1/verify`: verify an image or video.
- `POST /api/v1/register`: sign and register a JPEG.

Interactive API documentation is served at `/docs`.

### Supported verification inputs

Images:

- `.jpg`, `.jpeg`
- `.png`
- `.webp`
- Maximum 15 MB

Videos:

- `.mp4`
- `.mov`
- `.webm`
- Maximum 50 MB
- Maximum 120 seconds

Uploads are written to `secure_temp_uploads/` using a UUID and removed in a `finally` block after processing.

### Verification evidence precedence

For an image, verification checks evidence in this order:

1. Compute perceptual hash.
2. Read and validate C2PA.
3. Look up the C2PA manifest hash on-chain.
4. If no manifest match exists, look up the perceptual hash on-chain.
5. If C2PA is absent and there is no registry match, run AI detectors.

For a video:

- C2PA and registry lookup are not applicable.
- The file is processed directly by the visual and optional audio detectors.

The precedence is implemented explicitly in `backend/app/main.py` and is also covered by tests proving that C2PA or registry matches skip AI analysis.

### Trust and routing policy

A cryptographically valid C2PA signature is not automatically trusted. `SignerTrust` distinguishes `TRUSTED_INTERNAL`, `EXTERNAL_VALID`, `INVALID_OR_TAMPERED`, `ABSENT`, and `UNREADABLE`.

Only `TRUSTED_INTERNAL` skips SigLIP-2. A trusted internal result requires: valid C2PA cryptography, an allowlisted signer fingerprint or issuer, a valid Aegis Falcon assertion, and matching manifest/Falcon values in the on-chain registry. External signatures remain external, are surfaced with signer identity and declaration metadata, and run SigLIP-2. Tampered, unreadable, and absent provenance also route through SigLIP-2. An absent C2PA manifest with a matching registered pHash is retained as `PROVENANCE_STRIPPED` and does not add a detector call, as the provenance match is sufficient under the existing precedence rule.

Configure `AEGIS_TRUSTED_SIGNER_CERT_SHA256` or `AEGIS_TRUSTED_SIGNER_ISSUERS` (comma-separated) to authorize signers. Both default to empty, so nothing is trusted by default. c2pa-python 0.38.0 does not expose a leaf certificate fingerprint in its report, so the backend uses a stable SHA-256 composite of issuer, common name, algorithm, and serial number when no leaf fingerprint is available.

Registration rejects trusted-internal duplicates, tampered/unreadable provenance, likely-fake detector outcomes, and external declared-AI uploads unless `allow_ai_generated=true` is explicitly supplied. Detector unavailable errors return 503 rather than silently allowing registration.

## 5. C2PA and Falcon provenance

### Falcon implementation

`backend/spike_a/spike_a_falcon_c2pa.py` is the core hybrid-signing implementation.

For every registration:

1. A new Falcon-512 secret/verification key pair is generated.
2. The secret key is deleted after signing and is never persisted.
3. A JSON payload is signed. It includes:
   - protocol version
   - algorithm
   - author field
   - creation timestamp
   - source SHA-256
   - SHA-256 of the verification key
4. The verification key, payload, and signature are embedded in a C2PA custom assertion:
   `com.aegis.falcon512`
5. The C2PA claim itself is signed with an ES256 test certificate.

This is hybrid signing: C2PA uses ES256 for the claim, while Falcon-512 signs the Aegis custom assertion.

`backend/app/services/registration.py` wraps this logic for the production registration endpoint.

### C2PA verification

`backend/app/services/c2pa_service.py` uses `c2pa-python` to read a file and reports:

- `VALID`
- `TAMPERED`
- `ABSENT`

A manifest with validation errors or hash mismatch codes is treated as `TAMPERED`. Missing manifests are `ABSENT`. The custom Falcon assertion is independently decoded and verified.

The manifest hash is a SHA-256 of canonical JSON produced from the active C2PA manifest.

## 6. Perceptual fingerprints

`backend/app/services/fingerprint.py` wraps perceptual hashing:

- Images use Pillow plus `imagehash.phash`.
- Videos sample five frame positions and use the middle valid frame's pHash.
- Hamming distance is calculated through the imagehash library.

For the decision engine, a Hamming distance of 10 or less is used as a provenance-strip match threshold.

The pHash lookup is exact at the contract level; Hamming distance is only calculated after a candidate record is returned.

## 7. Polygon registry

### V2 contract

`contracts/contracts/AegisRegistryV2.sol` stores:

- creator address
- Falcon verification-key hash
- C2PA manifest hash
- perceptual hash
- registration timestamp

Mappings exist for both pHash and manifest hash. The contract exposes:

- `registerContent(...)`
- `getRecordByManifestHash(...)`
- `getRecordByPHash(...)`
- `ContentRegistered(...)`

The first contract in `AegisRegistry.sol` is a legacy event-only registry. The API and deployment scripts use V2.

### Chain configuration

Default RPC:

- `https://polygon-amoy.drpc.org`
- chain ID: `80002`

Environment variables:

- `AEGIS_REGISTRY_V2_ADDRESS`: deployed V2 contract address.
- `AMOY_RPC_URL`: Polygon Amoy RPC endpoint.
- `PRIVATE_KEY`: backend registration wallet private key.

`PRIVATE_KEY` is only required by `POST /api/v1/register`. Read-only verification can operate without it.

Never commit `.env`, private keys, or wallet secrets.

### Deployment

The supported deployment script is:

```bash
cd contracts
npx hardhat compile
npx hardhat run scripts/deploy_v2.js --network amoy
```

The result should be copied into the backend environment as `AEGIS_REGISTRY_V2_ADDRESS`.

## 8. JPEG registration flow

`POST /api/v1/register` is implemented in `backend/app/routers/register.py`.

Registration requirements:

- JPEG only (`.jpg` or `.jpeg`)
- Maximum 50 MB
- Server configuration must contain `PRIVATE_KEY` and `AEGIS_REGISTRY_V2_ADDRESS`

The pipeline:

1. Stream the upload into `secure_temp_uploads/`.
2. Generate a Falcon key pair and embed the signed C2PA assertion.
3. Write the signed JPEG to `registered_media/`.
4. Compute the pHash of the signed JPEG.
5. Connect to Polygon Amoy.
6. Estimate and send a V2 `registerContent(...)` transaction.
7. Wait for the transaction receipt.
8. Return the key hash, manifest hash, pHash, transaction hash, block number, and PolygonScan URL.

On success, the response also includes a random artifact ID and download URLs for the signed JPEG and a registration PDF. The backend stores the signed JPEG plus server-generated report metadata in `registered_media/`; the PDF includes the original detector assessment and confirmed Amoy transaction details. These files are local to the backend host; the contract does not store media bytes.

The frontend registration view requires a creator/rights-holder checkbox and does not create a wallet transaction itself.

## 9. Decision engine

`backend/app/services/decide.py` defines the response model and deterministic provenance verdicts.

Primary verdicts:

- `VERIFIED_AUTHENTIC`
- `SIGNED_UNVERIFIED_SIGNER`
- `TAMPERED`
- `PROVENANCE_STRIPPED`
- `LIKELY_REAL`
- `LIKELY_FAKE`
- `UNCERTAIN`
- `INCONCLUSIVE`

Decision behavior:

- C2PA tampering overrides other signals.
- Valid C2PA plus matching on-chain Falcon key and manifest means `VERIFIED_AUTHENTIC`.
- Valid C2PA without a registry match means `SIGNED_UNVERIFIED_SIGNER`.
- C2PA absent plus close pHash match means `PROVENANCE_STRIPPED`.
- C2PA absent and no registry match falls back to AI.
- AI errors and invalid scores become `INCONCLUSIVE`.

A registration proves that a rights holder registered the asset. It does not prove that the media was authentic or that later modifications are harmless.

## 10. Visual detector

`backend/spike_c/evaluator.py` contains the production visual integration.

### Model bundle

Required files:

- `backend/spike_c/models/siglip2_base/vision_finetuned_tensors.pt`
- `backend/spike_c/models/siglip2_base/head.pt`
- `backend/spike_c/models/siglip2_base/aegis_meta.json`

The weights are intentionally ignored by Git and must be copied to a deployment machine.

The bundle uses:

- Base model: `google/siglip2-base-patch16-224`
- Fine-tuned vision tower
- MLP classification head
- Contract version `1`
- 224 x 224 face crop
- JPEG round-trip preprocessing

Startup raises an error when visual weight files are missing or mismatched. This is intentional fail-fast behavior.

### Image behavior

For images:

1. Validate and convert the image to RGB.
2. Detect a face with MTCNN when available; fall back to OpenCV Haar detection.
3. Crop around the largest detected face or centre-crop if none is detected.
4. Resize and JPEG-round-trip the crop.
5. Score with the fine-tuned SigLIP-2 head.

### Video behavior

Video processing is in `backend/spike_c/media_utils.py` and uses `ffprobe` and `ffmpeg`.

- Extract eight uniformly distributed frames.
- Score each frame.
- Aggregate the highest three frame scores using their mean.
- Use face-crop preprocessing for each frame.

The visual result contains:

- aggregated score
- verdict
- threshold
- uncertain margin
- number of frames
- per-frame scores

## 11. Audio detector

`backend/spike_c/audio_evaluator.py` loads:

- Model: `Hemgg/Deepfake-audio-detection`
- Architecture: Wav2Vec2 audio classification
- Fixed revision: `0d75271368ef2c7efd14831dc503c431f6aab0eb`
- Metadata: `backend/spike_c/models/wav2vec2-audio/audio_meta.json`

The metadata empirically verifies label index `0` as fake on the supplied real/fake WAV samples.

Runtime behavior:

- Convert extracted audio to 16 kHz mono.
- Skip windows below 2 seconds or with RMS below `0.005`.
- Use 4-second windows with 2-second overlap.
- Batch up to eight windows.
- Aggregate the highest two window scores with a mean.
- Return per-window scores for UI timelines.

The audio threshold has `calibration_status: "none"` and is not considered calibrated. A missing or invalid audio metadata file disables only the audio modality and the API continues.

The audio detector targets synthetic speech. It does not detect:

- lip-sync mismatch
- face swaps where original speech remains
- real-person voice dubbing
- audio/video synchronization problems

## 12. Multimodal fusion

`evaluator.fuse_modalities()` implements OR fusion:

- Any modality verdict of `LIKELY_FAKE` produces `LIKELY_FAKE`.
- Otherwise, any uncertainty or modality failure produces `UNCERTAIN`.
- Only complete non-failure results of `LIKELY_REAL` produce `LIKELY_REAL`.
- If no modality ran, the result is `INCONCLUSIVE`.

This is fail-open for fake detection and fail-closed for confidence: if either detector fails or is uncertain, the fused result does not become strongly real.

The response includes:

- `fusion_rule`: `OR_FAIL_CLOSED`
- `triggered_by`
- `visual`
- `audio`
- `diagnosis`
- `audio_assessed`
- media duration

Optional diagnoses:

- `Authentic`: visual real + audio real
- `Audio Substitution`: visual real + audio fake
- `AI Visual`: visual fake + audio real
- `Full Deepfake`: visual fake + audio fake

The graded verdict remains the source of truth; diagnosis is null when required modality data is unknown or uncertain.

## 13. Frontend

The frontend is React with Vite and Tailwind CSS.

Main entry:

- `frontend/src/main.jsx`
- `frontend/src/App.jsx`

### Frontend components

- `Navbar.jsx`: navigation and optional MetaMask connection.
- `VerifyView.jsx`: upload, verification, evidence layers, and detector breakdown.
- `RegisterView.jsx`: JPEG registration and rights-holder confirmation.
- `DropZone.jsx`: drag/drop and file validation.
- `AudioTimeline.jsx`: per-window audio-score visualization.
- `DiagnosisBadge.jsx`: human-readable modality diagnosis.
- `VerdictBadge.jsx`: provenance/detection verdict label.
- `services/api.js`: Axios API calls and response normalization.

The frontend API base URL defaults to `http://127.0.0.1:8000`. Override it with:

```env
VITE_API_URL=http://127.0.0.1:8000
```

Browser wallet connection is optional. The backend registration wallet performs and signs the on-chain registration.

## 14. Environment and runtime

Backend requirements:

- Python 3.12 or newer.
- `backend/requirements.txt` for API, Web3, C2PA, hashing, and media dependencies.
- `backend/requirements-ai.txt` for PyTorch and Transformers.
- `ffmpeg` and `ffprobe`.

Frontend requirements:

- Node.js and npm.

Contracts requirements:

- Node.js and npm.
- Hardhat.

Device selection is in `backend/spike_c/device.py`:

- `AEGIS_DEVICE=auto`: CUDA when usable, otherwise CPU.
- `AEGIS_DEVICE=cpu`: force CPU.
- `AEGIS_DEVICE=cuda`: fail when CUDA is unavailable.

Other backend environment variables:

- `AEGIS_CORS_ORIGINS`
- `AEGIS_UPLOAD_DIR`
- `VITE_API_URL`
- `AMOY_RPC_URL`
- `AEGIS_REGISTRY_V2_ADDRESS`
- `PRIVATE_KEY`

## 15. Common commands

### Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-ai.txt
PYTHONPATH=. uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
npm run build
npm run lint
npm run preview
```

### Contracts

```bash
cd contracts
npm install
npx hardhat compile
npx hardhat run scripts/deploy_v2.js --network amoy
```

### Tests

```bash
cd backend
PYTHONPATH=. pytest -q
```

Primary tests are in:

- `backend/tests/test_spike_c_evaluator.py`
- `backend/tests/test_spike_c_multimodal.py`

Additional utilities:

```bash
cd backend
python scripts/check_vram.py /path/to/video.mp4
python scripts/eval_audio.py --model-id Hemgg/Deepfake-audio-detection --revision 0d75271368ef2c7efd14831dc503c431f6aab0eb --data-dir sample_data/audio --window 4 --hop 2 --out reports
```

## 16. Experimental spikes and legacy code

The repository contains three experimental tracks:

- Spike A: Falcon-512 plus C2PA signing and tamper tests.
- Spike B: standalone Web3 registration and event demonstration.
- Spike C: visual, audio, and multimodal prototype code.

The production API imports Spike C modules directly and wraps Spike A functions through backend services. Spike B is not the main registration implementation.

`backend/spike_c/spike_c_siglip2.py` is a legacy zero-shot SigLIP-2 benchmark and should not be confused with the fine-tuned production visual bundle.

## 17. Model limitations and caveats

The visual metadata reports test-video metrics, including test AUC `0.9258`, but model scores remain research evidence rather than forensic proof.

The visual detector can be affected by:

- compression
- downscaling
- blur
- face detection quality
- domain shift
- framing and crop choices

The audio evaluation set is small: five real and five fake clips. It is not enough to claim calibrated accuracy or a false-positive rate.

The audio baseline also has loudness/source confounding risks. It should not be deployed with stronger claims until evaluated on a larger representative dataset.

The repository documentation calls out a deviation from FE-1: the current audio implementation is Wav2Vec2, not WavLM/AASIST. A WavLM/AASIST candidate was investigated but not adopted because of custom-code, license, and checkpoint-size concerns.

## 18. Security and secret handling

- Never expose `PRIVATE_KEY` to the frontend.
- Do not commit `.env` files or private keys.
- Keep uploaded files in temporary storage and remove them after processing.
- Registration output signed media remains in `registered_media/`; this directory is application data, not transient verification state.
- The Falcon secret key is generated in memory and deleted after signing.
- RPC and contract failures should remain explicit; the API should not silently turn chain lookup failures into proof.
- Registration currently relies on the backend for signing and transaction broadcasting.

## 19. Development conventions

- Use FastAPI Pydantic models for API response shapes.
- Keep deterministic verdict logic in `backend/app/services/decide.py`, without I/O.
- Preserve C2PA and registry precedence; AI fallback should run only when neither has resolved the file.
- Valid C2PA is never synonymous with trust: use `SignerTrust` and the environment allowlists before routing a result as internal.
- Provenance reader exceptions must be represented as `UNREADABLE`, not silently as `ABSENT`.
- Registration must enforce duplicate, tampered, declared-AI, fake-detector, and detector-unavailable policies.
- Never turn detector failures into `LIKELY_REAL`.
- Keep detector thresholds and label mappings in metadata or explicit metadata-backed code.
- Keep temporary media cleanup in `finally` or bounded temporary directories.
- Use existing pytest patterns and monkeypatching for precedence and failure behavior.
- Preserve the distinction between "registered", "signed", "tampered", "stripped", "likely fake", and "authentic".

## 20. Main implementation entry points

| Concern | Main files |
| --- | --- |
| API startup and verify endpoint | `backend/app/main.py` |
| Registration endpoint | `backend/app/routers/register.py` |
| Deterministic provenance decisions | `backend/app/services/decide.py` |
| C2PA/Falcon verification | `backend/app/services/c2pa_service.py` |
| Falcon/C2PA registration signing | `backend/app/services/registration.py` |
| On-chain lookups | `backend/app/services/chain_client.py` |

## 21. Remaining open issues

- D-07 is partially addressed: c2pa-python reader failures are distinguishable from absent manifests and are visible in verification results; downstream RPC lookup failures still require careful operator monitoring.
- `AegisRegistryV2.registerContent` overwrites existing records for both pHash and manifest hash mappings. The backend now performs duplicate pre-checks, but contract-level first-writer-wins protection is still recommended for production.
- c2pa-python 0.38.0 does not provide a leaf-certificate fingerprint in the inspected report. The fallback is a stable SHA-256 composite of issuer, common name, algorithm, and serial number; a future leaf-certificate binding should use a real X.509 certificate SHA-256 fingerprint.
- The SigLIP-2 checkpoint revision is not cryptographically pinned in the bundle metadata and should be pinned before the 19 Dec demo.
| Perceptual hashes | `backend/app/services/fingerprint.py` |
| Visual model and multimodal fusion | `backend/spike_c/evaluator.py` |
| Audio model | `backend/spike_c/audio_evaluator.py` |
| ffprobe/ffmpeg processing | `backend/spike_c/media_utils.py` |
| React application | `frontend/src/App.jsx` |
| Frontend API client | `frontend/src/services/api.js` |
| V2 Solidity registry | `contracts/contracts/AegisRegistryV2.sol` |
| V2 deployment | `contracts/scripts/deploy_v2.js` |

