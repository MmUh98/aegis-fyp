# Aegis

Aegis is a research prototype for verifying digital media authenticity. It combines content credentials, perceptual hashing, AI-based manipulation scoring, and on-chain registration into one project.

## Project Components

| Directory | Purpose | Main tools |
| --- | --- | --- |
| `frontend/` | React web interface | React, Vite |
| `contracts/` | On-chain content registry | Solidity, Hardhat, Polygon Amoy |
| `backend/spike_a/` | C2PA and Falcon verification experiments | Python, `c2pa-python`, Falcon |
| `backend/spike_b/` | Web3 integration experiment | Python, Web3.py |
| `backend/spike_c/` | AI verification with image and video inputs | PyTorch, Hugging Face Transformers, OpenCV |
| `backend/third_party/falcon_py/` | Vendored Falcon implementation | Python |
| `ml/` | Machine-learning workspace | Reserved for ML assets and experiments |
| `docs/` | Project documentation | Markdown |

## Requirements

- Python 3.12 or newer
- Node.js and npm
- `ffmpeg` and `ffprobe` (required for video analysis)
- A Polygon Amoy RPC endpoint for contract deployment
- A funded deployment wallet, if deploying to Amoy
- CUDA-compatible hardware is optional; Spike C falls back to CPU

## Frontend Setup

From the repository root, run the Vite app from the `frontend/` directory:

```bash
cd ~/aegis-fyp/frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173/`. The dashboard uses the backend at `http://127.0.0.1:8000` by default. To override it, create `frontend/.env` from [frontend/.env.example](frontend/.env.example) and set `VITE_API_URL`.

Other frontend commands:

```bash
npm run build
npm run lint
npm run preview
```

## Smart Contracts Setup

```bash
cd ~/aegis-fyp/contracts
npm install
npx hardhat compile
```

Deploy the optimized V2 registry to Polygon Amoy with:

```bash
npx hardhat run scripts/deploy_v2.js --network amoy
```

The `AegisRegistry` contract emits a `ContentRegistered` event containing:

- Creator address
- IPFS CID
- C2PA hash
- Perceptual hash
- Registration timestamp

Create a `.env` file in `contracts/` before deploying to Polygon Amoy:

```env
AMOY_RPC_URL=https://your-amoy-rpc-endpoint
PRIVATE_KEY=your_deployment_wallet_private_key
```

Never commit `.env` files, private keys, or other secrets.

## Backend Setup

Create or activate the shared virtual environment:

```bash
cd ~/aegis-fyp/backend
python -m venv .venv
source .venv/bin/activate
```

The production verification API uses the aggregate backend requirements file:

```bash
pip install -r requirements.txt
pip install -r requirements-ai.txt
PYTHONPATH=. uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Inference uses `AEGIS_DEVICE=auto` by default. Force CPU for reproducible testing with `AEGIS_DEVICE=cpu`, or set `AEGIS_DEVICE=cuda` to fail loudly when CUDA is unavailable.

The API is available at `http://127.0.0.1:8000/`, with interactive documentation at `http://127.0.0.1:8000/docs`.

Set `AEGIS_REGISTRY_V2_ADDRESS` and `AMOY_RPC_URL` for read-only registry lookups. Set `PRIVATE_KEY` as well to enable `POST /api/v1/register`; the backend wallet signs and broadcasts registration transactions, so a frontend wallet connection is optional.

Valid C2PA signatures are not automatically trusted. Configure an optional signer allowlist before demo use:

- `AEGIS_TRUSTED_SIGNER_CERT_SHA256`: comma-separated SHA-256 certificate fingerprints. c2pa-python 0.38.0 does not expose a stable leaf-certificate fingerprint in the inspected report, so Aegis currently exposes a stable composite fingerprint of issuer, common name, algorithm and serial number.
- `AEGIS_TRUSTED_SIGNER_ISSUERS`: comma-separated exact issuer names; matching is case-insensitive.

Both variables default to an empty allowlist. A signer is `TRUSTED_INTERNAL` only with cryptographically valid C2PA, an allowed signer, a valid Aegis Falcon assertion and a matching on-chain manifest/Falcon record. External valid signers run SigLIP-2 and are never labeled authenticated.

Registration policy:

- Trusted-internal and already registered uploads return `409`.
- Tampered or unreadable provenance returns `422`.
- External declarations of AI-generated content require the optional `allow_ai_generated=true` form field; the default is `false`.
- SigLIP-2 `LIKELY_FAKE` uploads return `422`.
- Absent C2PA plus a real or uncertain detector result may proceed.
- Detector or RPC failures return `503`; transaction build/revert/receipt failures return `502`; malformed signing output returns `422`.

The API exposes:

- `POST /api/v1/verify` for image and video verification
- `POST /api/v1/explain` for Grad-CAM explanations of the visual detector
- `POST /api/v1/report` for a server-generated PDF analysis report
- `POST /api/v1/register` for JPEG signing and Polygon Amoy anchoring
- `GET /api/v1/registration/{artifact_id}/media` to download the registered signed JPEG
- `GET /api/v1/registration/{artifact_id}/report` to download its registration PDF

Verification accepts images up to 15 MB and `.mp4`, `.mov`, and `.webm` videos up to 50 MB and 120 seconds. Video analysis samples visual frames and analyzes extracted speech when an audio track is present. Temporary media and analysis files are cleaned up after processing.

The explanation endpoint returns Grad-CAM visualizations for the analyzed image or up to three high-scoring video frames. The report endpoint re-analyzes the uploaded file and returns a PDF containing the server-computed result, available evidence, detector details, methodology, and limitations; the PDF is unsigned and informational. These endpoints use the same upload limits and clean up temporary files after processing. See [the explainability and report notes](docs/explainability-and-reports.md) for interpretation guidance and API details.

After a successful JPEG registration, the frontend offers downloads for the signed media and a PDF containing the pre-signing detector assessment plus the Polygon Amoy registration transaction and hashes. The signed JPEG and its report metadata are stored under `backend/registered_media/`; the testnet stores only registration metadata/hashes, not the media. These download links are served by this backend instance and are not a durable cloud backup.

The AI dependencies are separate because PyTorch is large:

```bash
pip install -r requirements-ai.txt
```

Install each spike's dependencies from its own directory:

```bash
cd spike_a
pip install -r requirements.txt

cd ../spike_b
pip install -r requirements.txt

cd ../spike_c
pip install -r requirements.txt
```

### Spike C: Multimodal AI Verification

The production Layer 3 detector loads the fine-tuned `google/siglip2-base-patch16-224` visual model and the verified `Hemgg/Deepfake-audio-detection` speech model at API startup. Missing or mismatched visual weights fail startup; missing or invalid audio metadata disables only the audio modality and is logged.

The required audio label mapping is recorded in `backend/spike_c/models/wav2vec2-audio/audio_meta.json`. The supplied mapping was empirically verified against `real.wav` and `fake.wav`; model weights remain ignored and must be provisioned separately.

The multimodal API accepts images up to 15 MB and videos (`.mp4`, `.mov`, `.webm`) up to 50 MB and 120 seconds. Audio analysis uses the current Wav2Vec2 baseline in 4-second windows with 2-second overlap and detects synthetic speech only; it does not detect lip-sync or face-swap manipulation.

Install ffmpeg on Ubuntu if it is unavailable:

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg
```

Run the legacy Spike C benchmark with:

```bash
cd backend/spike_c
python spike_c_siglip2.py
```

The module can:

- Score a PIL image with `calculate_deepfake_score()`
- Extract a frame from an MP4 with `extract_frame_from_video()`
- Use CUDA when available, or CPU otherwise

The first inference run downloads and caches the model locally. Detector scores are uncalibrated evidence, not proof of manipulation.

The audio detector identifies synthetic speech such as TTS or voice cloning. It does not detect lip-sync or face-swap manipulation. When both detectors run, a `LIKELY_FAKE` result from either modality flags the file; detector failures never produce `LIKELY_REAL`.

For a deployment smoke test, run the detector memory utility with a local video:

```bash
python scripts/check_vram.py /path/to/video.mp4
```

## Repository Structure

```text
Aegis/
├── backend/
│   ├── app/
│   ├── scripts/
│   ├── tests/
│   ├── spike_a/
│   ├── spike_b/
│   ├── spike_c/
│   └── third_party/falcon_py/
├── contracts/
│   ├── contracts/AegisRegistry.sol
│   ├── contracts/AegisRegistryV2.sol
│   └── scripts/deploy_v2.js
├── docs/
├── frontend/
├── ml/
├── package-lock.json
├── pyrightconfig.json
└── README.md
```

## Development Notes

This repository contains experimental spikes rather than a single production service. Interfaces between the frontend, Python verification layers, and blockchain registry may change as the prototype evolves.

Generated directories such as Python virtual environments, Node dependencies, Hardhat artifacts, model caches, and local environment files should not be committed.
