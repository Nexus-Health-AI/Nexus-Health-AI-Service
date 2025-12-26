# HMS AI Analysis Service

FastAPI service for medical report summarization and chest X-ray analysis.

## Features
- Text summarization (Hugging Face)
- Specialist recommendation (zero-shot classification)
- Chest X-ray inference (torchxrayvision)

## Setup
Create a `.env` file:
```bash
cp .env.example .env
```
Then edit `.env`:
```
HF_API_TOKEN=hf_your_token_here
```

Optional overrides:
```
HF_SUMMARY_MODEL=sshleifer/distilbart-cnn-12-6
HF_ZERO_SHOT_MODEL=facebook/bart-large-mnli
HF_CAPTION_MODEL=Salesforce/blip-image-captioning-large
XRAY_MODEL_WEIGHTS=densenet121-res224-all
```

## Install
GPU (CUDA 12.1 example):
```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

CPU-only:
```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## Run
```bash
uvicorn main:app --reload --port 8001
```

## Endpoints
- `POST /analyze` (multipart)
- `GET /health`

## Notes
- First X-ray request downloads weights to:
  `~/.torchxrayvision/models_data/`
- If weights download is corrupted, delete the file and retry.
- Outputs are not medical diagnoses; always review with a clinician.
