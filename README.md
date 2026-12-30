# ShopSmart Retail — AI-Powered Product Classification & Catalog Intelligence Platform

**Client:** ShopSmart Retail (Delhi, India | Retail Scale-up, 200–1,000 employees)  
**Project:** CYNARIS AI/ML Client Project (4 Weeks)  
**Stack:** Python 3.10.11 · PyTorch (CPU) · Transformers · scikit-learn · FastAPI · Flask (optional adapter) · Next.js 15 · React 19 · TypeScript · Tailwind CSS v4 · SQLite

---

## Overview

ShopSmart Retail classifies e-commerce products into **12 retail categories** from product titles and optional descriptions, backed by a leakage-free product-family split across the client-provided 5,000-row catalog.

- **Leakage-free evaluation:** 120 repeated product families (×7 variants each) grouped and split into fixed 60/20/20 stratified partitions (`seed=42`): Train `3,010` rows (`72` families), Validation `994` rows (`24` families), Test `996` rows (`24` families). Zero title, description, or family overlap verified across splits.
- **Dual-mode production classifier (`shopsmart-bge-small-hybrid-v1`):** Combines frozen `BAAI/bge-small-en-v1.5` semantic embeddings, Logistic Regression probabilities, and temperature-scaled category-name prototypes. Supports both **title-only** and **title + description** inference with uncalibrated confidence estimates and a configurable manual-review threshold (default `45%`).
- **FastAPI backend + optional Flask adapter:** Single-item & batch CSV classification (`UTF-8`, max `2 MB` / `500` rows), paginated catalog browser, analytics APIs, model metadata/metrics endpoints, and SQLite prediction history.
- **Next.js 15 dark smoked-glass UI:** 8 functional routes (`Overview`, `AI Classifier`, `Product Catalog`, `Batch Classification`, `Retail Analytics`, `Model Performance`, `Prediction History`, `Documentation`), 5 persisted dark themes (`Midnight Amethyst` default), expandable 48-segment `Catalog Overview` ContextMeter, live single-letter catalog autocomplete, `AeroShards` WebGPU glass background (with Canvas2D fallback), `ActivityRibbon`-styled interactive graphs, `AnimatedList` tiles/table scrolling, and `FoldSend` action animations.

---

## Verified Model Benchmarks

| Model | Mode | Val Accuracy | Val Macro F1 | Notes |
| --- | --- | ---: | ---: | --- |
| **BGE-Small-EN-v1.5 Hybrid (Selected)** | Title + Description | **84.91%** | **0.8377** | Meets `>=82%` acceptance criterion on val split |
| **BGE-Small-EN-v1.5 Hybrid (Selected)** | Title Only | **73.44%** | **0.7181** | Below `82%` target; transparently reported |
| BGE-Small-EN-v1.5 (Zero-Shot Prototype) | Title + Description | 80.08% | 0.800 | No supervised LR head |
| MiniLM-L6-v2 Embeddings + LR | Title + Description | 73.94% | 0.734 | Secondary embedding baseline |
| DistilBERT Supervised FT (`distilbert-base-uncased`) | Title Only | 69.32% | 0.6745 | Fine-tuned 12-class head (Week 2) |
| DistilBERT Supervised FT (`distilbert-base-uncased`) | Title + Description | 62.07% | 0.5863 | Fine-tuned 12-class head (Week 2) |
| TF-IDF + Logistic Regression (Week 1 Baseline) | Title Only | 33.70% | 0.3510 | Fixed `C=1.0` (`34.31%` at tuned `C=10.0`) |

- **Previously recorded held-out test metrics** (not used for tuning): `68.07%` (Title + Description) / `66.87%` (Title Only).
- **Warm median CPU inference latency:** `21.17 ms` (Title Only) / `22.17 ms` (Title + Description).
- **Model reload parity:** Verified `max_abs_diff = 0.00e+00 <= 1.00e-06` in a fresh Python process.
- **Live smoke tests:** `10/10` HTTP 200 on unseen post-development samples (integration check, not an unbiased accuracy estimate).

---

## Dataset Separation & Privacy Policy

Private client datasets (`data/raw/*`, `data/processed/*`, `data/splits/*`), prediction exports containing client rows (`outputs/metrics/baseline_predictions.csv`), local SQLite databases (`*.sqlite3`), and large model weight binaries (`*.safetensors`) are **excluded from Git**.

- `aiml_shopmart_products.csv` — Primary catalog (5,000 rows, 12 categories, 120 product families; 11 categories × 420, Pet Supplies × 380).
- `aiml_product_reviews.csv` — **Independent supplementary analytics only** (800 reviews, 8 unique texts, incompatible `product_id` format and divergent taxonomy). Never merged with the catalog.
- `aiml_ecommerce_tests.json` — **Excluded from classification evaluation** (all 50 cases target binary `purchase_prediction`).

---

## Local Setup (Windows)

### 1. Python Environment & Encoder Weights
```bat
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
venv\Scripts\python.exe scripts\fetch_encoder.py
```
`scripts/fetch_encoder.py` downloads the frozen `BAAI/bge-small-en-v1.5` encoder (~127 MB) into `models/encoders/bge-small-en-v1.5/`. The lightweight production pipeline metadata and heads (`models/production_pipeline.joblib`, `113.5 KB`) are stored directly in the repo.

### 2. Frontend Dependencies
```bat
cd frontend
npm ci
copy .env.example .env.local
```
*Note:* Official React Bits Pro **Arc Cursor** requires `REACTBITS_LICENSE_KEY` (server/CLI only, never prefixed with `NEXT_PUBLIC_`). Without it, the app uses a clean original Canvas2D glowing cursor-line fallback. On browsers/GPUs without WebGPU adapters, `AeroShards` automatically falls back to a matching Canvas2D diamond field.

### 3. Launch
- **Full stack:** `scripts\start_shopsmart.bat`
- **Backend only (FastAPI):** `scripts\start_backend.bat` → `http://127.0.0.1:8000/docs`
- **Optional Flask adapter:** `venv\Scripts\python.exe -m backend.flask_app` → `http://127.0.0.1:5000/health`
- **Frontend only (Next.js):** `scripts\start_frontend.bat` → `http://localhost:3000`

---

## Cloud Deployment Guide

### Backend Container (Render / Railway / Fly.io / Cloud Run)
The repository includes a production-ready [Dockerfile](Dockerfile) and Linux-safe [requirements-deploy.txt](requirements-deploy.txt) (uses PyTorch CPU wheels, excludes Windows-only `pywinpty` and notebook tooling, and pre-fetches `BAAI/bge-small-en-v1.5` at build time for fully offline runtime inference).

- **Required env vars:** See [backend/.env.example](backend/.env.example) (`CORS_ORIGINS`, `MANUAL_REVIEW_THRESHOLD`, `PORT`).
- **Storage note:** Prediction history uses SQLite (`data/prediction_history.sqlite3`), which resets on ephemeral container restarts unless backed by a persistent volume.
- **Catalog note:** Because client CSVs are excluded from Git, `/catalog` and `/analytics/categories` require mounting `data/processed/products_clean.csv` at runtime (otherwise `/predict`, `/predict/batch`, `/health`, `/model/info`, and `/model/metrics` continue operating normally).

### Frontend (Vercel / Node Host)
- Set root directory to `frontend/`.
- Configure `BACKEND_API_URL` (see [frontend/.env.example](frontend/.env.example)) to point to your deployed FastAPI HTTPS URL; Next.js proxies all browser requests via `/api/*`.

---

## Automated Verification
```bat
:: Backend tests (16 tests: data audit, zero-leakage splits, reload parity, FastAPI, Flask adapter)
venv\Scripts\python.exe -m pytest -v

:: Frontend checks
cd frontend
npm run typecheck
npm run lint
npm run build
```

---

## Repository Structure
```text
ShopSmart_Retail_Client_Project/
├── backend/            # FastAPI app, optional Flask adapter, schemas, SQLite DB, .env.example
├── data/               # Client CSV/JSON & SQLite history (ignored by Git)
├── docs/               # Project reports, architecture, API docs, viva & demo scripts
├── frontend/           # Next.js 15 App Router UI + Playwright visual QA scripts
├── models/             # Lightweight .joblib pipelines, metadata, model card (weights ignored)
├── notebooks/          # Executed EDA and Week 1 baseline notebooks
├── outputs/            # Metrics JSON/CSV & publication figures (client row exports ignored)
├── scripts/            # Windows launch scripts + fetch_encoder.py
├── src/                # Preprocessing, splitting, training, eval & packaging modules
├── SUBMISSION_READY/   # Organized Week 1–4 & Final milestone evidence (ZIPs ignored)
├── tests/              # Pytest unit, regression, API & Flask adapter test suites
├── Dockerfile          # Production FastAPI container (CPU Torch + pre-fetched encoder)
├── requirements.txt    # Full pinned Windows dev/ML environment
└── requirements-deploy.txt  # Lean Linux-safe deployment dependencies
```
