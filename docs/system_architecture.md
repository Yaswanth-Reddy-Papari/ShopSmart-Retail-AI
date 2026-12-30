# System Architecture

## High-Level Flow
```
[Client Raw Data (data/raw/)]
        │
        ▼
[src/audit_data.py] ──► data_inventory.json, data_quality_report.json
        │
        ▼
[src/preprocessing.py] ──► NFKC/Unicode cleaning, variant suffix stripping, family_id
        │
        ▼
[src/create_splits.py] ──► Stratified Group 60/20/20 Split (seed=42, zero leakage)
        │
        ├──► [src/train_baseline.py] ──► Week 1 Baseline (preserved independently)
        │
        └──► [src/train_and_compare_models.py] + [src/package_final_model.py]
                    │
                    ▼
        [models/production_pipeline.joblib + model_metadata.json]
                    │
                    ▼
        [FastAPI Backend (backend/app.py)] ◄──► [SQLite prediction_history.sqlite3]
                    │  (same-origin proxy /api/*)
                    ▼
        [Next.js 15 Frontend (frontend/src/app/*)]
```

## Component Responsibilities
- **ML Pipeline (`src/`):** Reproducible offline training, group-aware cross-validation, calibration/confidence checks, and artifact generation.
- **Inference Service (`backend/model_service.py`):** Singleton loader executing once at FastAPI startup. Automatically routes to `title_only` or `title_plus_description` mode depending on whether a description is provided, computes top-3 probabilities, measures inference latency, and applies the configurable manual-review threshold.
- **Persistence (`backend/db.py`):** Lightweight SQLite table storing recent `/predict` requests for auditability without external database services.
- **Web Interface (`frontend/`):** Next.js App Router + React 19 + TypeScript + Tailwind CSS v4 + Recharts. Proxies `/api/*` to FastAPI (`http://127.0.0.1:8000`) to avoid cross-origin friction.
- **Design Tokens:** Centralized CSS variables in `frontend/src/app/globals.css` allow future UI design restyling with minimal component edits.
