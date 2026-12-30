# API Documentation (FastAPI)

Base URL (local): `http://127.0.0.1:8000` (interactive OpenAPI docs at `/docs`).  
Frontend proxy prefix: `/api/*`.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Service banner and loaded model ID |
| `GET` | `/health` | Health status, model loaded flag, catalog & review row counts, uptime |
| `GET` | `/categories` | List all 12 categories with product and family counts |
| `POST` | `/predict` | Classify one product (`product_title` required, `description` optional, `review_threshold` optional) |
| `POST` | `/predict/batch` | Batch classify uploaded UTF-8 `.csv` (max 2 MB, max 500 rows) |
| `GET` | `/catalog` | Paginated catalog browser (`page`, `page_size`, `category`, `split`, `search`) |
| `GET` | `/analytics/overview` | Catalog KPIs, split sizes, leakage verification, model summary |
| `GET` | `/analytics/categories` | Per-category counts, prices, average lengths, variant counts |
| `GET` | `/analytics/reviews` | Independent supplementary reviews analytics + anomaly audit |
| `GET` | `/model/info` | Active model ID, name, confidence type, review threshold, metadata |
| `GET` | `/model/metrics` | Baseline results, comparison table, confusion matrices, error analysis, latency |
| `GET` | `/history` | Latest persisted predictions from SQLite (`limit` query param) |
| `DELETE` | `/history` | Clear persisted SQLite prediction history |

## Example `POST /predict`
```json
{
  "product_title": "Wireless Bluetooth Headphones Pro",
  "description": "Over-ear headphones with active noise cancellation",
  "review_threshold": 0.45
}
```
Response includes `predicted_category`, `confidence`, `confidence_type`, `top_predictions` (top 3), `input_mode_used`, `inference_ms`, `manual_review_recommended`, `review_reason`, `model_id`, and `prediction_id`.

## Validation & Error Codes
- `400` — Unsupported file extension, empty CSV, non-UTF-8 CSV, missing title column, >500 rows.
- `413` — CSV exceeds 2 MB upload limit.
- `422` — Blank/invalid `product_title` (no alphanumeric characters) or schema error.
- `503` — Model or catalog dataset not loaded.
