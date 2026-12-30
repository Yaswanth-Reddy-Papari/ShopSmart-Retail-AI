"""Modular FastAPI application for ShopSmart Retail Product Classification."""
from __future__ import annotations

import csv
import io
import json
import os
import time
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.db import clear_history, fetch_history, init_db, log_prediction
from backend.model_service import MODEL_METADATA_PATH, model_service
from backend.schemas import (
    BatchPredictResponse,
    CatalogResponse,
    HealthResponse,
    HistoryItem,
    PredictRequest,
    PredictResponse,
)
from src.config import CLEAN_PRODUCTS_FILE, METRICS_DIR, REVIEWS_FILE

MAX_BATCH_BYTES = 2 * 1024 * 1024  # 2 MB
MAX_BATCH_ROWS = 500

_state: dict[str, Any] = {
    "started_at": time.time(),
    "catalog_df": None,
    "reviews_df": None,
    "quality_report": None,
    "split_summary": None,
    "baseline_results": None,
    "model_comparison": None,
    "model_results": None,
}


def _load_data_cache() -> None:
    if CLEAN_PRODUCTS_FILE.exists():
        _state["catalog_df"] = pd.read_csv(CLEAN_PRODUCTS_FILE)
    if REVIEWS_FILE.exists():
        _state["reviews_df"] = pd.read_csv(REVIEWS_FILE, encoding="utf-8-sig")

    for key, filename in (
        ("quality_report", "data_quality_report.json"),
        ("split_summary", "split_summary.json"),
        ("baseline_results", "baseline_results.json"),
        ("model_comparison", "model_comparison.json"),
    ):
        p = METRICS_DIR / filename
        if p.exists():
            _state[key] = json.loads(p.read_text(encoding="utf-8"))

    res_csv = METRICS_DIR.parent.parent / "models" / "results.csv"
    if res_csv.exists():
        _state["model_results"] = pd.read_csv(res_csv).to_dict(orient="records")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _state["started_at"] = time.time()
    init_db()
    _load_data_cache()
    if not model_service.is_loaded:
        model_service.load()
    yield


app = FastAPI(
    title="ShopSmart Retail AI Product Classification API",
    description=(
        "FastAPI service for classifying e-commerce products into 12 retail categories "
        "with calibrated/estimated confidence scores, batch CSV classification, and catalog analytics."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

raw_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000",
)
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["System"])
def root() -> dict[str, Any]:
    return {
        "service": "ShopSmart Retail AI Product Classification API",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": model_service.is_loaded,
        "model_id": model_service.model_id if model_service.is_loaded else None,
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    cat_df = _state["catalog_df"]
    rev_df = _state["reviews_df"]
    return HealthResponse(
        status="ok" if model_service.is_loaded else "degraded",
        model_loaded=model_service.is_loaded,
        model_id=model_service.model_id if model_service.is_loaded else None,
        categories_count=len(model_service.classes),
        catalog_rows=int(len(cat_df)) if cat_df is not None else 0,
        reviews_rows=int(len(rev_df)) if rev_df is not None else 0,
        uptime_seconds=round(time.time() - _state["started_at"], 2),
    )


@app.get("/categories", tags=["Catalog"])
def get_categories() -> dict[str, Any]:
    cat_df = _state["catalog_df"]
    if cat_df is not None:
        counts = cat_df["category"].value_counts().sort_index().to_dict()
        families = cat_df.groupby("category")["family_id"].nunique().sort_index().to_dict()
        items = [
            {
                "category": cat,
                "product_count": int(counts.get(cat, 0)),
                "family_count": int(families.get(cat, 0)),
            }
            for cat in model_service.classes
        ]
    else:
        items = [{"category": cat, "product_count": 0, "family_count": 0} for cat in model_service.classes]
    return {"count": len(items), "categories": items}


@app.post("/predict", response_model=PredictResponse, tags=["Classification"])
def predict_single(payload: PredictRequest) -> PredictResponse:
    if not model_service.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    try:
        result = model_service.predict_one(
            product_title=payload.product_title,
            description=payload.description,
            review_threshold=payload.review_threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    pred_id = log_prediction(
        product_title=result["cleaned_title"],
        description=payload.description,
        predicted_category=result["predicted_category"],
        confidence=result["confidence"],
        input_mode_used=result["input_mode_used"],
        manual_review_recommended=result["manual_review_recommended"],
        model_id=result["model_id"],
    )
    result["prediction_id"] = pred_id
    return PredictResponse(**result)


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Classification"])
async def predict_batch(
    file: UploadFile = File(...),
    review_threshold: float | None = Query(default=None, ge=0.0, le=1.0),
) -> BatchPredictResponse:
    if not model_service.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted for batch classification.")

    raw = await file.read()
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    if len(raw) > MAX_BATCH_BYTES:
        raise HTTPException(status_code=413, detail=f"CSV exceeds maximum allowed size ({MAX_BATCH_BYTES // (1024*1024)} MB).")

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="CSV file must be UTF-8 encoded.") from exc

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise HTTPException(status_code=400, detail="CSV file is missing a header row.")

    col_map = {c.strip().lower(): c for c in reader.fieldnames if c}
    title_col = col_map.get("product_title") or col_map.get("title") or col_map.get("name")
    desc_col = col_map.get("description") or col_map.get("desc")
    if not title_col:
        raise HTTPException(
            status_code=400,
            detail="CSV must include a 'product_title' (or 'title' / 'name') column.",
        )

    items: list[tuple[str, str | None]] = []
    for row in reader:
        if len(items) >= MAX_BATCH_ROWS:
            raise HTTPException(
                status_code=400,
                detail=f"CSV exceeds maximum batch limit of {MAX_BATCH_ROWS} rows.",
            )
        t = (row.get(title_col) or "").strip()
        d = (row.get(desc_col) or "").strip() if desc_col else None
        if not t:
            continue
        items.append((t, d or None))

    if not items:
        raise HTTPException(status_code=400, detail="No valid non-empty product titles found in CSV.")

    try:
        preds, total_ms = model_service.predict_batch(items, review_threshold=review_threshold)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    counts: dict[str, int] = {}
    flagged = 0
    for p in preds:
        counts[p["predicted_category"]] = counts.get(p["predicted_category"], 0) + 1
        if p["manual_review_recommended"]:
            flagged += 1

    return BatchPredictResponse(
        total_rows=len(preds),
        flagged_for_review=flagged,
        model_id=model_service.model_id,
        inference_ms=total_ms,
        category_counts=dict(sorted(counts.items())),
        predictions=[
            {
                "row_index": p["row_index"],
                "product_title": p["product_title"],
                "description": p["description"],
                "predicted_category": p["predicted_category"],
                "confidence": p["confidence"],
                "input_mode_used": p["input_mode_used"],
                "manual_review_recommended": p["manual_review_recommended"],
                "top_predictions": p["top_predictions"],
            }
            for p in preds
        ],
    )


@app.get("/catalog", response_model=CatalogResponse, tags=["Catalog"])
def browse_catalog(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    category: str | None = Query(default=None),
    search: str | None = Query(default=None, max_length=120),
    split: str | None = Query(default=None),
) -> CatalogResponse:
    df = _state["catalog_df"]
    if df is None:
        raise HTTPException(status_code=503, detail="Catalog dataset not loaded.")

    filtered = df
    if category and category != "All":
        filtered = filtered[filtered["category"] == category]
    if split and split != "All":
        filtered = filtered[filtered["split"] == split]
    if search and search.strip():
        q = search.strip().lower()
        mask = (
            filtered["product_title_clean"].str.lower().str.contains(q, regex=False)
            | filtered["description_clean"].str.lower().str.contains(q, regex=False)
            | filtered["product_id"].str.lower().str.contains(q, regex=False)
        )
        filtered = filtered[mask]

    total = int(len(filtered))
    total_pages = max(1, (total + page_size - 1) // page_size)
    start = (page - 1) * page_size
    page_df = filtered.iloc[start : start + page_size]

    items = [
        {
            "product_id": str(r["product_id"]),
            "product_title": str(r["product_title_clean"]),
            "description": str(r["description_clean"]),
            "category": str(r["category"]),
            "price_inr": float(r["price_inr"]),
            "base_title": str(r["base_title"]),
            "variant_label": str(r["variant_label"]),
            "family_id": str(r["family_id"]),
            "split": str(r["split"]),
        }
        for _, r in page_df.iterrows()
    ]
    return CatalogResponse(
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        items=items,
    )


@app.get("/analytics/overview", tags=["Analytics"])
def analytics_overview() -> dict[str, Any]:
    df = _state["catalog_df"]
    rev = _state["reviews_df"]
    quality = _state["quality_report"] or {}
    splits = _state["split_summary"] or {}
    meta = model_service.metadata or {}

    return {
        "catalog": {
            "total_products": int(len(df)) if df is not None else 0,
            "categories": int(df["category"].nunique()) if df is not None else 0,
            "unique_titles": int(df["title_norm"].nunique()) if df is not None else 0,
            "unique_descriptions": int(df["description_norm"].nunique()) if df is not None else 0,
            "unique_families": int(df["family_id"].nunique()) if df is not None else 0,
            "avg_price_inr": round(float(df["price_inr"].mean()), 2) if df is not None else 0.0,
            "min_price_inr": round(float(df["price_inr"].min()), 2) if df is not None else 0.0,
            "max_price_inr": round(float(df["price_inr"].max()), 2) if df is not None else 0.0,
            "missing_values": 0,
            "exact_duplicates": 0,
        },
        "reviews_summary": {
            "total_reviews": int(len(rev)) if rev is not None else 0,
            "unique_review_texts": int(rev["review_text"].nunique()) if rev is not None else 0,
            "note": "Independent supplementary dataset (not merged with product catalog).",
        },
        "splits": splits.get("splits", {}),
        "zero_leakage_verified": splits.get("zero_leakage_verified", False),
        "model_summary": {
            "model_id": model_service.model_id,
            "model_name": model_service.model_name,
            "selected_metrics": meta.get("selected_metrics", {}),
            "criterion_82_status": meta.get("criterion_82_status", {}),
        },
        "ecommerce_tests_note": quality.get("ecommerce_tests", {}).get("usage_policy", ""),
    }


@app.get("/analytics/categories", tags=["Analytics"])
def analytics_categories() -> dict[str, Any]:
    df = _state["catalog_df"]
    if df is None:
        raise HTTPException(status_code=503, detail="Catalog dataset not loaded.")

    grouped = df.groupby("category").agg(
        product_count=("product_id", "count"),
        family_count=("family_id", "nunique"),
        avg_price_inr=("price_inr", "mean"),
        min_price_inr=("price_inr", "min"),
        max_price_inr=("price_inr", "max"),
        avg_title_words=("title_word_count", "mean"),
        avg_desc_words=("desc_word_count", "mean"),
    ).reset_index()

    rows = [
        {
            "category": str(r["category"]),
            "product_count": int(r["product_count"]),
            "family_count": int(r["family_count"]),
            "avg_price_inr": round(float(r["avg_price_inr"]), 2),
            "min_price_inr": round(float(r["min_price_inr"]), 2),
            "max_price_inr": round(float(r["max_price_inr"]), 2),
            "avg_title_words": round(float(r["avg_title_words"]), 2),
            "avg_desc_words": round(float(r["avg_desc_words"]), 2),
        }
        for _, r in grouped.sort_values("category").iterrows()
    ]
    variant_counts = df["variant_label"].value_counts().to_dict()
    return {"categories": rows, "variant_counts": variant_counts}


@app.get("/analytics/reviews", tags=["Analytics"])
def analytics_reviews() -> dict[str, Any]:
    rev = _state["reviews_df"]
    quality = _state["quality_report"] or {}
    if rev is None:
        raise HTTPException(status_code=503, detail="Reviews dataset not loaded.")

    rv_q = quality.get("product_reviews", {})
    sentiments = rev["sentiment"].value_counts().to_dict()
    ratings = {str(k): int(v) for k, v in rev["rating"].value_counts().sort_index().items()}
    categories = rev["category"].value_counts().to_dict()
    rev_texts = rev["review_text"].value_counts().to_dict()

    return {
        "disclaimer": (
            "Supplementary independent analytics only. Reviews use a different product_id format "
            "(PROD-0195 vs PROD-00001) and divergent category taxonomy, so they are NOT merged with the product catalog."
        ),
        "total_reviews": int(len(rev)),
        "unique_product_ids": int(rev["product_id"].nunique()),
        "unique_review_texts": int(rev["review_text"].nunique()),
        "avg_rating": round(float(rev["rating"].mean()), 2),
        "verified_purchase_rate": round(float(rev["verified_purchase"].mean()), 4),
        "contains_image_rate": round(float(rev["contains_image"].mean()), 4),
        "sentiment_counts": sentiments,
        "rating_counts": ratings,
        "category_counts": categories,
        "review_text_counts": rev_texts,
        "rating_vs_sentiment_anomalies": rv_q.get("rating_vs_sentiment_anomalies", {}),
        "id_format_comparison": rv_q.get("id_format_comparison", {}),
        "category_taxonomy_mismatch": rv_q.get("category_taxonomy_mismatch", {}),
        "review_length_char_mismatch_count": rv_q.get("review_length_char_mismatch_count", 0),
    }


@app.get("/model/info", tags=["Model"])
def model_info() -> dict[str, Any]:
    meta = model_service.metadata
    if not meta and MODEL_METADATA_PATH.exists():
        meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    return {
        "model_loaded": model_service.is_loaded,
        "model_id": model_service.model_id,
        "model_name": model_service.model_name,
        "confidence_type": model_service.confidence_type,
        "manual_review_threshold": model_service.default_threshold,
        "categories": model_service.classes,
        "metadata": meta,
    }


@app.get("/model/metrics", tags=["Model"])
def model_metrics() -> dict[str, Any]:
    meta = model_service.metadata or {}
    return {
        "baseline_results": _state["baseline_results"],
        "model_comparison": _state["model_comparison"],
        "results_table": _state["model_results"] or [],
        "selected_model_metrics": meta.get("selected_metrics", {}),
        "final_test_metrics": meta.get("final_test_metrics", {}),
        "per_category_metrics": meta.get("per_category_metrics", {}),
        "confusion_matrix": meta.get("confusion_matrix", {}),
        "error_analysis": meta.get("error_analysis", []),
        "latency_ms": meta.get("latency_ms", {}),
    }


@app.get("/history", response_model=list[HistoryItem], tags=["History"])
def get_history(limit: int = Query(default=50, ge=1, le=200)) -> list[HistoryItem]:
    rows = fetch_history(limit=limit)
    return [HistoryItem(**r) for r in rows]


@app.delete("/history", tags=["History"])
def delete_history() -> dict[str, Any]:
    deleted = clear_history()
    return {"deleted": deleted}
