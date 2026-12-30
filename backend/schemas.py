"""Pydantic request and response schemas for ShopSmart Retail API."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    product_title: str = Field(..., min_length=1, max_length=300, description="Product title (required).")
    description: str | None = Field(default=None, max_length=2000, description="Optional product description.")
    review_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional override for low-confidence manual-review threshold.",
    )

    @field_validator("product_title")
    @classmethod
    def validate_title_not_blank(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("product_title must not be empty or whitespace only.")
        return cleaned

    @field_validator("description")
    @classmethod
    def normalize_description(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip()
        return cleaned if cleaned else None


class CategoryScore(BaseModel):
    category: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    predicted_category: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    confidence_type: str
    top_predictions: list[CategoryScore]
    model_id: str
    model_name: str
    input_mode_used: str
    inference_ms: float
    manual_review_recommended: bool
    manual_review_threshold: float
    review_reason: str | None = None
    cleaned_title: str
    prediction_id: int | None = None


class BatchPredictionItem(BaseModel):
    row_index: int
    product_title: str
    description: str | None = None
    predicted_category: str
    confidence: float
    input_mode_used: str
    manual_review_recommended: bool
    top_predictions: list[CategoryScore]


class BatchPredictResponse(BaseModel):
    total_rows: int
    flagged_for_review: int
    model_id: str
    inference_ms: float
    category_counts: dict[str, int]
    predictions: list[BatchPredictionItem]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_id: str | None
    categories_count: int
    catalog_rows: int
    reviews_rows: int
    uptime_seconds: float


class CatalogItem(BaseModel):
    product_id: str
    product_title: str
    description: str
    category: str
    price_inr: float
    base_title: str
    variant_label: str
    family_id: str
    split: str


class CatalogResponse(BaseModel):
    total: int
    page: int
    page_size: int
    total_pages: int
    items: list[CatalogItem]


class HistoryItem(BaseModel):
    id: int
    created_at: str
    product_title: str
    description: str | None
    predicted_category: str
    confidence: float
    input_mode_used: str
    manual_review_recommended: bool
    model_id: str


class ErrorResponse(BaseModel):
    detail: Any
