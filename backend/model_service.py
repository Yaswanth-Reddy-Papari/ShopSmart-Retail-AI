"""Singleton model loader and inference wrapper for the saved production pipeline."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.config import MODELS_DIR
from src.preprocessing import build_input_text, clean_text

PRODUCTION_PIPELINE_PATH = MODELS_DIR / "production_pipeline.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

_MEANINGFUL_TEXT_RE = re.compile(r"[A-Za-z0-9]")


class ProductionModelService:
    """Loads the saved production pipeline once and supports title-only & title+description."""

    def __init__(self) -> None:
        self.bundle: dict[str, Any] | None = None
        self.metadata: dict[str, Any] = {}
        self.classes: list[str] = []
        self.model_id: str = "unloaded"
        self.model_name: str = "unloaded"
        self.confidence_type: str = "uncalibrated_probability_estimate"
        self.default_threshold: float = float(os.getenv("MANUAL_REVIEW_THRESHOLD", "0.45"))

    def load(
        self,
        pipeline_path: Path = PRODUCTION_PIPELINE_PATH,
        metadata_path: Path = MODEL_METADATA_PATH,
    ) -> None:
        if not pipeline_path.exists():
            raise FileNotFoundError(
                f"Production model not found at {pipeline_path}. Run the training pipeline first."
            )
        self.bundle = joblib.load(pipeline_path)
        self.classes = list(self.bundle["classes"])
        self.model_id = str(self.bundle.get("model_id", "shopsmart-prod-v1"))
        self.model_name = str(self.bundle.get("model_name", "ShopSmart Production Classifier"))
        self.confidence_type = str(
            self.bundle.get("confidence_type", "uncalibrated_probability_estimate")
        )
        if "default_review_threshold" in self.bundle and "MANUAL_REVIEW_THRESHOLD" not in os.environ:
            self.default_threshold = float(self.bundle["default_review_threshold"])
        if metadata_path.exists():
            self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    @property
    def is_loaded(self) -> bool:
        return self.bundle is not None

    def _get_pipeline_and_mode(self, description: str | None) -> tuple[Any, str]:
        assert self.bundle is not None, "Model service is not loaded."
        backend_type = self.bundle.get("backend_type", "sklearn_dual")
        has_desc = bool(description and clean_text(description))
        if has_desc and "title_plus_description_pipeline" in self.bundle:
            return self.bundle["title_plus_description_pipeline"], "title_plus_description"
        return self.bundle["title_only_pipeline"], "title_only"

    def _predict_probs_generic(self, pipe: Any, texts: list[str]) -> np.ndarray:
        """Compute class probabilities for sklearn pipelines or wrapper objects."""
        if hasattr(pipe, "predict_proba"):
            return np.asarray(pipe.predict_proba(texts), dtype=float)
        raise RuntimeError(f"Loaded pipeline {type(pipe)} does not implement predict_proba.")

    def predict_one(
        self,
        product_title: str,
        description: str | None = None,
        review_threshold: float | None = None,
    ) -> dict[str, Any]:
        if not self.is_loaded:
            raise RuntimeError("Model is not loaded.")

        cleaned_title = clean_text(product_title)
        cleaned_desc = clean_text(description) if description else ""
        if not cleaned_title or not _MEANINGFUL_TEXT_RE.search(cleaned_title):
            raise ValueError("product_title must contain at least one alphanumeric character.")

        threshold = self.default_threshold if review_threshold is None else float(review_threshold)
        pipe, mode_used = self._get_pipeline_and_mode(cleaned_desc)
        text = build_input_text([cleaned_title], [cleaned_desc], mode=mode_used)

        t0 = time.perf_counter()
        probs = self._predict_probs_generic(pipe, text)[0]
        inference_ms = (time.perf_counter() - t0) * 1000.0

        # Align classes with pipeline's classes_ if present
        pipe_classes = list(getattr(pipe, "classes_", self.classes))
        top_idx = np.argsort(probs)[::-1]
        top_3 = [
            {"category": str(pipe_classes[i]), "confidence": round(float(probs[i]), 4)}
            for i in top_idx[:3]
        ]

        best_cat = top_3[0]["category"]
        best_conf = float(probs[top_idx[0]])

        reasons: list[str] = []
        if best_conf < threshold:
            reasons.append(f"Confidence ({best_conf:.1%}) is below manual-review threshold ({threshold:.0%}).")
        if len(cleaned_title.split()) == 1 and not cleaned_desc:
            reasons.append("Single-word title without description may be ambiguous.")
        if len(top_3) >= 2 and (top_3[0]["confidence"] - top_3[1]["confidence"]) < 0.08:
            reasons.append(
                f"Narrow margin between {top_3[0]['category']} and {top_3[1]['category']}."
            )

        return {
            "predicted_category": best_cat,
            "confidence": round(best_conf, 4),
            "confidence_type": self.confidence_type,
            "top_predictions": top_3,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "input_mode_used": mode_used,
            "inference_ms": round(inference_ms, 3),
            "manual_review_recommended": len(reasons) > 0,
            "manual_review_threshold": round(threshold, 4),
            "review_reason": " ".join(reasons) if reasons else None,
            "cleaned_title": cleaned_title,
        }

    def predict_batch(
        self,
        items: list[tuple[str, str | None]],
        review_threshold: float | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        results: list[dict[str, Any]] = []
        for idx, (title, desc) in enumerate(items):
            pred = self.predict_one(title, desc, review_threshold=review_threshold)
            pred["row_index"] = idx
            pred["product_title"] = clean_text(title)
            pred["description"] = clean_text(desc) if desc else None
            results.append(pred)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return results, round(total_ms, 3)


model_service = ProductionModelService()
