"""Optional lightweight Flask inference adapter reusing backend.model_service (no duplicated logic).

Runs on port 5000 when invoked directly to avoid conflicting with FastAPI (port 8000) or Next.js (port 3000).
"""
from __future__ import annotations

import os

from flask import Flask, jsonify, request

from backend.model_service import model_service

flask_app = Flask(__name__)


def _ensure_loaded() -> None:
    if not model_service.is_loaded:
        model_service.load()


@flask_app.get("/health")
def health():
    _ensure_loaded()
    return jsonify(
        {
            "status": "ok" if model_service.is_loaded else "degraded",
            "adapter": "flask",
            "model_loaded": model_service.is_loaded,
            "model_id": model_service.model_id,
            "model_name": model_service.model_name,
            "categories_count": len(model_service.classes),
        }
    )


@flask_app.post("/predict")
def predict():
    _ensure_loaded()
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"detail": "Request body must be valid JSON."}), 400

    title = payload.get("product_title")
    if not isinstance(title, str) or not title.strip():
        return jsonify({"detail": "product_title is required and must be a non-empty string."}), 422

    description = payload.get("description")
    if description is not None and not isinstance(description, str):
        return jsonify({"detail": "description must be a string or null."}), 422

    review_threshold = payload.get("review_threshold")
    if review_threshold is not None:
        try:
            review_threshold = float(review_threshold)
            if not (0.0 <= review_threshold <= 1.0):
                raise ValueError()
        except (TypeError, ValueError):
            return jsonify({"detail": "review_threshold must be between 0.0 and 1.0."}), 422

    try:
        result = model_service.predict_one(
            product_title=title,
            description=description,
            review_threshold=review_threshold,
        )
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 422

    return jsonify(result), 200


if __name__ == "__main__":
    _ensure_loaded()
    port = int(os.getenv("FLASK_PORT", "5000"))
    flask_app.run(host="127.0.0.1", port=port, debug=False)
