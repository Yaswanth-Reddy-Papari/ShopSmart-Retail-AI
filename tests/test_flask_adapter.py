"""Tests for the optional Flask inference adapter reusing backend.model_service."""
from __future__ import annotations

import pytest

from backend.flask_app import flask_app


@pytest.fixture(scope="module")
def flask_client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as c:
        yield c


def test_flask_health(flask_client):
    r = flask_client.get("/health")
    assert r.status_code == 200
    body = r.get_json()
    assert body["status"] == "ok"
    assert body["adapter"] == "flask"
    assert body["model_loaded"] is True
    assert body["categories_count"] == 12


def test_flask_predict_parity_and_validation(flask_client):
    # Title + description
    r1 = flask_client.post(
        "/predict",
        json={
            "product_title": "Wireless Bluetooth Headphones Pro",
            "description": "Over-ear audio headphones with active noise cancellation.",
        },
    )
    assert r1.status_code == 200
    b1 = r1.get_json()
    assert b1["input_mode_used"] == "title_plus_description"
    assert 0.0 <= b1["confidence"] <= 1.0
    assert len(b1["top_predictions"]) == 3

    # Title only
    r2 = flask_client.post("/predict", json={"product_title": "Adjustable Dog Harness"})
    assert r2.status_code == 200
    b2 = r2.get_json()
    assert b2["input_mode_used"] == "title_only"
    assert b2["predicted_category"] == "Pet Supplies"

    # Validation checks
    assert flask_client.post("/predict", json={"product_title": ""}).status_code == 422
    assert flask_client.post("/predict", json={"product_title": "###"}).status_code == 422
    assert flask_client.post("/predict", json={"product_title": "Cable", "review_threshold": 1.5}).status_code == 422
    assert flask_client.post("/predict", data="not-json", content_type="text/plain").status_code == 400


def test_flask_matches_fastapi_model_service(flask_client):
    from backend.model_service import model_service

    sample_title = "Non-Stick Frying Pan 28cm"
    sample_desc = "Durable aluminum kitchen skillet with heat-resistant handle."
    direct = model_service.predict_one(sample_title, sample_desc)
    resp = flask_client.post("/predict", json={"product_title": sample_title, "description": sample_desc})
    assert resp.status_code == 200
    via_flask = resp.get_json()
    assert via_flask["predicted_category"] == direct["predicted_category"]
    assert abs(via_flask["confidence"] - direct["confidence"]) < 1e-6
    assert via_flask["model_id"] == direct["model_id"]
