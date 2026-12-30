"""FastAPI endpoint integration tests."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_root_and_health(client: TestClient):
    r0 = client.get("/")
    assert r0.status_code == 200
    assert r0.json()["model_loaded"] is True

    rh = client.get("/health")
    assert rh.status_code == 200
    body = rh.json()
    assert body["status"] == "ok"
    assert body["categories_count"] == 12
    assert body["catalog_rows"] == 5000
    assert body["reviews_rows"] == 800


def test_categories_endpoint(client: TestClient):
    r = client.get("/categories")
    assert r.status_code == 200
    data = r.json()
    assert data["count"] == 12
    names = [c["category"] for c in data["categories"]]
    assert "Pet Supplies" in names
    assert "Electronics" in names


def test_predict_title_only_and_with_description(client: TestClient):
    r1 = client.post("/predict", json={"product_title": "Wireless Bluetooth Headphones"})
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["input_mode_used"] == "title_only"
    assert 0.0 <= b1["confidence"] <= 1.0
    assert len(b1["top_predictions"]) == 3
    assert b1["model_id"]
    assert isinstance(b1["manual_review_recommended"], bool)

    r2 = client.post(
        "/predict",
        json={
            "product_title": "Electric Kettle 1.7L",
            "description": "Fast-boiling stainless steel kitchen kettle with auto shut-off.",
        },
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["input_mode_used"] == "title_plus_description"
    assert 0.0 <= b2["confidence"] <= 1.0


def test_predict_validation_errors(client: TestClient):
    assert client.post("/predict", json={"product_title": ""}).status_code == 422
    assert client.post("/predict", json={"product_title": "   "}).status_code == 422
    assert client.post("/predict", json={"product_title": "###"}).status_code == 422


def test_batch_csv_endpoint(client: TestClient):
    csv_content = (
        "product_title,description\n"
        "USB-C Fast Charger,Portable phone charging adapter\n"
        "Dog Harness Adjustable,\n"
    ).encode("utf-8")
    r = client.post(
        "/predict/batch",
        files={"file": ("sample.csv", csv_content, "text/csv")},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["total_rows"] == 2
    assert len(body["predictions"]) == 2
    assert body["predictions"][0]["input_mode_used"] == "title_plus_description"
    assert body["predictions"][1]["input_mode_used"] == "title_only"

    # Reject non-CSV
    r_bad = client.post(
        "/predict/batch",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert r_bad.status_code == 400


def test_catalog_analytics_and_model_endpoints(client: TestClient):
    assert client.get("/catalog?page=1&page_size=10").status_code == 200
    assert client.get("/catalog?category=Electronics&page_size=5").json()["total"] == 420
    assert client.get("/analytics/overview").status_code == 200
    assert client.get("/analytics/categories").status_code == 200
    assert client.get("/analytics/reviews").status_code == 200
    assert client.get("/model/info").status_code == 200
    assert client.get("/model/metrics").status_code == 200
    assert client.get("/history").status_code == 200
