"""Model persistence, reload parity, and regression tests (independent of client val metrics)."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pytest

from backend.model_service import MODEL_METADATA_PATH, PRODUCTION_PIPELINE_PATH, ProductionModelService
from src.config import MODELS_DIR


def test_baseline_model_saved_and_loadable():
    path = MODELS_DIR / "baseline_logistic_regression.joblib"
    assert path.exists()
    bundle = joblib.load(path)
    assert len(bundle["classes"]) == 12
    pred = bundle["title_only_pipeline"].predict(["Wireless Bluetooth Headphones"])[0]
    assert pred in bundle["classes"]


def test_production_model_reload_parity():
    assert PRODUCTION_PIPELINE_PATH.exists()
    assert MODEL_METADATA_PATH.exists()

    svc_a = ProductionModelService()
    svc_a.load()
    svc_b = ProductionModelService()
    svc_b.load()

    samples = [
        ("Wireless Bluetooth Headphones Pro", "Active noise cancellation over-ear audio."),
        ("Stainless Steel Knife Set", None),
        ("Organic Green Tea 100 Bags", "Natural loose leaf green tea rich in antioxidants."),
    ]
    for title, desc in samples:
        ra = svc_a.predict_one(title, desc)
        rb = svc_b.predict_one(title, desc)
        assert ra["predicted_category"] == rb["predicted_category"]
        assert np.isclose(ra["confidence"], rb["confidence"], atol=1e-6)
        assert len(ra["top_predictions"]) == 3
        assert 0.0 <= ra["confidence"] <= 1.0


def test_production_model_handles_all_12_categories_and_edge_cases():
    svc = ProductionModelService()
    svc.load()
    assert len(svc.classes) == 12

    # Independently authored sanity cases (NOT used for client validation accuracy)
    cases = [
        ("Bluetooth Wireless Earbuds", "Audio headphones with charging case"),
        ("Cotton Summer Floral Dress", "Casual women's apparel clothing"),
        ("Non-Stick Ceramic Frying Pan", "Kitchen cookware skillet for cooking"),
        ("Atomic Habits Hardcover Book", "Self-help book by author on habits"),
        ("SPF 50 Sunscreen Lotion", "Skincare face moisturizer beauty cream"),
        ("Yoga Exercise Mat 6mm", "Non-slip fitness gym workout mat"),
        ("Wooden Jigsaw Puzzle 500 Pieces", "Family board game kids toy"),
        ("Digital Blood Pressure Monitor", "Medical health cuff meter"),
        ("Car Windshield Vacuum 12V", "Portable automotive vehicle cleaner"),
        ("Dark Chocolate 85% Cocoa Bar", "Organic snack food grocery"),
        ("Whiteboard Dry Erase Markers", "Office desk stationery supplies"),
        ("Adjustable Nylon Dog Collar", "Pet leash harness for puppies"),
    ]
    for title, desc in cases:
        res_both = svc.predict_one(title, desc)
        res_title = svc.predict_one(title, None)
        assert res_both["predicted_category"] in svc.classes
        assert res_both["input_mode_used"] == "title_plus_description"
        assert res_title["predicted_category"] in svc.classes
        assert res_title["input_mode_used"] == "title_only"
        assert 0.0 <= res_title["confidence"] <= 1.0

    # Ambiguous / short title should flag or return valid category
    ambig = svc.predict_one("Bundle", None, review_threshold=0.95)
    assert ambig["manual_review_recommended"] is True

    # Invalid / empty titles raise ValueError
    with pytest.raises(ValueError):
        svc.predict_one("", None)
    with pytest.raises(ValueError):
        svc.predict_one("   ", None)
    with pytest.raises(ValueError):
        svc.predict_one("!!!---???", None)

    meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    assert "selected_metrics" in meta
    assert "final_test_metrics" in meta
