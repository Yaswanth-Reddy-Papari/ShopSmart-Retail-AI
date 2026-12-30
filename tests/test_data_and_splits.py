"""Data integrity and leakage-free split verification tests."""
from __future__ import annotations

import json

import pandas as pd

from src.config import (
    CLEAN_PRODUCTS_FILE,
    ECOMMERCE_TESTS_FILE,
    METRICS_DIR,
    PRODUCTS_FILE,
    REQUIRED_PRODUCT_COLUMNS,
    REVIEWS_FILE,
    TEST_SPLIT_FILE,
    TRAIN_SPLIT_FILE,
    VAL_SPLIT_FILE,
)


def test_raw_files_exist():
    assert PRODUCTS_FILE.exists()
    assert REVIEWS_FILE.exists()
    assert ECOMMERCE_TESTS_FILE.exists()


def test_product_catalog_verified_stats():
    df = pd.read_csv(PRODUCTS_FILE, encoding="utf-8-sig")
    assert list(df.columns) == REQUIRED_PRODUCT_COLUMNS
    assert len(df) == 5000
    assert df.isna().sum().sum() == 0
    assert df.duplicated().sum() == 0
    assert df["product_id"].nunique() == 5000
    assert df["product_title"].nunique() == 840
    assert df["description"].nunique() == 120
    assert df["category"].nunique() == 12
    assert df["category"].value_counts()["Pet Supplies"] == 380


def test_reviews_and_ecommerce_separation():
    rev = pd.read_csv(REVIEWS_FILE, encoding="utf-8-sig")
    prod = pd.read_csv(PRODUCTS_FILE, encoding="utf-8-sig")
    assert len(rev) == 800
    assert rev["product_id"].nunique() == 200
    assert rev["review_text"].nunique() == 8
    assert len(set(rev["product_id"]).intersection(set(prod["product_id"]))) == 0

    ec = json.loads(ECOMMERCE_TESTS_FILE.read_text(encoding="utf-8-sig"))
    assert len(ec) == 50
    assert all(case["model_target"] == "purchase_prediction" for case in ec)


def test_zero_leakage_across_splits():
    train = pd.read_csv(TRAIN_SPLIT_FILE)
    val = pd.read_csv(VAL_SPLIT_FILE)
    test = pd.read_csv(TEST_SPLIT_FILE)
    clean = pd.read_csv(CLEAN_PRODUCTS_FILE)

    assert len(train) + len(val) + len(test) == len(clean) == 5000

    all_cats = set(clean["category"].unique())
    assert len(all_cats) == 12
    for split_df in (train, val, test):
        assert set(split_df["category"].unique()) == all_cats

    for col in ("family_id", "title_norm", "base_title_norm", "description_norm", "product_id"):
        assert len(set(train[col]) & set(val[col])) == 0, f"Leak in {col} train/val"
        assert len(set(train[col]) & set(test[col])) == 0, f"Leak in {col} train/test"
        assert len(set(val[col]) & set(test[col])) == 0, f"Leak in {col} val/test"

    summary = json.loads((METRICS_DIR / "split_summary.json").read_text(encoding="utf-8"))
    assert summary["zero_leakage_verified"] is True
