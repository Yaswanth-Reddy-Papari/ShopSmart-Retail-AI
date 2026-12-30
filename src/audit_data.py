"""Comprehensive data inventory, SHA-256 verification, and quality audit for client files."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ECOMMERCE_TESTS_FILE,
    METRICS_DIR,
    PRODUCTS_FILE,
    REQUIRED_PRODUCT_COLUMNS,
    REQUIRED_REVIEW_COLUMNS,
    REVIEWS_FILE,
)
from src.preprocessing import preprocess_products


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _has_non_ascii(series: pd.Series) -> list[dict[str, Any]]:
    hits = []
    seen = set()
    for val in series.astype(str):
        chars = sorted({ch for ch in val if ord(ch) > 127})
        if chars and val not in seen:
            seen.add(val)
            hits.append({"text": val, "chars": [f"U+{ord(c):04X} ({c})" for c in chars]})
    return hits


def _detect_suspicious_typos(titles: list[str]) -> list[str]:
    flagged = []
    for t in sorted(set(titles)):
        if "Stapless" in t:
            flagged.append(f"{t} (likely typo for 'Stapleless')")
    return flagged


def run_audit() -> tuple[dict[str, Any], dict[str, Any]]:
    now = datetime.now(timezone.utc).isoformat()

    for required in (PRODUCTS_FILE, REVIEWS_FILE, ECOMMERCE_TESTS_FILE):
        if not required.exists():
            raise FileNotFoundError(f"Missing required client file: {required}")

    raw_files = [PRODUCTS_FILE, REVIEWS_FILE, ECOMMERCE_TESTS_FILE]
    inventory: dict[str, Any] = {
        "generated_at_utc": now,
        "files": [
            {
                "filename": p.name,
                "relative_path": str(p.relative_to(PRODUCTS_FILE.parent.parent.parent)),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            for p in raw_files
        ],
    }

    # --- Product Catalog ---
    products_raw = pd.read_csv(PRODUCTS_FILE, encoding="utf-8-sig")
    missing_prod_cols = [c for c in REQUIRED_PRODUCT_COLUMNS if c not in products_raw.columns]
    if missing_prod_cols:
        raise ValueError(f"Product catalog missing columns: {missing_prod_cols}")

    products = preprocess_products(products_raw)

    cat_counts = products["category"].value_counts().sort_index().to_dict()
    cat_family_counts = products.groupby("category")["family_id"].nunique().sort_index().to_dict()
    variant_counts = products["variant_label"].value_counts().to_dict()

    desc_cat_conflicts = int((products.groupby("description_norm")["category"].nunique() > 1).sum())
    title_desc_conflicts = int((products.groupby("title_norm")["description_norm"].nunique() > 1).sum())
    base_title_desc_conflicts = int(
        (products.groupby("base_title_norm")["description_norm"].nunique() > 1).sum()
    )
    desc_base_title_conflicts = int(
        (products.groupby("description_norm")["base_title_norm"].nunique() > 1).sum()
    )
    family_sizes = products.groupby("family_id").size()
    title_counts_per_family = products.groupby("family_id")["title_norm"].nunique()

    price_series = products["price_inr"]
    price_stats = {
        "min": float(price_series.min()),
        "p25": float(price_series.quantile(0.25)),
        "median": float(price_series.median()),
        "mean": round(float(price_series.mean()), 2),
        "p75": float(price_series.quantile(0.75)),
        "max": float(price_series.max()),
        "std": round(float(price_series.std()), 2),
        "negative_or_zero_count": int((price_series <= 0).sum()),
    }

    def _len_stats(s: pd.Series) -> dict[str, float]:
        return {
            "min": int(s.min()),
            "median": float(s.median()),
            "mean": round(float(s.mean()), 2),
            "p95": float(s.quantile(0.95)),
            "max": int(s.max()),
        }

    # --- Reviews Dataset (Supplementary Analytics Only) ---
    reviews_raw = pd.read_csv(REVIEWS_FILE, encoding="utf-8-sig")
    missing_rev_cols = [c for c in REQUIRED_REVIEW_COLUMNS if c not in reviews_raw.columns]
    if missing_rev_cols:
        raise ValueError(f"Reviews dataset missing columns: {missing_rev_cols}")

    prod_id_formats = {
        "products_sample": sorted(products["product_id"].head(5).tolist()),
        "products_digit_lengths": sorted({len(re.sub(r"\D", "", x)) for x in products["product_id"]}),
        "reviews_sample": sorted(reviews_raw["product_id"].astype(str).head(5).tolist()),
        "reviews_digit_lengths": sorted(
            {len(re.sub(r"\D", "", x)) for x in reviews_raw["product_id"].astype(str)}
        ),
        "exact_id_overlap": int(
            len(set(products["product_id"]).intersection(set(reviews_raw["product_id"].astype(str))))
        ),
        "numeric_id_overlap_note": (
            "Zero exact ID overlap (PROD-00001 five-digit format vs PROD-0195 four-digit format). "
            "Categories also diverge, confirming reviews must NOT be joined to product catalog."
        ),
    }

    product_cats = set(products["category"].unique())
    review_cats = set(reviews_raw["category"].astype(str).unique())
    category_mismatches = {
        "in_products_only": sorted(product_cats - review_cats),
        "in_reviews_only": sorted(review_cats - product_cats),
        "shared_exact": sorted(product_cats & review_cats),
    }

    # Sentiment vs rating inconsistency check
    rating_sentiment_matrix = (
        pd.crosstab(reviews_raw["rating"], reviews_raw["sentiment"]).to_dict(orient="index")
    )
    high_rating_non_pos = int(((reviews_raw["rating"] >= 4) & (reviews_raw["sentiment"] != "positive")).sum())
    low_rating_non_neg = int(((reviews_raw["rating"] <= 2) & (reviews_raw["sentiment"] != "negative")).sum())

    # Check review_length_chars vs actual len(review_text)
    actual_rev_lens = reviews_raw["review_text"].astype(str).str.len()
    rev_len_mismatch = int((reviews_raw["review_length_chars"] != actual_rev_lens).sum())

    # --- E-Commerce Tests JSON ---
    with ECOMMERCE_TESTS_FILE.open(encoding="utf-8-sig") as f:
        ec_tests = json.load(f)
    ec_targets = pd.Series([t.get("model_target") for t in ec_tests]).value_counts().to_dict()
    ec_labels = pd.Series([str(t.get("expected_label")) for t in ec_tests]).value_counts().to_dict()
    ec_cats = pd.Series([t.get("input", {}).get("category") for t in ec_tests]).value_counts().to_dict()
    ec_keys = sorted({k for t in ec_tests for k in t.get("input", {}).keys()})

    quality_report: dict[str, Any] = {
        "generated_at_utc": now,
        "product_catalog": {
            "filename": PRODUCTS_FILE.name,
            "rows": int(len(products_raw)),
            "columns": int(len(products_raw.columns)),
            "column_names": list(products_raw.columns),
            "missing_values_per_column": {k: int(v) for k, v in products_raw.isna().sum().items()},
            "empty_strings_per_column": {
                k: int((products_raw[k].astype(str).str.strip() == "").sum())
                for k in products_raw.columns
            },
            "exact_duplicate_rows": int(products_raw.duplicated().sum()),
            "unique_product_ids": int(products["product_id"].nunique()),
            "unique_titles_raw": int(products_raw["product_title"].nunique()),
            "unique_titles_normalized": int(products["title_norm"].nunique()),
            "unique_base_titles": int(products["base_title_norm"].nunique()),
            "unique_descriptions_raw": int(products_raw["description"].nunique()),
            "unique_descriptions_normalized": int(products["description_norm"].nunique()),
            "unique_product_families": int(products["family_id"].nunique()),
            "num_categories": int(products["category"].nunique()),
            "category_counts": cat_counts,
            "families_per_category": cat_family_counts,
            "variant_counts": variant_counts,
            "majority_class_count": int(max(cat_counts.values())),
            "majority_class_proportion": round(float(max(cat_counts.values()) / len(products)), 4),
            "minority_class_name": min(cat_counts, key=cat_counts.get),
            "minority_class_count": int(min(cat_counts.values())),
            "label_consistency_checks": {
                "descriptions_with_multiple_categories": desc_cat_conflicts,
                "titles_with_multiple_descriptions": title_desc_conflicts,
                "base_titles_with_multiple_descriptions": base_title_desc_conflicts,
                "descriptions_with_multiple_base_titles": desc_base_title_conflicts,
                "unique_titles_per_family_distribution": {
                    str(k): int(v) for k, v in title_counts_per_family.value_counts().sort_index().items()
                },
            },
            "family_row_count_stats": {
                "min": int(family_sizes.min()),
                "median": float(family_sizes.median()),
                "mean": round(float(family_sizes.mean()), 2),
                "max": int(family_sizes.max()),
            },
            "title_word_count_stats": _len_stats(products["title_word_count"]),
            "title_char_count_stats": _len_stats(products["title_char_count"]),
            "description_word_count_stats": _len_stats(products["desc_word_count"]),
            "description_char_count_stats": _len_stats(products["desc_char_count"]),
            "combined_word_count_stats": _len_stats(products["combined_word_count"]),
            "price_inr_stats_catalog_only": price_stats,
            "non_ascii_titles": _has_non_ascii(products_raw["product_title"]),
            "non_ascii_descriptions": _has_non_ascii(products_raw["description"]),
            "suspicious_typos": _detect_suspicious_typos(products["base_title"].tolist()),
            "whitespace_issues": {
                "titles_with_leading_trailing_ws": int(
                    (products_raw["product_title"].astype(str) != products_raw["product_title"].astype(str).str.strip()).sum()
                ),
                "descriptions_with_leading_trailing_ws": int(
                    (products_raw["description"].astype(str) != products_raw["description"].astype(str).str.strip()).sum()
                ),
            },
            "modeling_feature_policy": {
                "allowed_inputs": ["product_title", "description"],
                "target": "category",
                "excluded_features": ["product_id", "category", "price_inr"],
            },
        },
        "product_reviews": {
            "filename": REVIEWS_FILE.name,
            "rows": int(len(reviews_raw)),
            "columns": int(len(reviews_raw.columns)),
            "column_names": list(reviews_raw.columns),
            "missing_values_per_column": {k: int(v) for k, v in reviews_raw.isna().sum().items()},
            "exact_duplicate_rows": int(reviews_raw.duplicated().sum()),
            "unique_review_ids": int(reviews_raw["review_id"].nunique()),
            "unique_product_ids": int(reviews_raw["product_id"].nunique()),
            "unique_review_texts": int(reviews_raw["review_text"].nunique()),
            "review_text_counts": reviews_raw["review_text"].value_counts().to_dict(),
            "sentiment_counts": reviews_raw["sentiment"].value_counts().to_dict(),
            "rating_counts": {str(k): int(v) for k, v in reviews_raw["rating"].value_counts().sort_index().items()},
            "category_counts": reviews_raw["category"].value_counts().to_dict(),
            "date_range": {
                "min": str(reviews_raw["review_date"].min()),
                "max": str(reviews_raw["review_date"].max()),
            },
            "verified_purchase_rate": round(float(reviews_raw["verified_purchase"].mean()), 4),
            "contains_image_rate": round(float(reviews_raw["contains_image"].mean()), 4),
            "id_format_comparison": prod_id_formats,
            "category_taxonomy_mismatch": category_mismatches,
            "rating_vs_sentiment_anomalies": {
                "rating_4_or_5_not_positive": high_rating_non_pos,
                "rating_1_or_2_not_negative": low_rating_non_neg,
                "crosstab": rating_sentiment_matrix,
            },
            "review_length_char_mismatch_count": rev_len_mismatch,
            "usage_policy": (
                "Supplementary independent analytics only. Do NOT merge with product catalog "
                "due to incompatible product_id padding and divergent category taxonomy."
            ),
        },
        "ecommerce_tests": {
            "filename": ECOMMERCE_TESTS_FILE.name,
            "num_test_cases": int(len(ec_tests)),
            "model_targets": ec_targets,
            "expected_label_distribution": ec_labels,
            "input_fields": ec_keys,
            "input_category_counts": ec_cats,
            "usage_policy": (
                "Do NOT use for product category classification evaluation. All 50 test cases "
                "target binary purchase_prediction using behavioral session fields."
            ),
        },
    }

    # Save inventory and quality report
    (METRICS_DIR / "data_inventory.json").write_text(
        json.dumps(inventory, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (METRICS_DIR / "data_quality_report.json").write_text(
        json.dumps(quality_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return inventory, quality_report


if __name__ == "__main__":
    inv, rep = run_audit()
    pc = rep["product_catalog"]
    rv = rep["product_reviews"]
    ec = rep["ecommerce_tests"]
    print("=== DATA AUDIT COMPLETE ===")
    print(f"Products: {pc['rows']} rows, {pc['columns']} cols, {pc['num_categories']} categories")
    print(f"  Unique IDs={pc['unique_product_ids']}, Titles={pc['unique_titles_raw']}, BaseTitles={pc['unique_base_titles']}, Descs={pc['unique_descriptions_raw']}, Families={pc['unique_product_families']}")
    print(f"  Missing={sum(pc['missing_values_per_column'].values())}, ExactDupes={pc['exact_duplicate_rows']}")
    print(f"  Cross-family conflicts: desc->cat={pc['label_consistency_checks']['descriptions_with_multiple_categories']}, title->desc={pc['label_consistency_checks']['titles_with_multiple_descriptions']}, desc->base={pc['label_consistency_checks']['descriptions_with_multiple_base_titles']}")
    print(f"Reviews: {rv['rows']} rows, {rv['unique_product_ids']} unique prod IDs, {rv['unique_review_texts']} unique texts, sentiments={rv['sentiment_counts']}")
    print(f"  ID exact overlap with catalog: {rv['id_format_comparison']['exact_id_overlap']}, len mismatches={rv['review_length_char_mismatch_count']}")
    print(f"E-commerce JSON: {ec['num_test_cases']} cases, targets={ec['model_targets']}")
    print("Saved outputs/metrics/data_inventory.json and data_quality_report.json")
