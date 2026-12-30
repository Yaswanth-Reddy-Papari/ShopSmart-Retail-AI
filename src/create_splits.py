"""Create leakage-free, stratified group-aware train/val/test splits (60/20/20, seed=42)."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CLEAN_PRODUCTS_FILE,
    METRICS_DIR,
    PRODUCTS_FILE,
    RANDOM_SEED,
    TEST_SPLIT_FILE,
    TRAIN_SPLIT_FILE,
    VAL_SPLIT_FILE,
)
from src.preprocessing import preprocess_products


def create_stratified_group_splits(
    products: pd.DataFrame,
    seed: int = RANDOM_SEED,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Assign each product family (group) entirely to one split while stratifying by category.

    Because each of the 12 categories has exactly 10 product families, a 60/20/20 allocation
    assigns 6 families to train, 2 to validation, and 2 to test per category (72 / 24 / 24 total).
    """
    rng = np.random.default_rng(seed)

    # Confirm each family maps to exactly one category (no label conflicts within groups).
    family_cat_counts = products.groupby("family_id")["category"].nunique()
    if (family_cat_counts > 1).any():
        bad = family_cat_counts[family_cat_counts > 1].index.tolist()
        raise ValueError(f"Family label conflict detected for families: {bad}")

    family_df = (
        products[["family_id", "category", "base_title"]]
        .drop_duplicates()
        .sort_values(["category", "family_id"])
        .reset_index(drop=True)
    )

    assignments: dict[str, str] = {}
    for category, group in family_df.groupby("category", sort=True):
        fam_ids = group["family_id"].tolist()
        n = len(fam_ids)
        perm = rng.permutation(n)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_train + n_val >= n:
            n_val = max(1, n - n_train - 1)
        for idx, pos in enumerate(perm):
            fid = fam_ids[pos]
            if idx < n_train:
                assignments[fid] = "train"
            elif idx < n_train + n_val:
                assignments[fid] = "val"
            else:
                assignments[fid] = "test"

    df = products.copy()
    df["split"] = df["family_id"].map(assignments)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # Strict zero-leakage verification
    splits = {"train": train_df, "val": val_df, "test": test_df}
    leakage_checks: dict[str, int] = {}
    for col in ("family_id", "title_norm", "base_title_norm", "description_norm", "product_id"):
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = len(set(splits[a][col]).intersection(set(splits[b][col])))
            leakage_checks[f"{col}_{a}_vs_{b}"] = overlap
            if overlap != 0:
                raise AssertionError(f"LEAKAGE DETECTED: {overlap} overlapping {col} between {a} and {b}!")

    all_categories = sorted(df["category"].unique().tolist())
    for name, sdf in splits.items():
        missing_cats = set(all_categories) - set(sdf["category"].unique())
        if missing_cats:
            raise AssertionError(f"Split '{name}' missing categories: {missing_cats}")

    # Build summary
    summary: dict[str, Any] = {
        "random_seed": seed,
        "strategy": "stratified_group_split_by_product_family",
        "target_group_ratios": {"train": train_ratio, "val": val_ratio, "test": round(1 - train_ratio - val_ratio, 2)},
        "total_rows": int(len(df)),
        "total_groups": int(df["family_id"].nunique()),
        "total_categories": len(all_categories),
        "splits": {},
        "leakage_checks": leakage_checks,
        "all_categories_present_in_all_splits": True,
        "zero_leakage_verified": all(v == 0 for v in leakage_checks.values()),
    }
    for name, sdf in splits.items():
        summary["splits"][name] = {
            "rows": int(len(sdf)),
            "row_share": round(float(len(sdf) / len(df)), 4),
            "groups": int(sdf["family_id"].nunique()),
            "group_share": round(float(sdf["family_id"].nunique() / df["family_id"].nunique()), 4),
            "unique_titles": int(sdf["title_norm"].nunique()),
            "unique_descriptions": int(sdf["description_norm"].nunique()),
            "category_row_counts": sdf["category"].value_counts().sort_index().to_dict(),
            "category_group_counts": sdf.groupby("category")["family_id"].nunique().sort_index().to_dict(),
        }

    return train_df, val_df, test_df, summary


def main() -> None:
    raw = pd.read_csv(PRODUCTS_FILE, encoding="utf-8-sig")
    clean = preprocess_products(raw)
    train_df, val_df, test_df, summary = create_stratified_group_splits(clean, seed=RANDOM_SEED)

    # Save cleaned full dataset with split label (for audit/catalog browsing)
    full_with_split = pd.concat([train_df, val_df, test_df], ignore_index=True).sort_values("product_id")
    full_with_split.to_csv(CLEAN_PRODUCTS_FILE, index=False, encoding="utf-8")

    train_df.to_csv(TRAIN_SPLIT_FILE, index=False, encoding="utf-8")
    val_df.to_csv(VAL_SPLIT_FILE, index=False, encoding="utf-8")
    test_df.to_csv(TEST_SPLIT_FILE, index=False, encoding="utf-8")

    (METRICS_DIR / "split_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== GROUP-AWARE STRATIFIED SPLITS CREATED ===")
    for name, info in summary["splits"].items():
        print(
            f"  {name:5s}: {info['rows']:4d} rows ({info['row_share']*100:5.1f}%), "
            f"{info['groups']:2d} groups ({info['group_share']*100:5.1f}%), "
            f"{info['unique_titles']:3d} titles, {info['unique_descriptions']:2d} descs"
        )
    print(f"  Zero leakage verified: {summary['zero_leakage_verified']}")
    print(f"  All 12 categories in all splits: {summary['all_categories_present_in_all_splits']}")


if __name__ == "__main__":
    main()
