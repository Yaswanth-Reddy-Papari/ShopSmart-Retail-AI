"""Step 3: Class-imbalance weighting & expanded n-gram experiments (train-only 6-fold StratifiedGroupKFold)."""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline

from src.config import METRICS_DIR, RANDOM_SEED, TRAIN_SPLIT_FILE, VAL_SPLIT_FILE
from src.preprocessing import build_input_text


def _eval(y_true: pd.Series, y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    pm, rm, f1m, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    pw, rw, f1w, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    pet = rep["Pet Supplies"]
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(pm), 4),
        "macro_recall": round(float(rm), 4),
        "macro_f1": round(float(f1m), 4),
        "weighted_f1": round(float(f1w), 4),
        "pet_supplies_precision": round(float(pet["precision"]), 4),
        "pet_supplies_recall": round(float(pet["recall"]), 4),
        "pet_supplies_f1": round(float(pet["f1-score"]), 4),
    }


def _vec_configs() -> list[tuple[str, Any]]:
    return [
        ("word(1,1)", TfidfVectorizer(lowercase=True, ngram_range=(1, 1), sublinear_tf=True)),
        ("word(1,2)", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
        ("word(1,3)", TfidfVectorizer(lowercase=True, ngram_range=(1, 3), sublinear_tf=True)),
        ("char_wb(3,5)", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        (
            "word(1,2)+char_wb(3,5)",
            FeatureUnion([
                ("w", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
                ("c", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ]),
        ),
        (
            "word(1,3)+char_wb(3,5)",
            FeatureUnion([
                ("w", TfidfVectorizer(lowercase=True, ngram_range=(1, 3), sublinear_tf=True)),
                ("c", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ]),
        ),
    ]


def main() -> None:
    train_df = pd.read_csv(TRAIN_SPLIT_FILE)
    val_df = pd.read_csv(VAL_SPLIT_FILE)
    labels = sorted(train_df["category"].unique().tolist())

    cv = StratifiedGroupKFold(n_splits=6)
    rows: list[dict[str, Any]] = []

    print("=== WEEK 3: N-GRAM & CLASS-IMBALANCE WEIGHTING EXPERIMENTS ===", flush=True)
    for mode in ("title_only", "title_plus_description"):
        X_tr = build_input_text(train_df["product_title_clean"], train_df["description_clean"], mode=mode)
        X_va = build_input_text(val_df["product_title_clean"], val_df["description_clean"], mode=mode)
        y_tr = train_df["category"]
        y_va = val_df["category"]
        groups_tr = train_df["family_id"]

        for vec_name, vec in _vec_configs():
            for cw in (None, "balanced"):
                cw_lbl = "balanced" if cw == "balanced" else "none"
                t0 = time.perf_counter()
                pipe = Pipeline([
                    ("vec", vec),
                    ("clf", LogisticRegression(class_weight=cw, max_iter=1500, random_state=RANDOM_SEED)),
                ])
                gs = GridSearchCV(
                    pipe,
                    param_grid={"clf__C": [0.5, 1.0, 2.0, 5.0, 10.0]},
                    cv=cv,
                    scoring="f1_macro",
                    n_jobs=1,
                    refit=True,
                )
                gs.fit(X_tr, y_tr, groups=groups_tr)
                dur = time.perf_counter() - t0
                pred_va = gs.predict(X_va)
                m = _eval(y_va, pred_va, labels)

                row = {
                    "mode": mode,
                    "ngram_config": vec_name,
                    "class_weight": cw_lbl,
                    "best_C": float(gs.best_params_["clf__C"]),
                    "cv_macro_f1": round(float(gs.best_score_), 4),
                    "val_accuracy": m["accuracy"],
                    "val_macro_precision": m["macro_precision"],
                    "val_macro_recall": m["macro_recall"],
                    "val_macro_f1": m["macro_f1"],
                    "val_weighted_f1": m["weighted_f1"],
                    "pet_supplies_recall": m["pet_supplies_recall"],
                    "pet_supplies_f1": m["pet_supplies_f1"],
                    "fit_seconds": round(dur, 2),
                }
                rows.append(row)
                print(
                    f"  {mode:22s} | {vec_name:23s} | cw={cw_lbl:8s} | C={row['best_C']:4.1f} "
                    f"| CV_F1={row['cv_macro_f1']:.4f} | Val={row['val_accuracy']*100:5.2f}% "
                    f"| MF1={row['val_macro_f1']:.4f} | PetRec={row['pet_supplies_recall']*100:5.1f}%",
                    flush=True,
                )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(METRICS_DIR / "week3_ngram_imbalance_experiments.csv", index=False, encoding="utf-8")

    # Summary comparing class_weight=None vs balanced
    summary = {
        "class_imbalance_note": (
            "11 categories contain 420 records each (8.40% share); Pet Supplies contains 380 records (7.60% share), "
            "an imbalance ratio of only 1.11:1. Oversampling (SMOTE) is intentionally avoided because exact text "
            "duplication already exists and oversampling before splitting would introduce severe leakage."
        ),
        "avg_val_macro_f1_by_class_weight": {
            cw: round(float(sub["val_macro_f1"].mean()), 4)
            for cw, sub in df_out.groupby("class_weight")
        },
        "avg_pet_recall_by_class_weight": {
            cw: round(float(sub["pet_supplies_recall"].mean()), 4)
            for cw, sub in df_out.groupby("class_weight")
        },
        "best_per_mode": {},
    }
    for mode in ("title_only", "title_plus_description"):
        best_r = df_out[df_out["mode"] == mode].sort_values(["cv_macro_f1", "val_macro_f1"], ascending=False).iloc[0]
        summary["best_per_mode"][mode] = best_r.to_dict()

    (METRICS_DIR / "week3_ngram_imbalance_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved outputs/metrics/week3_ngram_imbalance_experiments.csv & summary JSON", flush=True)


if __name__ == "__main__":
    main()
