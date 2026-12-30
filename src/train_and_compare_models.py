"""Phase 5: Group-aware CV model comparison across MultinomialNB, ComplementNB, and LogisticRegression."""
from __future__ import annotations

import json
import time
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

from src.config import (
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    TRAIN_SPLIT_FILE,
    VAL_SPLIT_FILE,
)
from src.preprocessing import build_input_text


def make_candidate_specs() -> list[dict[str, Any]]:
    return [
        {
            "name": "MultinomialNB (Word 1-2)",
            "family": "MultinomialNB",
            "features": "word(1,2)",
            "pipeline": Pipeline([
                ("vec", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
                ("clf", MultinomialNB()),
            ]),
            "param_grid": {"clf__alpha": [0.05, 0.1, 0.25, 0.5, 1.0]},
        },
        {
            "name": "MultinomialNB (Word+Char)",
            "family": "MultinomialNB",
            "features": "word(1,2)+char_wb(3,5)",
            "pipeline": Pipeline([
                ("vec", FeatureUnion([
                    ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
                    ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                ])),
                ("clf", MultinomialNB()),
            ]),
            "param_grid": {"clf__alpha": [0.05, 0.1, 0.25, 0.5, 1.0]},
        },
        {
            "name": "ComplementNB (Word 1-2)",
            "family": "ComplementNB",
            "features": "word(1,2)",
            "pipeline": Pipeline([
                ("vec", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
                ("clf", ComplementNB()),
            ]),
            "param_grid": {"clf__alpha": [0.05, 0.1, 0.25, 0.5, 1.0]},
        },
        {
            "name": "ComplementNB (Word+Char)",
            "family": "ComplementNB",
            "features": "word(1,2)+char_wb(3,5)",
            "pipeline": Pipeline([
                ("vec", FeatureUnion([
                    ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
                    ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                ])),
                ("clf", ComplementNB()),
            ]),
            "param_grid": {"clf__alpha": [0.05, 0.1, 0.25, 0.5, 1.0]},
        },
        {
            "name": "LogisticRegression (Word 1-2)",
            "family": "LogisticRegression",
            "features": "word(1,2)",
            "pipeline": Pipeline([
                ("vec", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
                ("clf", LogisticRegression(max_iter=1500, random_state=RANDOM_SEED)),
            ]),
            "param_grid": {"clf__C": [0.5, 1.0, 2.0, 5.0, 10.0]},
        },
        {
            "name": "LogisticRegression (Char 3-5)",
            "family": "LogisticRegression",
            "features": "char_wb(3,5)",
            "pipeline": Pipeline([
                ("vec", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                ("clf", LogisticRegression(max_iter=1500, random_state=RANDOM_SEED)),
            ]),
            "param_grid": {"clf__C": [0.5, 1.0, 2.0, 5.0, 10.0]},
        },
        {
            "name": "LogisticRegression (Word+Char)",
            "family": "LogisticRegression",
            "features": "word(1,2)+char_wb(3,5)",
            "pipeline": Pipeline([
                ("vec", FeatureUnion([
                    ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
                    ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                ])),
                ("clf", LogisticRegression(max_iter=1500, random_state=RANDOM_SEED)),
            ]),
            "param_grid": {"clf__C": [0.5, 1.0, 2.0, 5.0, 10.0]},
        },
    ]


def evaluate_metrics(y_true: pd.Series, y_pred: np.ndarray, labels: list[str]) -> dict[str, float]:
    acc = float(accuracy_score(y_true, y_pred))
    pm, rm, f1m, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    pw, rw, f1w, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(pm), 4),
        "macro_recall": round(float(rm), 4),
        "macro_f1": round(float(f1m), 4),
        "weighted_precision": round(float(pw), 4),
        "weighted_recall": round(float(rw), 4),
        "weighted_f1": round(float(f1w), 4),
    }


def main() -> None:
    train_df = pd.read_csv(TRAIN_SPLIT_FILE)
    val_df = pd.read_csv(VAL_SPLIT_FILE)
    labels = sorted(train_df["category"].unique().tolist())

    # 6 families per category in train -> 6-fold StratifiedGroupKFold (1 unseen family/cat per fold!)
    cv = StratifiedGroupKFold(n_splits=6)
    groups_train = train_df["family_id"]
    y_train = train_df["category"]
    y_val = val_df["category"]

    all_rows = []
    best_by_mode: dict[str, dict[str, Any]] = {}

    for mode in ("title_only", "title_plus_description"):
        X_train = build_input_text(train_df["product_title_clean"], train_df["description_clean"], mode=mode)
        X_val = build_input_text(val_df["product_title_clean"], val_df["description_clean"], mode=mode)
        print(f"\n=== MODE: {mode} (6-fold StratifiedGroupKFold on train families) ===")

        best_score = -1.0
        best_entry = None

        for spec in make_candidate_specs():
            t0 = time.perf_counter()
            gs = GridSearchCV(
                estimator=spec["pipeline"],
                param_grid=spec["param_grid"],
                cv=cv,
                scoring="accuracy",
                n_jobs=1,
                refit=True,
            )
            gs.fit(X_train, y_train, groups=groups_train)
            dur = time.perf_counter() - t0

            best_pipe = gs.best_estimator_
            train_pred = best_pipe.predict(X_train)
            val_pred = best_pipe.predict(X_val)

            tr_m = evaluate_metrics(y_train, train_pred, labels)
            va_m = evaluate_metrics(y_val, val_pred, labels)

            val_tmp = val_df[["family_id", "category"]].copy()
            val_tmp["pred"] = val_pred
            fam_acc = float(
                val_tmp.groupby("family_id")
                .agg(t=("category", "first"), p=("pred", lambda s: s.mode().iloc[0]))
                .eval("t == p")
                .mean()
            )

            cv_std = float(gs.cv_results_["std_test_score"][gs.best_index_])

            row = {
                "mode": mode,
                "model_name": spec["name"],
                "family": spec["family"],
                "features": spec["features"],
                "best_params": json.dumps(gs.best_params_),
                "cv_mean_accuracy": round(float(gs.best_score_), 4),
                "cv_std_accuracy": round(cv_std, 4),
                "train_accuracy": tr_m["accuracy"],
                "val_accuracy": va_m["accuracy"],
                "val_family_accuracy": round(fam_acc, 4),
                "val_macro_precision": va_m["macro_precision"],
                "val_macro_recall": va_m["macro_recall"],
                "val_macro_f1": va_m["macro_f1"],
                "val_weighted_f1": va_m["weighted_f1"],
                "fit_cv_seconds": round(dur, 3),
            }
            all_rows.append(row)
            print(
                f"  {spec['name']:32s} | CV={row['cv_mean_accuracy']*100:5.2f}%±{row['cv_std_accuracy']*100:4.2f}% "
                f"| Val={row['val_accuracy']*100:5.2f}% (fam={fam_acc*100:5.2f}%) "
                f"| MacroF1={row['val_macro_f1']:.4f} | params={gs.best_params_}"
            )

            if (row["cv_mean_accuracy"], row["val_accuracy"]) > (best_score, best_entry["val_accuracy"] if best_entry else -1):
                best_score = row["cv_mean_accuracy"]
                best_entry = {**row}

        best_by_mode[mode] = best_entry

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(METRICS_DIR / "sklearn_model_comparison.csv", index=False, encoding="utf-8")
    (METRICS_DIR / "sklearn_model_comparison.json").write_text(
        json.dumps({"results": all_rows, "best_by_cv": best_by_mode}, indent=2),
        encoding="utf-8",
    )

    # Error analysis for best title_only and best title_plus_description on validation
    print("\n=== BEST LIGHTWEIGHT MODELS (BY TRAIN-ONLY GROUP CV) ===")
    for mode, info in best_by_mode.items():
        print(f"  {mode}: {info['model_name']} | CV={info['cv_mean_accuracy']*100:.2f}% | Val={info['val_accuracy']*100:.2f}% | MacroF1={info['val_macro_f1']:.4f}")

    # Print sample per-family validation predictions for ComplementNB (Word+Char) title+desc & title_only
    print("\n=== DIAGNOSTIC: BEST VAL-ACC MODEL PER MODE ===")
    for mode in ("title_only", "title_plus_description"):
        sub = res_df[res_df["mode"] == mode].sort_values(["val_accuracy", "cv_mean_accuracy"], ascending=False).iloc[0]
        print(f"  {mode}: {sub['model_name']} | CV={sub['cv_mean_accuracy']*100:.2f}% | Val={sub['val_accuracy']*100:.2f}% | MacroF1={sub['val_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
