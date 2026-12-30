"""Week 1 Baseline Model: TF-IDF + Logistic Regression (title-only & title+description)."""
from __future__ import annotations

import json
import shutil
import time
from datetime import datetime, timezone
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

from src.config import (
    CLEAN_PRODUCTS_FILE,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    TRAIN_SPLIT_FILE,
    VAL_SPLIT_FILE,
    WEEK1_DIR,
)
from src.preprocessing import build_input_text

plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.dpi": 200,
    "font.sans-serif": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
})

PALETTE_PRIMARY = "#1E3A5F"
PALETTE_ACCENT = "#0D9488"
PALETTE_MUTED = "#64748B"


def _evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    per_class_raw = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    per_class = {
        lbl: {
            "precision": round(float(per_class_raw[lbl]["precision"]), 4),
            "recall": round(float(per_class_raw[lbl]["recall"]), 4),
            "f1": round(float(per_class_raw[lbl]["f1-score"]), 4),
            "support": int(per_class_raw[lbl]["support"]),
        }
        for lbl in labels
    }
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_precision": round(float(p_wt), 4),
        "weighted_recall": round(float(r_wt), 4),
        "weighted_f1": round(float(f1_wt), 4),
        "per_class": per_class,
    }


def _train_single_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    labels: list[str],
    mode: str,
) -> tuple[Pipeline, dict[str, Any], np.ndarray, np.ndarray]:
    X_train = build_input_text(train_df["product_title_clean"], train_df["description_clean"], mode=mode)
    y_train = train_df["category"]
    X_val = build_input_text(val_df["product_title_clean"], val_df["description_clean"], mode=mode)
    y_val = val_df["category"]

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=1,
            ),
        ),
        (
            "clf",
            LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=RANDOM_SEED,
            ),
        ),
    ])

    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_duration_sec = time.perf_counter() - t0

    train_pred = pipeline.predict(X_train)
    t1 = time.perf_counter()
    val_pred = pipeline.predict(X_val)
    val_infer_sec = time.perf_counter() - t1
    val_proba = pipeline.predict_proba(X_val)

    train_metrics = _evaluate_predictions(y_train, train_pred, labels)
    val_metrics = _evaluate_predictions(y_val, val_pred, labels)

    # Also compute family-level validation accuracy (each family = 1 vote / unique description)
    val_tmp = val_df[["family_id", "category"]].copy()
    val_tmp["pred"] = val_pred
    fam_eval = val_tmp.groupby("family_id").agg(
        true_cat=("category", "first"),
        pred_cat=("pred", lambda s: s.mode().iloc[0]),
    )
    val_family_acc = float((fam_eval["true_cat"] == fam_eval["pred_cat"]).mean())

    result = {
        "mode": mode,
        "vectorizer": "TfidfVectorizer(lowercase=True, ngram_range=(1,2), sublinear_tf=True, min_df=1)",
        "classifier": "LogisticRegression(C=1.0, max_iter=1000, random_state=42)",
        "vocab_size": int(len(pipeline.named_steps["tfidf"].vocabulary_)),
        "train_duration_seconds": round(train_duration_sec, 4),
        "val_inference_seconds": round(val_infer_sec, 4),
        "train_accuracy": train_metrics["accuracy"],
        "val_accuracy": val_metrics["accuracy"],
        "val_family_level_accuracy": round(val_family_acc, 4),
        "val_macro_precision": val_metrics["macro_precision"],
        "val_macro_recall": val_metrics["macro_recall"],
        "val_macro_f1": val_metrics["macro_f1"],
        "val_weighted_f1": val_metrics["weighted_f1"],
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
    }
    return pipeline, result, val_pred, val_proba


def plot_category_distribution(products: pd.DataFrame) -> None:
    counts = products["category"].value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    colors = [PALETTE_ACCENT if c == counts.min() else PALETTE_PRIMARY for c in counts.values]
    bars = ax.barh(counts.index, counts.values, color=colors, height=0.68)
    for bar, val in zip(bars, counts.values):
        ax.text(val + 6, bar.get_y() + bar.get_height() / 2, f"{val} ({val/len(products)*100:.1f}%)",
                va="center", fontsize=8.5, color="#1E293B")
    ax.set_xlim(0, counts.max() * 1.18)
    ax.set_title("ShopSmart Product Catalog: Category Distribution (n = 5,000)", fontsize=12, fontweight="bold", pad=12, color="#0F172A")
    ax.set_xlabel("Number of Product Records", fontsize=9.5, color="#334155")
    ax.grid(axis="x", linestyle="--", alpha=0.4, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "category_distribution.png")
    plt.close(fig)


def plot_text_length_distribution(products: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    axes[0].hist(products["title_word_count"], bins=range(1, products["title_word_count"].max() + 2),
                 color=PALETTE_PRIMARY, edgecolor="white", alpha=0.92, align="left")
    axes[0].axvline(products["title_word_count"].mean(), color="#DC2626", linestyle="--", linewidth=1.4,
                    label=f"Mean: {products['title_word_count'].mean():.1f} words")
    axes[0].set_title("Product Title Word Count", fontsize=11, fontweight="bold", color="#0F172A")
    axes[0].set_xlabel("Words per Title")
    axes[0].set_ylabel("Product Count")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].hist(products["desc_word_count"], bins=15,
                 color=PALETTE_ACCENT, edgecolor="white", alpha=0.92)
    axes[1].axvline(products["desc_word_count"].mean(), color="#DC2626", linestyle="--", linewidth=1.4,
                    label=f"Mean: {products['desc_word_count'].mean():.1f} words")
    axes[1].set_title("Product Description Word Count", fontsize=11, fontweight="bold", color="#0F172A")
    axes[1].set_xlabel("Words per Description")
    axes[1].set_ylabel("Product Count")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle("Text Length Distributions (Clean Catalog, n = 5,000)", fontsize=12.5, fontweight="bold", y=1.02, color="#0F172A")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "text_length_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_data_quality_summary(quality_report: dict[str, Any]) -> None:
    pc = quality_report["product_catalog"]
    rv = quality_report["product_reviews"]
    labels = [
        "Product Records",
        "Unique Product IDs",
        "Unique Titles",
        "Unique Descriptions",
        "Product Families",
        "Review Records",
        "Unique Review Texts",
    ]
    values = [
        pc["rows"],
        pc["unique_product_ids"],
        pc["unique_titles_raw"],
        pc["unique_descriptions_raw"],
        pc["unique_product_families"],
        rv["rows"],
        rv["unique_review_texts"],
    ]
    colors = [
        PALETTE_PRIMARY,
        PALETTE_PRIMARY,
        "#2563EB",
        "#0EA5E9",
        PALETTE_ACCENT,
        PALETTE_MUTED,
        "#D97706",
    ]
    fig, ax = plt.subplots(figsize=(9.5, 4.7))
    bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1], height=0.62)
    for bar, val in zip(bars, values[::-1]):
        ax.text(val + 70, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=9, fontweight="bold", color="#1E293B")
    ax.set_xlim(0, max(values) * 1.15)
    ax.set_title("Data Quality & Cardinality Summary (Repetition Audit)", fontsize=12, fontweight="bold", pad=12, color="#0F172A")
    ax.set_xlabel("Count", fontsize=9.5, color="#334155")
    ax.grid(axis="x", linestyle="--", alpha=0.4, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    note = (
        f"Catalog missing values: 0 | Exact duplicates: 0 | Desc→Category conflicts: 0 | "
        f"Reviews↔Catalog ID overlap: 0 | E-comm JSON: 50 purchase_prediction cases (excluded from category eval)"
    )
    fig.text(0.5, -0.04, note, ha="center", fontsize=8, color="#475569", style="italic")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "data_quality_summary.png", bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    labels: list[str],
    title: str,
    output_path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    short_labels = [l.replace("Beauty & Personal Care", "Beauty & Care")
                     .replace("Sports & Outdoors", "Sports")
                     .replace("Health & Wellness", "Health")
                     .replace("Home & Kitchen", "Home & Kitch.")
                     .replace("Office Supplies", "Office")
                     .replace("Pet Supplies", "Pet Supp.")
                     .replace("Grocery & Food", "Grocery")
                     .replace("Toys & Games", "Toys & Games")
                    for l in labels]
    fig, ax = plt.subplots(figsize=(9.5, 7.6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=short_labels,
        yticklabels=short_labels,
        cbar_kws={"label": "Number of Validation Products"},
        linewidths=0.5,
        linecolor="#E2E8F0",
        ax=ax,
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12, color="#0F172A")
    ax.set_xlabel("Predicted Category", fontsize=10, fontweight="bold", labelpad=8)
    ax.set_ylabel("True Category", fontsize=10, fontweight="bold", labelpad=8)
    plt.xticks(rotation=35, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    products = pd.read_csv(CLEAN_PRODUCTS_FILE)
    train_df = pd.read_csv(TRAIN_SPLIT_FILE)
    val_df = pd.read_csv(VAL_SPLIT_FILE)
    labels = sorted(train_df["category"].unique().tolist())

    quality_report = json.loads((METRICS_DIR / "data_quality_report.json").read_text(encoding="utf-8"))
    split_summary = json.loads((METRICS_DIR / "split_summary.json").read_text(encoding="utf-8"))

    # Majority-class baseline (fit strictly on train)
    majority_class = str(train_df["category"].value_counts().idxmax())
    maj_val_pred = np.array([majority_class] * len(val_df))
    maj_metrics = _evaluate_predictions(val_df["category"], maj_val_pred, labels)

    # Train both baseline configurations
    pipe_title, res_title, pred_title, proba_title = _train_single_baseline(train_df, val_df, labels, mode="title_only")
    pipe_both, res_both, pred_both, proba_both = _train_single_baseline(train_df, val_df, labels, mode="title_plus_description")

    # Save baseline artifacts (title_plus_description + title_only stored cleanly in one bundle)
    baseline_bundle = {
        "title_only_pipeline": pipe_title,
        "title_plus_description_pipeline": pipe_both,
        "classes": labels,
        "random_seed": RANDOM_SEED,
        "model_type": "TF-IDF (1-2 ngrams) + Logistic Regression (Week 1 Baseline)",
    }
    joblib.dump(baseline_bundle, MODELS_DIR / "baseline_logistic_regression.joblib")

    # Save validation predictions CSV for both modes
    preds_df = pd.DataFrame({
        "product_id": val_df["product_id"],
        "family_id": val_df["family_id"],
        "product_title": val_df["product_title_clean"],
        "true_category": val_df["category"],
        "pred_title_only": pred_title,
        "conf_title_only": np.round(proba_title.max(axis=1), 4),
        "correct_title_only": (pred_title == val_df["category"].values),
        "pred_title_plus_desc": pred_both,
        "conf_title_plus_desc": np.round(proba_both.max(axis=1), 4),
        "correct_title_plus_desc": (pred_both == val_df["category"].values),
    })
    preds_df.to_csv(METRICS_DIR / "baseline_predictions.csv", index=False, encoding="utf-8")

    # Generate Week 1 EDA + Baseline charts
    plot_category_distribution(products)
    plot_text_length_distribution(products)
    plot_data_quality_summary(quality_report)
    plot_confusion_matrix(
        val_df["category"],
        pred_title,
        labels,
        f"Week 1 Baseline Confusion Matrix — Title-Only (Val Acc: {res_title['val_accuracy']*100:.2f}%)",
        FIGURES_DIR / "baseline_confusion_matrix_title_only.png",
    )
    # Primary Week 1 confusion matrix (title + description, matching full client brief input features)
    plot_confusion_matrix(
        val_df["category"],
        pred_both,
        labels,
        f"Week 1 Baseline Confusion Matrix — Title + Description (Val Acc: {res_both['val_accuracy']*100:.2f}%)",
        FIGURES_DIR / "baseline_confusion_matrix.png",
    )

    baseline_results: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "evaluation_protocol": "Group-aware stratified split by product family (60/20/20). Zero overlap across splits. Test set untouched.",
        "split_sizes": {
            "train_rows": split_summary["splits"]["train"]["rows"],
            "train_groups": split_summary["splits"]["train"]["groups"],
            "val_rows": split_summary["splits"]["val"]["rows"],
            "val_groups": split_summary["splits"]["val"]["groups"],
            "test_rows_untouched": split_summary["splits"]["test"]["rows"],
            "test_groups_untouched": split_summary["splits"]["test"]["groups"],
        },
        "majority_class_baseline": {
            "majority_class": majority_class,
            "val_accuracy": maj_metrics["accuracy"],
            "val_macro_f1": maj_metrics["macro_f1"],
        },
        "title_only": res_title,
        "title_plus_description": res_both,
        "acceptance_criterion_82_pct": {
            "threshold": 0.82,
            "title_only_meets": bool(res_title["val_accuracy"] >= 0.82),
            "title_plus_description_meets": bool(res_both["val_accuracy"] >= 0.82),
        },
    }
    (METRICS_DIR / "baseline_results.json").write_text(
        json.dumps(baseline_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Preserve Week 1 baseline evidence in SUBMISSION_READY/01_Week_1_Milestone/
    WEEK1_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(METRICS_DIR / "baseline_results.json", WEEK1_DIR / "baseline_results.json")
    shutil.copy2(FIGURES_DIR / "baseline_confusion_matrix.png", WEEK1_DIR / "baseline_confusion_matrix.png")

    print("=== WEEK 1 BASELINE COMPLETE ===")
    print(f"Majority baseline val acc : {maj_metrics['accuracy']*100:.2f}% (class: {majority_class})")
    print(
        f"Title-Only LR             : train={res_title['train_accuracy']*100:.2f}%, "
        f"val={res_title['val_accuracy']*100:.2f}% (fam={res_title['val_family_level_accuracy']*100:.2f}%), "
        f"macro_F1={res_title['val_macro_f1']:.4f}, dur={res_title['train_duration_seconds']:.3f}s"
    )
    print(
        f"Title+Description LR      : train={res_both['train_accuracy']*100:.2f}%, "
        f"val={res_both['val_accuracy']*100:.2f}% (fam={res_both['val_family_level_accuracy']*100:.2f}%), "
        f"macro_F1={res_both['val_macro_f1']:.4f}, dur={res_both['train_duration_seconds']:.3f}s"
    )


if __name__ == "__main__":
    main()
