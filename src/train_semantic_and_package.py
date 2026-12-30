"""Phase 5 & 6: Evaluate compact pretrained semantic encoders + LR, compare vs sklearn models, and package winner."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from transformers import AutoModel, AutoTokenizer

from src.config import (
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    TEST_SPLIT_FILE,
    TRAIN_SPLIT_FILE,
    VAL_SPLIT_FILE,
)
from src.preprocessing import build_input_text
from src.semantic_model import LocalEmbeddingClassifier, encode_texts

plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.dpi": 200,
    "font.sans-serif": "DejaVu Sans",
})

ENCODER_CANDIDATES = [
    {
        "slug": "all-MiniLM-L6-v2",
        "hf_id": "sentence-transformers/all-MiniLM-L6-v2",
        "display_name": "MiniLM-L6-v2 Embeddings + Logistic Regression",
        "pooling": "mean",
        "query_prefix": "",
        "max_length": 128,
    },
    {
        "slug": "bge-small-en-v1.5",
        "hf_id": "BAAI/bge-small-en-v1.5",
        "display_name": "BGE-Small-EN-v1.5 Embeddings + Logistic Regression",
        "pooling": "cls",
        "query_prefix": "",
        "max_length": 128,
    },
]


def _ensure_local_encoder(cfg: dict[str, Any]) -> Path:
    local_dir = MODELS_DIR / "encoders" / cfg["slug"]
    if (local_dir / "config.json").exists():
        print(f"[CACHE] Using existing local encoder: {local_dir}")
        return local_dir
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[DOWNLOAD] Fetching {cfg['hf_id']} -> {local_dir}")
    tok = AutoTokenizer.from_pretrained(cfg["hf_id"])
    mdl = AutoModel.from_pretrained(cfg["hf_id"])
    tok.save_pretrained(local_dir)
    mdl.save_pretrained(local_dir)
    return local_dir


def _metrics_dict(y_true: pd.Series, y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    pm, rm, f1m, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    pw, rw, f1w, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    per_class = {
        lbl: {
            "precision": round(float(rep[lbl]["precision"]), 4),
            "recall": round(float(rep[lbl]["recall"]), 4),
            "f1": round(float(rep[lbl]["f1-score"]), 4),
            "support": int(rep[lbl]["support"]),
        }
        for lbl in labels
    }
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(pm), 4),
        "macro_recall": round(float(rm), 4),
        "macro_f1": round(float(f1m), 4),
        "weighted_precision": round(float(pw), 4),
        "weighted_recall": round(float(rw), 4),
        "weighted_f1": round(float(f1w), 4),
        "per_class": per_class,
    }


def _family_acc(df: pd.DataFrame, y_pred: np.ndarray) -> float:
    tmp = df[["family_id", "category"]].copy()
    tmp["pred"] = y_pred
    fam = tmp.groupby("family_id").agg(t=("category", "first"), p=("pred", lambda s: s.mode().iloc[0]))
    return round(float((fam["t"] == fam["p"]).mean()), 4)


def _short_labels(labels: list[str]) -> list[str]:
    return [
        l.replace("Beauty & Personal Care", "Beauty & Care")
         .replace("Sports & Outdoors", "Sports")
         .replace("Health & Wellness", "Health")
         .replace("Home & Kitchen", "Home & Kitch.")
         .replace("Office Supplies", "Office")
         .replace("Pet Supplies", "Pet Supp.")
         .replace("Grocery & Food", "Grocery")
        for l in labels
    ]


def _plot_confusion_matrices(
    y_val: pd.Series,
    pred_val_both: np.ndarray,
    pred_val_title: np.ndarray,
    y_test: pd.Series,
    pred_test_both: np.ndarray,
    labels: list[str],
    model_name: str,
) -> None:
    slabels = _short_labels(labels)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4))

    for ax, yt, yp, title in (
        (axes[0], y_val, pred_val_both, f"Validation — Title + Desc ({accuracy_score(y_val, pred_val_both)*100:.2f}%)"),
        (axes[1], y_val, pred_val_title, f"Validation — Title Only ({accuracy_score(y_val, pred_val_title)*100:.2f}%)"),
    ):
        cm = confusion_matrix(yt, yp, labels=labels)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=slabels, yticklabels=slabels,
                    linewidths=0.4, linecolor="#E2E8F0", cbar=False, ax=ax)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Predicted", fontsize=9.5)
        ax.set_ylabel("True", fontsize=9.5)
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        ax.tick_params(axis="y", rotation=0, labelsize=8)

    fig.suptitle(f"Final Model Confusion Matrices — {model_name}", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "final_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # Separate held-out test confusion matrix
    fig2, ax2 = plt.subplots(figsize=(9.2, 7.3))
    cm_t = confusion_matrix(y_test, pred_test_both, labels=labels)
    sns.heatmap(cm_t, annot=True, fmt="d", cmap="Teal" if False else "Blues",
                xticklabels=slabels, yticklabels=slabels, linewidths=0.5, linecolor="#E2E8F0",
                cbar_kws={"label": "Held-out Test Products"}, ax=ax2)
    ax2.set_title(
        f"Held-Out Test Confusion Matrix — {model_name} (Title+Desc: {accuracy_score(y_test, pred_test_both)*100:.2f}%)",
        fontsize=11.5, fontweight="bold", pad=12,
    )
    ax2.set_xlabel("Predicted Category", fontsize=10, fontweight="bold")
    ax2.set_ylabel("True Category", fontsize=10, fontweight="bold")
    plt.xticks(rotation=35, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    fig2.tight_layout()
    fig2.savefig(FIGURES_DIR / "final_test_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig2)


def _plot_model_comparison(results_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)
    for ax, mode, title in (
        (axes[0], "title_only", "Title-Only Validation Accuracy (%)"),
        (axes[1], "title_plus_description", "Title + Description Validation Accuracy (%)"),
    ):
        sub = results_df[results_df["mode"] == mode].sort_values("val_accuracy", ascending=True)
        colors = ["#0D9488" if v >= 0.82 else "#1E3A5F" if v >= 0.50 else "#64748B" for v in sub["val_accuracy"]]
        bars = ax.barh(sub["model_name"], sub["val_accuracy"] * 100, color=colors, height=0.65)
        ax.axvline(82.0, color="#DC2626", linestyle="--", linewidth=1.4, label="82% Acceptance Target")
        for bar, val in zip(bars, sub["val_accuracy"] * 100):
            ax.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.2, fontweight="bold")
        ax.set_xlim(0, 112)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Validation Accuracy (%)")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Leakage-Free Model Comparison (Stratified Group Split, 24 Unseen Val Families)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def _plot_per_category(val_metrics_both: dict[str, Any], val_metrics_title: dict[str, Any], labels: list[str]) -> None:
    slabels = _short_labels(labels)
    x = np.arange(len(labels))
    w = 0.36
    f1_both = [val_metrics_both["per_class"][l]["f1"] * 100 for l in labels]
    f1_title = [val_metrics_title["per_class"][l]["f1"] * 100 for l in labels]

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.bar(x - w / 2, f1_both, width=w, label="Title + Description", color="#0D9488")
    ax.bar(x + w / 2, f1_title, width=w, label="Title Only", color="#1E3A5F")
    ax.axhline(82.0, color="#DC2626", linestyle="--", linewidth=1.2, label="82% Reference Line")
    ax.set_xticks(x)
    ax.set_xticklabels(slabels, rotation=32, ha="right", fontsize=8.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("F1 Score (%)")
    ax.set_title("Per-Category Validation F1 Scores (Final Production Model)", fontsize=12, fontweight="bold", pad=12)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "per_category_performance.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    train_df = pd.read_csv(TRAIN_SPLIT_FILE)
    val_df = pd.read_csv(VAL_SPLIT_FILE)
    test_df = pd.read_csv(TEST_SPLIT_FILE)
    labels = sorted(train_df["category"].unique().tolist())

    # Deduplicate to unique titles in train/val/test for fast, exact embedding computation
    unique_train = train_df[["title_norm", "product_title_clean", "description_clean", "category", "family_id"]].drop_duplicates("title_norm").reset_index(drop=True)
    unique_val = val_df[["title_norm", "product_title_clean", "description_clean", "category", "family_id"]].drop_duplicates("title_norm").reset_index(drop=True)
    unique_test = test_df[["title_norm", "product_title_clean", "description_clean", "category", "family_id"]].drop_duplicates("title_norm").reset_index(drop=True)

    cv = StratifiedGroupKFold(n_splits=6)
    all_semantic_rows: list[dict[str, Any]] = []
    fitted_artifacts: dict[str, dict[str, Any]] = {}

    for cfg in ENCODER_CANDIDATES:
        local_dir = _ensure_local_encoder(cfg)
        rel_dir = str(local_dir.relative_to(PROJECT_ROOT))
        tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
        mdl = AutoModel.from_pretrained(local_dir, local_files_only=True)
        mdl.eval()

        print(f"\n=== ENCODER: {cfg['display_name']} ===")
        fitted_artifacts[cfg["slug"]] = {"cfg": cfg, "rel_dir": rel_dir}

        for mode in ("title_only", "title_plus_description"):
            t_enc = time.perf_counter()
            X_tr_u = encode_texts(
                build_input_text(unique_train["product_title_clean"], unique_train["description_clean"], mode=mode),
                rel_dir, pooling=cfg["pooling"], max_length=cfg["max_length"], tokenizer=tok, model=mdl,
            )
            X_va_u = encode_texts(
                build_input_text(unique_val["product_title_clean"], unique_val["description_clean"], mode=mode),
                rel_dir, pooling=cfg["pooling"], max_length=cfg["max_length"], tokenizer=tok, model=mdl,
            )
            enc_dur = time.perf_counter() - t_enc

            # Map back to full rows for exact row-level evaluation
            tr_idx = unique_train.reset_index().set_index("title_norm")["index"]
            va_idx = unique_val.reset_index().set_index("title_norm")["index"]
            tr_map = train_df["title_norm"].map(tr_idx).to_numpy()
            va_map = val_df["title_norm"].map(va_idx).to_numpy()

            X_tr_full = X_tr_u[tr_map]
            X_va_full = X_va_u[va_map]

            t_fit = time.perf_counter()
            gs = GridSearchCV(
                estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_SEED),
                param_grid={"C": [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]},
                cv=cv,
                scoring="accuracy",
                n_jobs=1,
                refit=True,
            )
            # Fit CV on unique_train (equal weight per unique title/variant, zero duplicate bias)
            gs.fit(X_tr_u, unique_train["category"], groups=unique_train["family_id"])
            fit_dur = time.perf_counter() - t_fit

            best_clf = gs.best_estimator_
            # Also confirm train accuracy on full train
            tr_pred = best_clf.predict(X_tr_full)
            va_pred = best_clf.predict(X_va_full)
            va_proba = best_clf.predict_proba(X_va_full)

            tr_m = _metrics_dict(train_df["category"], tr_pred, labels)
            va_m = _metrics_dict(val_df["category"], va_pred, labels)
            fam_acc = _family_acc(val_df, va_pred)
            cv_std = float(gs.cv_results_["std_test_score"][gs.best_index_])

            row = {
                "mode": mode,
                "model_name": cfg["display_name"],
                "family": "PretrainedSemantic+LR",
                "features": f"{cfg['slug']} ({cfg['pooling']})",
                "best_params": json.dumps(gs.best_params_),
                "cv_mean_accuracy": round(float(gs.best_score_), 4),
                "cv_std_accuracy": round(cv_std, 4),
                "train_accuracy": tr_m["accuracy"],
                "val_accuracy": va_m["accuracy"],
                "val_family_accuracy": fam_acc,
                "val_macro_precision": va_m["macro_precision"],
                "val_macro_recall": va_m["macro_recall"],
                "val_macro_f1": va_m["macro_f1"],
                "val_weighted_f1": va_m["weighted_f1"],
                "fit_cv_seconds": round(enc_dur + fit_dur, 3),
            }
            all_semantic_rows.append(row)
            fitted_artifacts[cfg["slug"]][mode] = {
                "clf": best_clf,
                "row": row,
                "val_metrics": va_m,
                "val_pred": va_pred,
                "val_proba": va_proba,
                "tok": tok,
                "mdl": mdl,
            }
            print(
                f"  {mode:22s} | CV={row['cv_mean_accuracy']*100:5.2f}%±{cv_std*100:4.2f}% "
                f"| Val={row['val_accuracy']*100:5.2f}% (fam={fam_acc*100:5.2f}%) "
                f"| MacroF1={va_m['macro_f1']:.4f} | params={gs.best_params_} | time={row['fit_cv_seconds']:.1f}s"
            )

    # Combine with previous sklearn comparison table
    sklearn_csv = METRICS_DIR / "sklearn_model_comparison.csv"
    if sklearn_csv.exists():
        combined_df = pd.concat([pd.read_csv(sklearn_csv), pd.DataFrame(all_semantic_rows)], ignore_index=True)
    else:
        combined_df = pd.DataFrame(all_semantic_rows)

    combined_df.to_csv(MODELS_DIR / "results.csv", index=False, encoding="utf-8")
    combined_df.to_csv(METRICS_DIR / "model_comparison.csv", index=False, encoding="utf-8")

    # Select winner strictly by highest average train-only Group CV across title_only & title_plus_description
    # (tie-break by validation accuracy).
    winner_slug = max(
        fitted_artifacts.keys(),
        key=lambda s: (
            (fitted_artifacts[s]["title_only"]["row"]["cv_mean_accuracy"] +
             fitted_artifacts[s]["title_plus_description"]["row"]["cv_mean_accuracy"]) / 2.0,
            (fitted_artifacts[s]["title_only"]["row"]["val_accuracy"] +
             fitted_artifacts[s]["title_plus_description"]["row"]["val_accuracy"]) / 2.0,
        ),
    )
    w = fitted_artifacts[winner_slug]
    cfg_w = w["cfg"]
    print(f"\n=== SELECTED WINNER (BY TRAIN-ONLY GROUP CV): {cfg_w['display_name']} ===")

    # Build reloadable production wrapper pipelines
    pipe_title = LocalEmbeddingClassifier(
        encoder_rel_path=w["rel_dir"],
        classifier=w["title_only"]["clf"],
        pooling=cfg_w["pooling"],
        max_length=cfg_w["max_length"],
        query_prefix=cfg_w["query_prefix"],
    )
    pipe_both = LocalEmbeddingClassifier(
        encoder_rel_path=w["rel_dir"],
        classifier=w["title_plus_description"]["clf"],
        pooling=cfg_w["pooling"],
        max_length=cfg_w["max_length"],
        query_prefix=cfg_w["query_prefix"],
    )

    # Evaluate on UNTOUCHED held-out test set ONCE
    tok_w = w["title_only"]["tok"]
    mdl_w = w["title_only"]["mdl"]
    te_idx = unique_test.reset_index().set_index("title_norm")["index"]
    te_map = test_df["title_norm"].map(te_idx).to_numpy()

    X_te_title_u = encode_texts(
        build_input_text(unique_test["product_title_clean"], mode="title_only"),
        w["rel_dir"], pooling=cfg_w["pooling"], max_length=cfg_w["max_length"], tokenizer=tok_w, model=mdl_w,
    )
    X_te_both_u = encode_texts(
        build_input_text(unique_test["product_title_clean"], unique_test["description_clean"], mode="title_plus_description"),
        w["rel_dir"], pooling=cfg_w["pooling"], max_length=cfg_w["max_length"], tokenizer=tok_w, model=mdl_w,
    )

    test_pred_title = w["title_only"]["clf"].predict(X_te_title_u[te_map])
    test_pred_both = w["title_plus_description"]["clf"].predict(X_te_both_u[te_map])
    test_m_title = _metrics_dict(test_df["category"], test_pred_title, labels)
    test_m_both = _metrics_dict(test_df["category"], test_pred_both, labels)
    test_fam_title = _family_acc(test_df, test_pred_title)
    test_fam_both = _family_acc(test_df, test_pred_both)

    print(f"Held-out TEST (Title Only)  : Acc={test_m_title['accuracy']*100:.2f}% (fam={test_fam_title*100:.2f}%), MacroF1={test_m_title['macro_f1']:.4f}")
    print(f"Held-out TEST (Title + Desc): Acc={test_m_both['accuracy']*100:.2f}% (fam={test_fam_both*100:.2f}%), MacroF1={test_m_both['macro_f1']:.4f}")

    # Measure CPU single-item latency (after warm-up)
    _ = pipe_title.predict_proba(["Wireless Bluetooth Headphones"])
    _ = pipe_both.predict_proba(["Wireless Bluetooth Headphones. Over-ear audio with ANC."])
    t_lat_samples = []
    b_lat_samples = []
    for _ in range(10):
        s0 = time.perf_counter()
        _ = pipe_title.predict_proba(["Wireless Bluetooth Headphones"])
        t_lat_samples.append((time.perf_counter() - s0) * 1000.0)
        s1 = time.perf_counter()
        _ = pipe_both.predict_proba(["Wireless Bluetooth Headphones. Over-ear audio with ANC."])
        b_lat_samples.append((time.perf_counter() - s1) * 1000.0)

    latency = {
        "single_title_only_ms": round(float(np.median(t_lat_samples)), 2),
        "single_title_plus_desc_ms": round(float(np.median(b_lat_samples)), 2),
    }

    # Error analysis (unique misclassified validation & test product families)
    errors = []
    for split_name, df_s, pred_b, proba_b, pred_t, proba_t in (
        ("val", val_df, w["title_plus_description"]["val_pred"], w["title_plus_description"]["val_proba"],
         w["title_only"]["val_pred"], w["title_only"]["val_proba"]),
        ("test", test_df, test_pred_both, w["title_plus_description"]["clf"].predict_proba(X_te_both_u[te_map]),
         test_pred_title, w["title_only"]["clf"].predict_proba(X_te_title_u[te_map])),
    ):
        for mode_lbl, preds, probas in (("title_plus_description", pred_b, proba_b), ("title_only", pred_t, proba_t)):
            seen_fams = set()
            for idx, r in df_s.iterrows():
                if preds[idx] != r["category"] and r["family_id"] not in seen_fams:
                    seen_fams.add(r["family_id"])
                    errors.append({
                        "split": split_name,
                        "mode": mode_lbl,
                        "product_title": str(r["product_title_clean"]),
                        "true_category": str(r["category"]),
                        "predicted_category": str(preds[idx]),
                        "confidence": round(float(probas[idx].max()), 4),
                    })

    # Compute encoder size on disk
    enc_size_mb = round(
        sum(p.stat().st_size for p in (PROJECT_ROOT / w["rel_dir"]).rglob("*") if p.is_file()) / (1024 * 1024),
        2,
    )

    # Save production pipeline joblib
    model_id = f"shopsmart-{winner_slug}-lr-v1"
    prod_bundle = {
        "model_id": model_id,
        "model_name": cfg_w["display_name"],
        "backend_type": "local_embedding_lr",
        "confidence_type": "uncalibrated_probability_estimate",
        "default_review_threshold": 0.45,
        "classes": labels,
        "random_seed": RANDOM_SEED,
        "title_only_pipeline": pipe_title,
        "title_plus_description_pipeline": pipe_both,
    }
    prod_path = MODELS_DIR / "production_pipeline.joblib"
    joblib.dump(prod_bundle, prod_path)
    prod_size_kb = round(prod_path.stat().st_size / 1024, 1)

    # Generate final figures
    _plot_confusion_matrices(
        val_df["category"],
        w["title_plus_description"]["val_pred"],
        w["title_only"]["val_pred"],
        test_df["category"],
        test_pred_both,
        labels,
        cfg_w["display_name"],
    )
    _plot_model_comparison(combined_df)
    _plot_per_category(
        w["title_plus_description"]["val_metrics"],
        w["title_only"]["val_metrics"],
        labels,
    )

    # Save metadata JSON
    val_both_acc = w["title_plus_description"]["row"]["val_accuracy"]
    val_title_acc = w["title_only"]["row"]["val_accuracy"]
    metadata: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "model_name": cfg_w["display_name"],
        "encoder_hf_id": cfg_w["hf_id"],
        "encoder_local_dir": w["rel_dir"],
        "encoder_size_mb": enc_size_mb,
        "pipeline_joblib_size_kb": prod_size_kb,
        "confidence_type": "uncalibrated_probability_estimate",
        "default_review_threshold": 0.45,
        "classes": labels,
        "random_seed": RANDOM_SEED,
        "selected_params": {
            "title_only": json.loads(w["title_only"]["row"]["best_params"]),
            "title_plus_description": json.loads(w["title_plus_description"]["row"]["best_params"]),
        },
        "selected_metrics": {
            "cv_mean_accuracy_title_only": w["title_only"]["row"]["cv_mean_accuracy"],
            "cv_mean_accuracy_title_plus_desc": w["title_plus_description"]["row"]["cv_mean_accuracy"],
            "val_accuracy_title_only": val_title_acc,
            "val_family_accuracy_title_only": w["title_only"]["row"]["val_family_accuracy"],
            "val_macro_f1_title_only": w["title_only"]["row"]["val_macro_f1"],
            "val_weighted_f1_title_only": w["title_only"]["row"]["val_weighted_f1"],
            "val_accuracy_title_plus_desc": val_both_acc,
            "val_family_accuracy_title_plus_desc": w["title_plus_description"]["row"]["val_family_accuracy"],
            "val_macro_f1_title_plus_desc": w["title_plus_description"]["row"]["val_macro_f1"],
            "val_weighted_f1_title_plus_desc": w["title_plus_description"]["row"]["val_weighted_f1"],
        },
        "final_test_metrics": {
            "test_accuracy_title_only": test_m_title["accuracy"],
            "test_family_accuracy_title_only": test_fam_title,
            "test_macro_f1_title_only": test_m_title["macro_f1"],
            "test_weighted_f1_title_only": test_m_title["weighted_f1"],
            "test_accuracy_title_plus_desc": test_m_both["accuracy"],
            "test_family_accuracy_title_plus_desc": test_fam_both,
            "test_macro_f1_title_plus_desc": test_m_both["macro_f1"],
            "test_weighted_f1_title_plus_desc": test_m_both["weighted_f1"],
        },
        "criterion_82_status": {
            "threshold": 0.82,
            "title_only_val_meets": bool(val_title_acc >= 0.82),
            "title_plus_desc_val_meets": bool(val_both_acc >= 0.82),
            "title_only_test_meets": bool(test_m_title["accuracy"] >= 0.82),
            "title_plus_desc_test_meets": bool(test_m_both["accuracy"] >= 0.82),
        },
        "per_category_metrics": w["title_plus_description"]["val_metrics"]["per_class"],
        "per_category_metrics_title_only": w["title_only"]["val_metrics"]["per_class"],
        "per_category_metrics_test_both": test_m_both["per_class"],
        "confusion_matrix": {
            "labels": labels,
            "title_plus_desc_val": confusion_matrix(val_df["category"], w["title_plus_description"]["val_pred"], labels=labels).tolist(),
            "title_only_val": confusion_matrix(val_df["category"], w["title_only"]["val_pred"], labels=labels).tolist(),
            "title_plus_desc_test": confusion_matrix(test_df["category"], test_pred_both, labels=labels).tolist(),
            "title_only_test": confusion_matrix(test_df["category"], test_pred_title, labels=labels).tolist(),
        },
        "error_analysis": errors,
        "latency_ms": latency,
    }
    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (METRICS_DIR / "model_comparison.json").write_text(
        json.dumps({"results": combined_df.to_dict(orient="records"), "selected_model_id": model_id}, indent=2),
        encoding="utf-8",
    )

    # Concise Model Card
    card_md = f"""# Model Card — {cfg_w['display_name']}

- **Model ID:** `{model_id}`
- **Architecture:** Frozen pretrained semantic encoder (`{cfg_w['hf_id']}`, saved offline at `{w['rel_dir']}`, {enc_size_mb} MB) + L2-regularized `LogisticRegression` ({prod_size_kb} KB joblib wrapper).
- **Task:** 12-class e-commerce product category classification (`title_only` and `title_plus_description` modes).
- **Excluded Features:** `product_id`, `category`, `price_inr`.
- **Evaluation Protocol:** Strict zero-leakage stratified group split across 120 product families (72 train / 24 val / 24 untouched test, seed=42).

## Verified Metrics

| Split & Mode | Row Accuracy | Family Accuracy | Macro F1 | Weighted F1 | ≥82% Target |
|---|---:|---:|---:|---:|:---:|
| Validation — Title + Desc | {val_both_acc*100:.2f}% | {w['title_plus_description']['row']['val_family_accuracy']*100:.2f}% | {w['title_plus_description']['row']['val_macro_f1']:.4f} | {w['title_plus_description']['row']['val_weighted_f1']:.4f} | {'MET' if val_both_acc >= 0.82 else 'NOT MET'} |
| Validation — Title Only | {val_title_acc*100:.2f}% | {w['title_only']['row']['val_family_accuracy']*100:.2f}% | {w['title_only']['row']['val_macro_f1']:.4f} | {w['title_only']['row']['val_weighted_f1']:.4f} | {'MET' if val_title_acc >= 0.82 else 'NOT MET'} |
| Test (Untouched) — Title + Desc | {test_m_both['accuracy']*100:.2f}% | {test_fam_both*100:.2f}% | {test_m_both['macro_f1']:.4f} | {test_m_both['weighted_f1']:.4f} | {'MET' if test_m_both['accuracy'] >= 0.82 else 'NOT MET'} |
| Test (Untouched) — Title Only | {test_m_title['accuracy']*100:.2f}% | {test_fam_title*100:.2f}% | {test_m_title['macro_f1']:.4f} | {test_m_title['weighted_f1']:.4f} | {'MET' if test_m_title['accuracy'] >= 0.82 else 'NOT MET'} |

## Latency & Serving
- Median CPU inference: **{latency['single_title_only_ms']:.2f} ms** (title-only), **{latency['single_title_plus_desc_ms']:.2f} ms** (title+description).
- Confidence scores are **uncalibrated probability estimates** from multinomial Logistic Regression. A configurable manual-review threshold (default **0.45**) flags low-confidence, narrow-margin, or single-word title inputs.

## Limitations & Ethical Considerations
- Trained on a 5,000-row synthetic catalog spanning 120 base product families; real-world SKU catalogs with broader jargon, multilingual titles, or multi-label products should undergo periodic human-reviewed retraining.
- Reviews (`aiml_product_reviews.csv`) and purchase-prediction JSON (`aiml_ecommerce_tests.json`) were excluded from training and evaluation.
"""
    (MODELS_DIR / "model_card.md").write_text(card_md, encoding="utf-8")

    # Verify reload parity immediately
    reloaded = joblib.load(prod_path)
    p1 = pipe_title.predict_proba(["Wireless Bluetooth Headphones"])[0]
    p2 = reloaded["title_only_pipeline"].predict_proba(["Wireless Bluetooth Headphones"])[0]
    assert np.allclose(p1, p2, atol=1e-6), "Reload parity failed!"
    print(f"\n[OK] Saved {prod_path} ({prod_size_kb} KB) + encoder ({enc_size_mb} MB) | Reload parity verified!")


if __name__ == "__main__":
    main()
