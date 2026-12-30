"""Step 1 Audit: verify splits, raw SHA-256, baseline discrepancy (33.70% vs 34.31%), and snapshot Week 1 hashes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
import transformers

from src.config import (
    ECOMMERCE_TESTS_FILE,
    METRICS_DIR,
    MODELS_DIR,
    PRODUCTS_FILE,
    REVIEWS_FILE,
    TEST_SPLIT_FILE,
    TRAIN_SPLIT_FILE,
    VAL_SPLIT_FILE,
    WEEK1_DIR,
)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    print("=== RAW DATA SHA-256 ===")
    raw_hashes = {}
    for p in (PRODUCTS_FILE, REVIEWS_FILE, ECOMMERCE_TESTS_FILE):
        h = sha256(p)
        raw_hashes[p.name] = {"bytes": p.stat().st_size, "sha256": h}
        print(f"  {p.name}: {p.stat().st_size} bytes | {h}")

    print("\n=== SPLIT VERIFICATION (SEED 42) ===")
    tr = pd.read_csv(TRAIN_SPLIT_FILE)
    va = pd.read_csv(VAL_SPLIT_FILE)
    te = pd.read_csv(TEST_SPLIT_FILE)
    for name, df in (("train", tr), ("val", va), ("test", te)):
        print(f"  {name:5s}: rows={len(df)}, families={df['family_id'].nunique()}, categories={df['category'].nunique()}")
    overlaps = {}
    for col in ("family_id", "title_norm", "base_title_norm", "description_norm", "product_id"):
        tv = len(set(tr[col]) & set(va[col]))
        tt = len(set(tr[col]) & set(te[col]))
        vt = len(set(va[col]) & set(te[col]))
        overlaps[col] = {"train_val": tv, "train_test": tt, "val_test": vt}
        print(f"  overlap {col:18s}: train_val={tv}, train_test={tt}, val_test={vt}")

    print("\n=== BASELINE DISCREPANCY INVESTIGATION (33.70% vs 34.31%) ===")
    b = json.loads((METRICS_DIR / "baseline_results.json").read_text(encoding="utf-8"))
    preds = pd.read_csv(METRICS_DIR / "baseline_predictions.csv")
    sk = pd.read_csv(METRICS_DIR / "sklearn_model_comparison.csv")

    recomp_t = float(preds["correct_title_only"].mean())
    recomp_b = float(preds["correct_title_plus_desc"].mean())
    n_t = int(preds["correct_title_only"].sum())
    n_b = int(preds["correct_title_plus_desc"].sum())
    print(f"  Week 1 baseline (C=1.0, fixed):")
    print(f"    title_only : {b['title_only']['val_accuracy']*100:.2f}% | recomputed from CSV: {recomp_t*100:.2f}% ({n_t}/{len(preds)}) | macro_F1={b['title_only']['val_macro_f1']}")
    print(f"    title+desc : {b['title_plus_description']['val_accuracy']*100:.2f}% | recomputed from CSV: {recomp_b*100:.2f}% ({n_b}/{len(preds)}) | macro_F1={b['title_plus_description']['val_macro_f1']}")

    lr_word_t = sk[(sk["mode"] == "title_only") & (sk["model_name"] == "LogisticRegression (Word 1-2)")]
    lr_word_b = sk[(sk["mode"] == "title_plus_description") & (sk["model_name"] == "LogisticRegression (Word 1-2)")]
    print("  Phase 5 GridSearchCV comparison (C tuned on 6-fold StratifiedGroupKFold):")
    for lbl, sub in (("title_only", lr_word_t), ("title+desc", lr_word_b)):
        r = sub.iloc[0]
        print(f"    {lbl:10s} : {r['val_accuracy']*100:.2f}% ({int(round(r['val_accuracy']*len(preds)))}/{len(preds)}) | params={r['best_params']} | cv={r['cv_mean_accuracy']*100:.2f}% | macro_F1={r['val_macro_f1']}")

    print(f"  Root cause: Week 1 baseline fixed C=1.0 (335/994 = 33.70%), whereas Phase 5 tuned C=10.0 via 6-fold StratifiedGroupKFold (341/994 = 34.31%, +6 rows = 1 variant).")

    print("\n=== STORED PRODUCTION MODEL METADATA ===")
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    print(f"  model_id: {meta['model_id']}")
    print(f"  val  title_only={meta['selected_metrics']['val_accuracy_title_only']*100:.2f}% | val  title+desc={meta['selected_metrics']['val_accuracy_title_plus_desc']*100:.2f}%")
    print(f"  test title_only={meta['final_test_metrics']['test_accuracy_title_only']*100:.2f}% | test title+desc={meta['final_test_metrics']['test_accuracy_title_plus_desc']*100:.2f}%")

    print("\n=== PYTORCH / TRANSFORMERS ===")
    print(f"  torch={torch.__version__}, cuda_available={torch.cuda.is_available()}, transformers={transformers.__version__}")

    print("\n=== APPROVED WEEK 1 SUBMISSION SNAPSHOT (DO NOT MODIFY) ===")
    w1_hashes = {}
    for p in sorted(WEEK1_DIR.iterdir()):
        h = sha256(p)
        w1_hashes[p.name] = h
        print(f"  {p.name}: {p.stat().st_size:,} bytes | {h[:16]}")

    audit_out = {
        "raw_hashes": raw_hashes,
        "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
        "split_families": {"train": int(tr["family_id"].nunique()), "val": int(va["family_id"].nunique()), "test": int(te["family_id"].nunique())},
        "overlaps": overlaps,
        "baseline_discrepancy": {
            "week1_fixed_c1_title_only": {"val_accuracy": round(recomp_t, 4), "correct_rows": n_t, "total_rows": len(preds), "C": 1.0, "macro_f1": b["title_only"]["val_macro_f1"]},
            "phase5_tuned_c10_title_only": {
                "val_accuracy": float(lr_word_t.iloc[0]["val_accuracy"]),
                "correct_rows": int(round(float(lr_word_t.iloc[0]["val_accuracy"]) * len(preds))),
                "total_rows": len(preds),
                "best_params": lr_word_t.iloc[0]["best_params"],
                "cv_mean_accuracy": float(lr_word_t.iloc[0]["cv_mean_accuracy"]),
                "macro_f1": float(lr_word_t.iloc[0]["val_macro_f1"]),
            },
            "difference_rows": int(round(float(lr_word_t.iloc[0]["val_accuracy"]) * len(preds))) - n_t,
            "explanation": (
                "33.70% (335/994) is the exact Week 1 baseline with fixed regularization C=1.0 "
                "(reconfirmed directly from outputs/metrics/baseline_predictions.csv). "
                "34.31% (341/994) is from the Phase 5 GridSearchCV run where C was tuned to C=10.0 "
                "on 6-fold StratifiedGroupKFold (a difference of 6 validation rows, i.e., one variant title). "
                "Both results are correct for their respective regularization settings."
            ),
        },
        "week1_approved_hashes": w1_hashes,
    }
    (METRICS_DIR / "project_audit_step1.json").write_text(json.dumps(audit_out, indent=2), encoding="utf-8")
    print("\nSaved outputs/metrics/project_audit_step1.json")


if __name__ == "__main__":
    main()
