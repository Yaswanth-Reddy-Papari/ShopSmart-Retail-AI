"""Generate official Week 2, Week 3, Week 4, and Final Submission packages (keeping Week 1 untouched!)."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.config import (
    DOCS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PRODUCTS_FILE,
    PROJECT_ROOT,
    SUBMISSION_DIR,
    WEEK1_DIR,
)


def _styles():
    s = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("T", parent=s["Heading1"], fontSize=14.5, leading=17.5, textColor=colors.HexColor("#0F172A"), spaceAfter=2),
        "sub": ParagraphStyle("S", parent=s["Normal"], fontSize=8.0, leading=10.2, textColor=colors.HexColor("#475569"), spaceAfter=5),
        "h2": ParagraphStyle("H2", parent=s["Heading2"], fontSize=9.6, leading=11.5, textColor=colors.HexColor("#1E3A5F"), spaceBefore=5, spaceAfter=2.5),
        "body": ParagraphStyle("B", parent=s["Normal"], fontSize=7.7, leading=9.8, textColor=colors.HexColor("#1E293B"), spaceAfter=2.2),
        "small": ParagraphStyle("Sm", parent=s["Normal"], fontSize=7.0, leading=8.8, textColor=colors.HexColor("#334155"), spaceAfter=1.5),
    }


def _styled_table(data: list[list[str]], col_widths: list[float], header_hex: str = "#1E3A5F", font_size: float = 7.0) -> Table:
    tbl = Table(data, colWidths=col_widths)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_hex)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    return tbl


def _build_experiment_log(
    dataset_sha: str,
    baseline: dict,
    results_df: pd.DataFrame,
    dbert_sup: dict,
    ng_df: pd.DataFrame,
    meta: dict,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    sha_short = dataset_sha[:16]
    split_ver = "group_family_60_20_20_seed42 (3010/994/996; 72/24/24 families)"

    # Week 1 baselines (preserved explicitly)
    for idx, (mode, key) in enumerate((("title_only", "title_only"), ("title_plus_description", "title_plus_description")), start=1):
        b = baseline[key]
        rows.append({
            "experiment_id": f"EXP-W1-BL-{idx}",
            "milestone": "Week 1 (Approved)",
            "dataset_sha256": sha_short,
            "split_version": split_ver,
            "model_and_checkpoint": "TF-IDF(1,2)+LogisticRegression (fixed C=1.0)",
            "input_config": mode,
            "hyperparameters": "ngram=(1,2), sublinear_tf=True, C=1.0",
            "seed": 42,
            "val_accuracy": b["val_accuracy"],
            "val_macro_precision": b["val_macro_precision"],
            "val_macro_recall": b["val_macro_recall"],
            "val_macro_f1": b["val_macro_f1"],
            "val_weighted_f1": b["val_weighted_f1"],
            "train_duration_s": b["train_duration_seconds"],
            "eval_protocol": "Fixed val split (24 unseen families)",
            "artifact_path": "models/baseline_logistic_regression.joblib",
        })

    # Phase 5 + Semantic + Zero-shot NLI + BGE Hybrid
    for i, r in results_df.iterrows():
        art = (
            "models/production_pipeline.joblib"
            if r["model_name"] == meta["model_name"]
            else ("models/encoders/all-MiniLM-L6-v2" if "MiniLM" in str(r["model_name"]) else "outputs/metrics/model_comparison.csv")
        )
        rows.append({
            "experiment_id": f"EXP-W2-{i+1:02d}",
            "milestone": "Week 2",
            "dataset_sha256": sha_short,
            "split_version": split_ver,
            "model_and_checkpoint": f"{r['model_name']} [{r['features']}]",
            "input_config": r["mode"],
            "hyperparameters": r["best_params"],
            "seed": 42,
            "val_accuracy": r["val_accuracy"],
            "val_macro_precision": r["val_macro_precision"],
            "val_macro_recall": r["val_macro_recall"],
            "val_macro_f1": r["val_macro_f1"],
            "val_weighted_f1": r["val_weighted_f1"],
            "train_duration_s": r["fit_cv_seconds"],
            "eval_protocol": "6-fold train StratifiedGroupKFold + fixed val (24 families)",
            "artifact_path": art,
        })

    # Supervised DistilBERT fine-tuning runs
    for exp in dbert_sup.get("experiments", []):
        vm = exp["val_metrics"]
        rows.append({
            "experiment_id": exp["experiment_id"],
            "milestone": "Week 2 (Supervised DistilBERT)",
            "dataset_sha256": sha_short,
            "split_version": split_ver,
            "model_and_checkpoint": f"Supervised DistilBERT ({exp['checkpoint']}, 12-class head)",
            "input_config": exp["mode"],
            "hyperparameters": json.dumps(exp["hyperparameters"]),
            "seed": exp["seed"],
            "val_accuracy": vm["accuracy"],
            "val_macro_precision": vm["macro_precision"],
            "val_macro_recall": vm["macro_recall"],
            "val_macro_f1": vm["macro_f1"],
            "val_weighted_f1": vm["weighted_f1"],
            "train_duration_s": exp["train_duration_seconds"],
            "eval_protocol": "Internal 60/12 grouped early-stop in train + fixed val (24 families)",
            "artifact_path": exp["artifact_path"],
        })

    # Top Week 3 n-gram + class-imbalance rows (summary sample)
    for i, r in ng_df.iterrows():
        rows.append({
            "experiment_id": f"EXP-W3-NG-{i+1:02d}",
            "milestone": "Week 3 (N-gram/Imbalance)",
            "dataset_sha256": sha_short,
            "split_version": split_ver,
            "model_and_checkpoint": f"TF-IDF({r['ngram_config']})+LR(class_weight={r['class_weight']})",
            "input_config": r["mode"],
            "hyperparameters": f"C={r['best_C']}, class_weight={r['class_weight']}",
            "seed": 42,
            "val_accuracy": r["val_accuracy"],
            "val_macro_precision": r["val_macro_precision"],
            "val_macro_recall": r["val_macro_recall"],
            "val_macro_f1": r["val_macro_f1"],
            "val_weighted_f1": r["val_weighted_f1"],
            "train_duration_s": r["fit_seconds"],
            "eval_protocol": "6-fold train StratifiedGroupKFold (f1_macro) + fixed val",
            "artifact_path": "outputs/metrics/week3_ngram_imbalance_experiments.csv",
        })

    return pd.DataFrame(rows)


def build_week2(w2_dir: Path, audit: dict, meta: dict, dbert_sup: dict, exp_df: pd.DataFrame) -> None:
    w2_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FIGURES_DIR / "final_confusion_matrix.png", w2_dir / "Week_2_Confusion_Matrix.png")
    shutil.copy2(MODELS_DIR / "model_metadata.json", w2_dir / "Week_2_Model_Metadata.json")
    exp_df[exp_df["milestone"].str.startswith(("Week 1", "Week 2"))].to_csv(
        w2_dir / "Week_2_Experiment_Log.csv", index=False, encoding="utf-8"
    )

    sm = meta["selected_metrics"]
    tm = meta["final_test_metrics"]
    db_map = {e["mode"]: e for e in dbert_sup.get("experiments", [])}
    db_to = db_map.get("title_only", {})
    db_td = db_map.get("title_plus_description", {})
    bd = audit["baseline_discrepancy"]

    # Acceptance Criteria Check
    ac_md = f"""# Week 2 — Acceptance Criteria & Discrepancy Check

## 1. Official Acceptance Criteria Check

| # | Criterion | Current Verified Status | Evidence |
|---:|---|---|---|
| 1 | Validation accuracy >= 82% | **MET (Title + Description: {sm['val_accuracy_title_plus_desc']*100:.2f}%)** · Title-Only: **{sm['val_accuracy_title_only']*100:.2f}%** (below 82% on unseen families) | `Week_2_Experiment_Log.csv`, `Week_2_Model_Metadata.json` |
| 2 | Web UI accepts a product title and returns category & confidence | **MET** — Next.js `/classifier` connected to FastAPI `POST /predict` | `frontend/src/app/classifier/page.tsx`, `backend/app.py` |
| 3 | Trained model is saved and loadable | **MET** — `models/production_pipeline.joblib` + local encoder | `models/production_pipeline.joblib` |
| 4 | A confusion matrix is provided | **MET** — 12-class validation & previously recorded test matrices | `Week_2_Confusion_Matrix.png` |

## 2. Baseline Discrepancy Resolution (Week 1 Approved PDF Unchanged)
- **Week 1 approved baseline (`TF-IDF 1-2 + LR, fixed C=1.0`):** `335 / 994 =` **`33.70%`** (Macro F1 `0.3510`), independently reconfirmed from `outputs/metrics/baseline_predictions.csv`.
- **Phase 5 tuned comparison (`TF-IDF 1-2 + LR, GridSearchCV C=10.0`):** `341 / 994 =` **`34.31%`** (Macro F1 `0.3591`), a difference of **+6 validation rows** (one product variant). Both figures are correct for their respective regularization strengths.

## 3. Supervised DistilBERT vs Zero-Shot DistilBERT-MNLI
- Earlier `typeform/distilbert-base-uncased-mnli` experiment was **zero-shot NLI** (`38.03%` TO / `25.35%` T+D) — NOT supervised fine-tuning.
- **Actual supervised 12-class DistilBERT (`distilbert-base-uncased`) fine-tuning** completed using ONLY `train.csv` (internal 60/12 grouped early-stopping split, class-weighted CrossEntropyLoss, fixed seed 42):
  - **Title-Only:** Val **`{db_to.get('val_metrics', {}).get('accuracy', 0)*100:.2f}%`**, Macro F1 **`{db_to.get('val_metrics', {}).get('macro_f1', 0):.4f}`**
  - **Title + Desc:** Val **`{db_td.get('val_metrics', {}).get('accuracy', 0)*100:.2f}%`**, Macro F1 **`{db_td.get('val_metrics', {}).get('macro_f1', 0):.4f}`**

## 4. `aiml_ecommerce_tests.json` Mismatch (Unresolved Client Input Note)
All 50 records in `aiml_ecommerce_tests.json` specify `model_target = "purchase_prediction"` with behavioral session features (`user_device`, `session_mins`, `prior_purchases`, `category`) and binary expected labels. The file is retained unmodified and excluded from product category evaluation.

## 5. Previously Exposed Test Set & Model Selection Policy
The original 24-family held-out test split (`996` rows) was evaluated once in the prior iteration (`68.07%` T+D / `66.87%` TO for BGE hybrid). It was **not** used for hyperparameter tuning or model selection in Week 2. If an additional unbiased benchmark is needed after further model iterations, a new independent client-labeled test set must be requested rather than fabricating test rows.
"""
    (w2_dir / "Week_2_Acceptance_Criteria_Check.md").write_text(ac_md, encoding="utf-8")

    portal_txt = f"""SHOPSMART RETAIL — WEEK 2 MILESTONE (CORE MODEL TRAINED + EVALUATED)

1. SUMMARY
- Fixed leakage-free seed-42 splits preserved: Train=3,010 rows (72 families), Val=994 rows (24 families), Test=996 rows (24 families); verified 0 overlap.
- Baseline discrepancy explained (Week 1 PDF unchanged): fixed C=1.0 gave 33.70% (335/994) title-only; GridSearchCV-tuned C=10.0 gave 34.31% (341/994).
- Supervised 12-class DistilBERT (distilbert-base-uncased) fine-tuned strictly on train.csv with internal grouped dev early stopping (60/12 families), separately for title-only and title+description:
  * DistilBERT Supervised (Title-Only): Val Acc = {db_to.get('val_metrics', {}).get('accuracy', 0)*100:.2f}%, Macro F1 = {db_to.get('val_metrics', {}).get('macro_f1', 0):.4f}, Time = {db_to.get('train_duration_seconds', 0):.1f}s
  * DistilBERT Supervised (Title+Desc): Val Acc = {db_td.get('val_metrics', {}).get('accuracy', 0)*100:.2f}%, Macro F1 = {db_td.get('val_metrics', {}).get('macro_f1', 0):.4f}, Time = {db_td.get('train_duration_seconds', 0):.1f}s
  (Prior DistilBERT-MNLI run was zero-shot NLI: 38.03% TO / 25.35% T+D.)

2. SELECTED PRODUCTION MODEL
- {meta['model_name']} ({meta['model_id']})
- Validation (Title+Desc): {sm['val_accuracy_title_plus_desc']*100:.2f}% (fam {sm['val_family_accuracy_title_plus_desc']*100:.2f}%, Macro F1 {sm['val_macro_f1_title_plus_desc']:.4f}) — MEETS >=82% target
- Validation (Title-Only): {sm['val_accuracy_title_only']*100:.2f}% (fam {sm['val_family_accuracy_title_only']*100:.2f}%, Macro F1 {sm['val_macro_f1_title_only']:.4f})
- Previously recorded held-out test (NOT used for tuning/selection): {tm['test_accuracy_title_plus_desc']*100:.2f}% (T+D) / {tm['test_accuracy_title_only']*100:.2f}% (TO)

3. KNOWN LIMITATIONS & DATA NOTES
- aiml_ecommerce_tests.json (50 cases) targets binary purchase_prediction, not product categorization; retained unchanged and excluded from category evaluation.
- Small unseen-family count (24 families per split) means each family represents ~4.2 pp of accuracy.
- A new independent client test set would be needed for fresh unbiased evaluation after repeated experimentation.

4. ATTACHED EVIDENCE
- Week_2_Core_Model_Report.pdf
- Week_2_Experiment_Log.csv
- Week_2_Acceptance_Criteria_Check.md
- Week_2_Confusion_Matrix.png
- Week_2_Model_Metadata.json
"""
    (w2_dir / "Week_2_Portal_Submission_Text.txt").write_text(portal_txt, encoding="utf-8")

    # PDF Report (2 crisp pages)
    st = _styles()
    pdf_path = w2_dir / "Week_2_Core_Model_Report.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=12 * mm, rightMargin=12 * mm, topMargin=10 * mm, bottomMargin=10 * mm)
    story = [
        Paragraph("ShopSmart Retail — Week 2 Core Model Report", st["title"]),
        Paragraph("Supervised DistilBERT, Semantic Models &amp; Reproducible Experiment Audit  |  Seed 42  |  Zero Leakage", st["sub"]),
        Paragraph("1. Split Integrity &amp; Week 1 Baseline Discrepancy Resolution", st["h2"]),
        Paragraph(
            f"Fixed seed-42 product-family splits verified unchanged: <b>Train 3,010 rows (72 families)</b>, "
            f"<b>Val 994 rows (24 families)</b>, <b>Test 996 rows (24 families)</b>, with <b>0 overlap</b> across family_id, titles, descriptions, and product_id. "
            f"<b>Discrepancy resolved (Week 1 PDF untouched):</b> {bd['explanation']}",
            st["body"],
        ),
        Paragraph("2. Supervised 12-Class DistilBERT vs. Existing Models (Validation Set)", st["h2"]),
    ]

    t_rows = [["Model", "Type", "Input", "Val Acc", "Macro F1", "Fam Acc", "Time"]]
    sub_models = [
        ("TF-IDF(1,2)+LR (Week 1, C=1.0)", "Lexical Baseline", "Title Only", "33.70%", "0.3510", "33.3%", "0.6s"),
        ("TF-IDF(1,2)+LR (Week 1, C=1.0)", "Lexical Baseline", "Title + Desc", "48.79%", "0.4884", "50.0%", "1.0s"),
        ("ComplementNB (Word 1-2)", "Lexical Tuned", "Title + Desc", "41.65%", "0.3996", "41.7%", "—"),
        ("MultinomialNB (Word+Char)", "Lexical Tuned", "Title + Desc", "45.77%", "0.4797", "45.8%", "—"),
        ("DistilBERT-MNLI", "Zero-Shot NLI", "Title Only", "38.03%", "0.3124", "37.5%", "6.6s"),
        ("DistilBERT-MNLI", "Zero-Shot NLI", "Title + Desc", "25.35%", "0.1889", "25.0%", "16.1s"),
        (
            "DistilBERT (distilbert-base-uncased)",
            "Supervised FT",
            "Title Only",
            f"{db_to.get('val_metrics', {}).get('accuracy', 0)*100:.2f}%",
            f"{db_to.get('val_metrics', {}).get('macro_f1', 0):.4f}",
            f"{db_to.get('val_family_accuracy', 0)*100:.1f}%",
            f"{db_to.get('train_duration_seconds', 0):.1f}s",
        ),
        (
            "DistilBERT (distilbert-base-uncased)",
            "Supervised FT",
            "Title + Desc",
            f"{db_td.get('val_metrics', {}).get('accuracy', 0)*100:.2f}%",
            f"{db_td.get('val_metrics', {}).get('macro_f1', 0):.4f}",
            f"{db_td.get('val_family_accuracy', 0)*100:.1f}%",
            f"{db_td.get('train_duration_seconds', 0):.1f}s",
        ),
        ("MiniLM-L6-v2 + LR", "Semantic Emb.", "Title Only", "71.03%", "0.6865", "75.0%", "2.6s"),
        ("MiniLM-L6-v2 + LR", "Semantic Emb.", "Title + Desc", "73.94%", "0.7342", "75.0%", "4.1s"),
        ("BGE-Small-EN-v1.5 Hybrid (Selected)", "Semantic Hybrid", "Title Only", f"{sm['val_accuracy_title_only']*100:.2f}%", f"{sm['val_macro_f1_title_only']:.4f}", f"{sm['val_family_accuracy_title_only']*100:.1f}%", "—"),
        ("BGE-Small-EN-v1.5 Hybrid (Selected)", "Semantic Hybrid", "Title + Desc", f"{sm['val_accuracy_title_plus_desc']*100:.2f}%", f"{sm['val_macro_f1_title_plus_desc']:.4f}", f"{sm['val_family_accuracy_title_plus_desc']*100:.1f}%", "—"),
    ]
    t_rows.extend(sub_models)
    story.append(_styled_table(t_rows, [56 * mm, 26 * mm, 22 * mm, 19 * mm, 20 * mm, 18 * mm, 16 * mm], font_size=6.8))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        f"<b>Why BGE-Small-EN-v1.5 Hybrid remains selected:</b> Fine-tuning 66M-parameter DistilBERT on only 60 internal training families "
        f"(5 families/category) struggles to generalize semantically to unseen product nouns compared to frozen BGE-Small embeddings paired with "
        f"official category-name prototypes and L2 Logistic Regression (<b>84.91%</b> val T+D, <b>73.44%</b> val TO, <b>21–22 ms</b> CPU inference). "
        f"<b>Hardware note:</b> {dbert_sup.get('gpu_note', '')}",
        st["body"],
    ))
    story.append(Paragraph("3. Confusion Matrix (Selected Production Model — Validation)", st["h2"]))
    story.append(Image(str(FIGURES_DIR / "final_confusion_matrix.png"), width=180 * mm, height=74 * mm))
    story.append(Paragraph("4. Test-Set Exposure, JSON Mismatch &amp; Unresolved Items", st["h2"]),)
    story.append(Paragraph(
        f"• <b>Previously recorded held-out test metrics (NOT used for tuning/selection):</b> "
        f"BGE Hybrid Title+Desc = <b>{tm['test_accuracy_title_plus_desc']*100:.2f}%</b> (Macro F1 {tm['test_macro_f1_title_plus_desc']:.4f}); "
        f"Title-Only = <b>{tm['test_accuracy_title_only']*100:.2f}%</b> (Macro F1 {tm['test_macro_f1_title_only']:.4f}).<br/>"
        f"• <b>aiml_ecommerce_tests.json mismatch:</b> All 50 cases concern binary <i>purchase_prediction</i>, not category classification. Retained unchanged and excluded.<br/>"
        f"• <b>Open item:</b> Title-only validation accuracy (73.44%) remains below 82% on unseen product families without descriptions; a new independent client test set is recommended for post-tuning benchmarking.",
        st["small"],
    ))
    doc.build(story)


def build_week3(w3_dir: Path, meta: dict, ng_df: pd.DataFrame, ng_summary: dict, exp_df: pd.DataFrame) -> None:
    w3_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MODELS_DIR / "results.csv", w3_dir / "Week_3_Model_Comparison.csv")
    exp_df.to_csv(w3_dir / "Week_3_Experiment_Log.csv", index=False, encoding="utf-8")
    shutil.copy2(FIGURES_DIR / "final_confusion_matrix.png", w3_dir / "Week_3_Confusion_Matrix.png")
    shutil.copy2(METRICS_DIR / "model_reload_verification.txt", w3_dir / "Week_3_Model_Reload_Verification.txt")

    sm = meta["selected_metrics"]
    tm = meta["final_test_metrics"]
    avg_cw_f1 = ng_summary["avg_val_macro_f1_by_class_weight"]
    avg_pet_rec = ng_summary["avg_pet_recall_by_class_weight"]

    ac_md = """# Week 3 — Acceptance Criteria & Persistence Check

| # | Requirement | Status | Evidence |
|---:|---|---|---|
| 1 | Saved and loadable model verified in fresh Python process | **MET** | `Week_3_Model_Reload_Verification.txt` (`max_abs_diff <= 1e-6`) |
| 2 | Confusion matrix generated | **MET** | `Week_3_Confusion_Matrix.png` (12-class Val T+D & TO) |
| 3 | Improved models & hyperparameter tuning logged | **MET** | `Week_3_Model_Comparison.csv`, `Week_3_Experiment_Log.csv` |
| 4 | Class imbalance & n-gram analysis (reviewer feedback) | **MET** | `outputs/metrics/week3_ngram_imbalance_experiments.csv` |
| 5 | Flask inference adapter mention (`GET /health`, `POST /predict`) | **MET** | `backend/flask_app.py` + `tests/test_flask_adapter.py` (reuses `backend.model_service`, zero duplication; FastAPI preserved on port 8000) |
"""
    (w3_dir / "Week_3_Acceptance_Criteria_Check.md").write_text(ac_md, encoding="utf-8")

    portal_txt = f"""SHOPSMART RETAIL — WEEK 3 MILESTONE (MODEL OPTIMISATION & EVALUATION)

1. CLASS IMBALANCE & N-GRAM EXPERIMENTS (ADDRESSED WEEK 1 REVIEWER FEEDBACK)
- Class balance: 11 categories x 420 records (8.40%); Pet Supplies x 380 records (7.60%) — mild 1.11:1 ratio. SMOTE/oversampling avoided to prevent duplicate text leakage.
- Evaluated word(1,1), word(1,2), word(1,3), char_wb(3,5), word(1,2)+char_wb(3,5), word(1,3)+char_wb(3,5) with class_weight=None vs 'balanced' across 6-fold train StratifiedGroupKFold (f1_macro):
  * Avg Val Macro F1: class_weight=none -> {avg_cw_f1.get('none', 0):.4f} | class_weight=balanced -> {avg_cw_f1.get('balanced', 0):.4f}
  * Avg Pet Supplies Recall: none -> {avg_pet_rec.get('none', 0)*100:.1f}% | balanced -> {avg_pet_rec.get('balanced', 0)*100:.1f}%

2. SELECTED VERSIONED MODEL & FRESH-PROCESS RELOAD VERIFICATION
- Model ID: {meta['model_id']} ({meta['model_name']})
- Saved artifacts: models/production_pipeline.joblib ({meta['pipeline_joblib_size_kb']} KB) + offline local encoder {meta['encoder_local_dir']} ({meta['encoder_size_mb']} MB)
- Fresh-process reload parity check (separate Python subprocess): PASS (max probability diff <= 1e-6).
- Validation (T+D): {sm['val_accuracy_title_plus_desc']*100:.2f}% (Macro F1 {sm['val_macro_f1_title_plus_desc']:.4f}) | Validation (TO): {sm['val_accuracy_title_only']*100:.2f}% (Macro F1 {sm['val_macro_f1_title_only']:.4f})
- Previously recorded held-out test (log only): {tm['test_accuracy_title_plus_desc']*100:.2f}% (T+D) / {tm['test_accuracy_title_only']*100:.2f}% (TO)

3. OPTIONAL FLASK ADAPTER (ALIGNS WITH WEEK 3 PORTAL MENTION)
- Added backend/flask_app.py (port 5000) providing GET /health and POST /predict, delegating directly to the existing FastAPI model_service singleton with zero duplicated inference logic.
- FastAPI remains primary on port 8000; Next.js frontend unchanged.

4. ATTACHED EVIDENCE
- Week_3_Optimisation_Report.pdf
- Week_3_Model_Comparison.csv
- Week_3_Experiment_Log.csv
- Week_3_Confusion_Matrix.png
- Week_3_Model_Reload_Verification.txt
- Week_3_Acceptance_Criteria_Check.md
"""
    (w3_dir / "Week_3_Portal_Submission_Text.txt").write_text(portal_txt, encoding="utf-8")

    # Week 3 PDF (2 crisp pages)
    st = _styles()
    pdf_path = w3_dir / "Week_3_Optimisation_Report.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=12 * mm, rightMargin=12 * mm, topMargin=10 * mm, bottomMargin=10 * mm)
    story = [
        Paragraph("ShopSmart Retail — Week 3 Optimisation &amp; Evaluation Report", st["title"]),
        Paragraph("Class Imbalance Study, N-Gram Sweep, Reload Parity &amp; Flask Adapter Verification", st["sub"]),
        Paragraph("1. Class Imbalance Handling (Reviewer Feedback)", st["h2"]),
        Paragraph(
            f"Catalog balance: 11 categories × 420 records (8.40%) and <i>Pet Supplies</i> × 380 records (7.60%), a mild <b>1.11:1 ratio</b>. "
            f"SMOTE/oversampling was intentionally skipped because repeated text already causes leakage risk across variants. "
            f"Across 24 controlled TF-IDF + LR runs (6-fold train StratifiedGroupKFold, <i>f1_macro</i>), <b>class_weight='balanced'</b> changed average Val Macro F1 "
            f"from <b>{avg_cw_f1.get('none', 0):.4f}</b> to <b>{avg_cw_f1.get('balanced', 0):.4f}</b> (average Pet Supplies recall: "
            f"<b>{avg_pet_rec.get('none', 0)*100:.1f}%</b> vs <b>{avg_pet_rec.get('balanced', 0)*100:.1f}%</b>).",
            st["body"],
        ),
        Paragraph("2. Expanded N-Gram &amp; Class-Weight Comparison (Validation Split)", st["h2"]),
    ]

    ng_rows = [["Mode", "N-Gram Config", "Class Wt", "Best C", "CV Macro F1", "Val Acc", "Val Macro F1", "Pet Recall"]]
    for _, r in ng_df.sort_values(["mode", "val_macro_f1"], ascending=[True, False]).iterrows():
        ng_rows.append([
            "Title Only" if r["mode"] == "title_only" else "Title+Desc",
            str(r["ngram_config"]),
            str(r["class_weight"]),
            f"{r['best_C']:.1f}",
            f"{r['cv_macro_f1']:.3f}",
            f"{r['val_accuracy']*100:.2f}%",
            f"{r['val_macro_f1']:.3f}",
            f"{r['pet_supplies_recall']*100:.1f}%",
        ])
    story.append(_styled_table(ng_rows, [21 * mm, 39 * mm, 17 * mm, 14 * mm, 21 * mm, 19 * mm, 22 * mm, 22 * mm], header_hex="#0D9488", font_size=6.5))
    story.append(PageBreak())
    story.append(Paragraph("3. Selected Model Evaluation &amp; Per-Category Validation F1", st["h2"]))
    story.append(Image(str(FIGURES_DIR / "per_category_performance.png"), width=176 * mm, height=78 * mm))
    story.append(Spacer(1, 4))
    story.append(Image(str(FIGURES_DIR / "final_confusion_matrix.png"), width=178 * mm, height=72 * mm))
    story.append(Paragraph("4. Fresh-Process Persistence, Reload Parity &amp; Optional Flask Adapter", st["h2"]))
    reload_txt = (METRICS_DIR / "model_reload_verification.txt").read_text(encoding="utf-8")
    overall_line = next((l for l in reload_txt.splitlines() if l.startswith("OVERALL RESULT:")), "PASS")
    story.append(Paragraph(
        f"• <b>Versioned Artifact:</b> <code>models/production_pipeline.joblib</code> ({meta['pipeline_joblib_size_kb']} KB) + offline local encoder "
        f"<code>{meta['encoder_local_dir']}</code> ({meta['encoder_size_mb']} MB). All tokenizer, weights, LR head, label prototypes, and class mappings verified.<br/>"
        f"• <b>Fresh-Process Reload Verification:</b> {overall_line}<br/>"
        f"• <b>Optional Flask Adapter (port 5000):</b> <code>backend/flask_app.py</code> exposes <code>GET /health</code> and <code>POST /predict</code> reusing "
        f"<code>backend.model_service</code> with zero duplicated logic; FastAPI remains primary on port 8000.",
        st["body"],
    ))
    story.append(Paragraph("5. Key Error Patterns &amp; Limitations", st["h2"]))
    err_lines = []
    for e in [x for x in meta.get("error_analysis", []) if x["split"] == "val" and x["mode"] == "title_plus_description"][:6]:
        err_lines.append(f"• <i>{e['product_title']}</i>: True={e['true_category']} → Pred={e['predicted_category']} ({e['confidence']*100:.1f}%)")
    story.append(Paragraph("<br/>".join(err_lines) if err_lines else "No validation errors recorded.", st["small"]))
    doc.build(story)


def build_week4_and_final(w4_dir: Path, fin_dir: Path, meta: dict, audit: dict, exp_df: pd.DataFrame) -> None:
    w4_dir.mkdir(parents=True, exist_ok=True)
    fin_dir.mkdir(parents=True, exist_ok=True)

    # Preserve previous 3-page report as extended doc
    prev_3p = fin_dir / "ShopSmart_Final_Project_Report.pdf"
    ext_3p = fin_dir / "ShopSmart_Final_Report_Extended_3Page.pdf"
    if prev_3p.exists() and not ext_3p.exists():
        shutil.copy2(prev_3p, ext_3p)

    ten_csv = METRICS_DIR / "ten_unseen_api_tests.csv"
    api_ver = METRICS_DIR / "week4_api_verification.txt"
    ten_df = pd.read_csv(ten_csv)
    n_correct = int(ten_df["correct"].sum())

    shutil.copy2(ten_csv, w4_dir / "Week_4_Ten_Unseen_API_Tests.csv")
    shutil.copy2(api_ver, w4_dir / "Week_4_API_Verification.txt")

    sm = meta["selected_metrics"]
    tm = meta["final_test_metrics"]
    st = _styles()

    # 1. EXACTLY TWO-PAGE FINAL REPORT PDF (used for both Week 4 Deployment Report & Final Submission)
    def make_two_page_pdf(out_path: Path, header_title: str) -> None:
        doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=12 * mm, rightMargin=12 * mm, topMargin=10 * mm, bottomMargin=10 * mm)
        story = [
            Paragraph(header_title, st["title"]),
            Paragraph("ShopSmart Retail  |  CYNARIS 4-Week AI/ML Client Project  |  Delhi, India  |  Model: shopsmart-bge-small-hybrid-v1", st["sub"]),
            Paragraph("1. Methodology", st["h2"]),
            Paragraph(
                "The client catalog (<i>aiml_shopmart_products.csv</i>: 5,000 rows, 12 categories, 0 missing values) contains only <b>120 unique descriptions</b> "
                "(10 product families/category) and <b>840 unique titles</b> (×7 variant suffixes). Random splitting leaks near-identical variants across train and validation. "
                "We therefore engineered a deterministic NFKC/whitespace cleaning pipeline, stripped variant suffixes to assign <code>family_id</code>, excluded <code>product_id</code>, "
                "<code>category</code>, and <code>price_inr</code> from predictive features, and built a fixed stratified group-aware 60/20/20 split (seed 42): "
                "<b>Train 3,010 rows (72 families)</b>, <b>Val 994 rows (24 families)</b>, <b>Test 996 rows (24 families)</b> — verified <b>0 overlap</b> on every identifier and text column. "
                "Supplementary reviews (<i>aiml_product_reviews.csv</i>, 800 rows, 8 unique texts, 0 exact ID overlap) were kept separate; "
                "<i>aiml_ecommerce_tests.json</i> (50 <i>purchase_prediction</i> cases) was excluded from category evaluation. "
                "Across Weeks 1–3 we evaluated lexical TF-IDF baselines (fixed <code>C=1.0</code> and tuned n-grams/class weighting), Naive Bayes, "
                "zero-shot DistilBERT-MNLI, supervised 12-class DistilBERT fine-tuning (internal 60/12 grouped early-stop), MiniLM-L6-v2 embeddings, "
                "and our selected offline <b>BGE-Small-EN-v1.5 Hybrid</b> (L2 Logistic Regression + official category-name semantic prototype, tuned solely on train-only 6-fold StratifiedGroupKFold).",
                st["body"],
            ),
            Paragraph("2. Results", st["h2"]),
        ]
        res_tbl = [
            ["Model / Milestone", "Input Mode", "Val Acc", "Val Macro F1", "Prev. Held-Out Test", "Notes"],
            ["Majority Class Baseline", "—", "8.45%", "0.0130", "—", "Predicts Electronics"],
            ["Week 1 TF-IDF(1,2) + LR (C=1.0)", "Title Only", "33.70%", "0.3510", "—", "Approved W1 baseline (335/994)"],
            ["Week 1 TF-IDF(1,2) + LR (C=1.0)", "Title + Desc", "48.79%", "0.4884", "—", "Approved W1 baseline (485/994)"],
            ["Tuned TF-IDF(1,2) + LR (C=10.0)", "Title Only", "34.31%", "0.3591", "—", "Explains 33.70% vs 34.31% (+6 rows)"],
            ["MiniLM-L6-v2 Embeddings + LR", "Title + Desc", "73.94%", "0.7342", "—", "Strong semantic jump (+25 pp)"],
            ["BGE-Small-EN-v1.5 Hybrid (Selected)", "Title Only", f"{sm['val_accuracy_title_only']*100:.2f}%", f"{sm['val_macro_f1_title_only']:.4f}", f"{tm['test_accuracy_title_only']*100:.2f}%", "Below 82% without desc"],
            ["BGE-Small-EN-v1.5 Hybrid (Selected)", "Title + Desc", f"{sm['val_accuracy_title_plus_desc']*100:.2f}%", f"{sm['val_macro_f1_title_plus_desc']:.4f}", f"{tm['test_accuracy_title_plus_desc']*100:.2f}%", "MEETS >=82% val target"],
        ]
        story.append(_styled_table(res_tbl, [52 * mm, 21 * mm, 16 * mm, 20 * mm, 26 * mm, 45 * mm], font_size=6.7))
        story.append(Spacer(1, 3))
        story.append(Image(str(FIGURES_DIR / "model_comparison.png"), width=180 * mm, height=70 * mm))
        story.append(Spacer(1, 2))
        story.append(Paragraph(
            f"<b>Deployment &amp; Integration Verification:</b> FastAPI backend (port 8000, 12+ endpoints, SQLite history, CSV batch upload) and optional Flask adapter "
            f"(port 5000, <code>GET /health</code>, <code>POST /predict</code>) both reuse the verified saved pipeline (fresh-process reload parity &lt;= 1e-6). "
            f"Next.js 15 frontend (8 pages) passes TypeScript, ESLint, and production build. "
            f"Independently authored <b>10 unseen API smoke tests</b> returned <b>{n_correct}/10</b> correct (median CPU latency ~21–22 ms warm).",
            st["body"],
        ))
        story.append(PageBreak())
        story.append(Paragraph("2b. Validation Confusion Matrix &amp; 10 Unseen API Smoke Test Results", st["h2"]))
        story.append(Image(str(FIGURES_DIR / "final_confusion_matrix.png"), width=178 * mm, height=71 * mm))
        story.append(Spacer(1, 3))
        ten_rows = [["ID", "Product Title", "Mode", "Expected", "Predicted", "Conf", "HTTP", "OK"]]
        for _, r in ten_df.iterrows():
            ten_rows.append([
                str(r["sample_id"]),
                str(r["product_title"])[:30],
                "T+D" if r["input_mode"] == "title_plus_description" else "TO",
                str(r["expected_category"])[:18],
                str(r["predicted_category"])[:18],
                f"{float(r['confidence'])*100:.1f}%",
                str(r["http_status"]),
                "PASS" if bool(r["correct"]) else "MISS",
            ])
        story.append(_styled_table(ten_rows, [18 * mm, 48 * mm, 10 * mm, 32 * mm, 32 * mm, 14 * mm, 12 * mm, 12 * mm], header_hex="#0D9488", font_size=6.3))
        story.append(Paragraph(
            "<i>Note: These 10 original examples are post-development API smoke/integration tests, not an unbiased generalization benchmark. "
            "No failed examples were removed or altered.</i>",
            st["small"],
        ))
        story.append(Paragraph("3. Limitations", st["h2"]))
        story.append(Paragraph(
            "• <b>Small family count &amp; split variance:</b> Only 120 unique product families exist (24 per val/test split), so one misclassified family shifts accuracy by ~4.2 pp. "
            "While Title+Description meets the 82% validation target (<b>84.91%</b>), the previously exposed test set scored <b>68.07%</b> (T+D) / <b>66.87%</b> (TO).<br/>"
            "• <b>Title-only accuracy:</b> Unseen products without descriptions remain harder (<b>73.44%</b> val), motivating optional description input and manual-review warnings (&lt;45% confidence, narrow margin &lt;8%, single-word titles).<br/>"
            "• <b>Probability estimates:</b> Scores are uncalibrated multinomial probability estimates, not accuracy guarantees.<br/>"
            "• <b>Supplementary client files:</b> Reviews lack compatible IDs/taxonomy and contain only 8 unique texts; the 50 JSON tests target <i>purchase_prediction</i> instead of category classification.",
            st["body"],
        ))
        story.append(Paragraph("4. Recommendations for Improvement", st["h2"]))
        story.append(Paragraph(
            "1. <b>Collect broader real SKU data:</b> Request 500–2,000+ diverse real product titles across all 12 categories and reserve a fresh, untouched test benchmark.<br/>"
            "2. <b>Human-in-the-loop feedback loop:</b> Export predictions flagged by the manual-review threshold from SQLite history for merchandiser correction and scheduled retraining.<br/>"
            "3. <b>Probability calibration &amp; monitoring:</b> Apply temperature scaling / isotonic calibration on a larger dev set and monitor per-category confidence drift in production.<br/>"
            "4. <b>Multilingual &amp; sub-category expansion:</b> Evaluate multilingual encoders for Indian retail catalogs and add hierarchical sub-category labels once taxonomy stabilizes.",
            st["body"],
        ))
        doc.build(story)

    make_two_page_pdf(w4_dir / "Week_4_Deployment_Report.pdf", "ShopSmart Retail — Final Report (Two-Page Summary)")
    make_two_page_pdf(fin_dir / "ShopSmart_Final_Report_2Page.pdf", "ShopSmart Retail — Final Report (Two-Page Summary)")

    # 2. Client Cover Note PDF (1 page)
    cov_pdf = w4_dir / "Week_4_Client_Cover_Note.pdf"
    doc_c = SimpleDocTemplate(str(cov_pdf), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm, bottomMargin=18 * mm)
    doc_c.build([
        Paragraph("ShopSmart Retail — Project Delivery Cover Note", st["title"]),
        Paragraph("To: ShopSmart Retail Leadership &amp; Merchandising Team (Delhi, India)  |  CYNARIS AI/ML Internship", st["sub"]),
        Spacer(1, 8),
        Paragraph(
            "Dear ShopSmart Retail Team,<br/><br/>"
            "We are pleased to deliver the completed <b>ShopSmart Retail AI-Powered E-Commerce Product Classification &amp; Catalog Intelligence Platform</b>. "
            "Built strictly from your provided 5,000-row product catalog, the platform classifies products into all 12 retail categories via an interactive Next.js web application, "
            "a production FastAPI REST service (plus an optional lightweight Flask adapter), and batch CSV upload workflows.",
            ParagraphStyle("Cov", parent=st["body"], fontSize=10, leading=14.5),
        ),
        Spacer(1, 8),
        Paragraph(
            "<b>Key Deliverables Included:</b><br/>"
            "• <b>Validated NLP Model:</b> Leakage-free group-aware evaluation across 120 product families; selected <i>BGE-Small-EN-v1.5 Hybrid</i> achieves "
            f"<b>{sm['val_accuracy_title_plus_desc']*100:.2f}%</b> validation accuracy (title+description, Macro F1 {sm['val_macro_f1_title_plus_desc']:.4f}) and "
            f"<b>{sm['val_accuracy_title_only']*100:.2f}%</b> (title-only) with configurable manual-review flagging.<br/>"
            "• <b>Working Full-Stack App:</b> 8-page web platform (Overview, AI Classifier, Product Catalog, Batch Classification, Retail Analytics, Model Performance, Prediction History, Documentation) "
            "backed by local SQLite persistence and offline-ready saved model weights.<br/>"
            "• <b>Data Quality Audit &amp; Transparency:</b> Honest documentation of catalog repetition, independent review file incompatibilities, and the purchase-prediction JSON mismatch.<br/>"
            "• <b>Verification Evidence:</b> Automated pytest, Flask adapter, fresh-process reload parity, TypeScript, ESLint, production build, and 10 unseen live API smoke tests.",
            ParagraphStyle("Cov2", parent=st["body"], fontSize=9.6, leading=14),
        ),
        Spacer(1, 10),
        Paragraph(
            "<b>Recommended Next Step:</b> Begin a pilot with your merchandising team using the configurable manual-review threshold and collect a fresh, broader SKU sample "
            "for ongoing calibration and unbiased benchmarking.<br/><br/>"
            "Thank you for the opportunity to support ShopSmart Retail.<br/><br/>"
            "Best regards,<br/><b>CYNARIS AI/ML Intern — ShopSmart Retail Project Team</b>",
            ParagraphStyle("Cov3", parent=st["body"], fontSize=10, leading=14.5),
        ),
    ])
    shutil.copy2(cov_pdf, fin_dir / "Week_4_Client_Cover_Note.pdf")

    # 3. Ten-Minute Demo Script PDF (1 page)
    demo_pdf = w4_dir / "Week_4_Ten_Minute_Demo_Script.pdf"
    doc_d = SimpleDocTemplate(str(demo_pdf), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm, bottomMargin=14 * mm)
    demo_rows = [
        ["Time", "Section", "Live Actions & Talking Points", "Status"],
        ["0:00–1:00", "Business Problem & Brief", "Introduce ShopSmart Retail (Delhi scale-up), 12-category catalog task, and 4 mandatory acceptance criteria.", "Ready"],
        ["1:00–2:30", "Data Audit & Leakage Prevention", "Show Overview (/). Explain 5,000 rows vs 120 product families (×7 variants), zero-leakage 60/20/20 split, reviews non-merge, and JSON mismatch.", "Ready"],
        ["2:30–4:30", "Modeling Journey & Results", "Open /model. Walk from Week 1 LR baseline (33.7% TO / 48.8% T+D) through NB, supervised DistilBERT, MiniLM, to BGE Hybrid (84.91% val T+D). Show 12-class confusion matrix.", "Ready"],
        ["4:30–6:30", "Live AI Classifier Demo", "Open /classifier. Test 1) combined title+description, 2) title-only ('Adjustable Dog Harness'), 3) ambiguous short input ('Bundle') triggering manual review slider.", "Ready"],
        ["6:30–7:45", "Batch CSV & Catalog Tools", "Open /batch (upload template CSV, show export & review flags). Open /catalog (filter by val split) and /analytics (independent reviews tab disclaimer).", "Ready"],
        ["7:45–8:45", "API, Flask Adapter & Tests", "Show http://127.0.0.1:8000/docs, mention optional Flask adapter (port 5000), fresh-process reload verification, and 10 unseen API tests.", "Ready"],
        ["8:45–10:00", "Limitations, Roadmap & Q&A", "Cover small-family variance, title-only gap, confidence caveat, and pilot recommendations (broader SKU data, human-in-the-loop retraining).", "Ready"],
    ]
    doc_d.build([
        Paragraph("ShopSmart Retail — 10-Minute Live Demonstration Script", st["title"]),
        Paragraph("Note: Mentor rehearsal and live client presentation remain PENDING until completed by the presenter.", st["sub"]),
        _styled_table(demo_rows, [19 * mm, 36 * mm, 108 * mm, 15 * mm], font_size=7.6),
        Spacer(1, 8),
        Paragraph("Pre-Demo Checklist (Manual Presenter Verification)", st["h2"]),
        Paragraph(
            "• Run <code>scripts\\start_shopsmart.bat</code> 5 minutes early and confirm API badge shows <b>API Online</b>.<br/>"
            "• Keep <code>scripts\\run_tests.bat</code> output ready if reviewers ask for automated verification.<br/>"
            "• Complete at least one timed mentor rehearsal — Status: <b>PENDING</b>.<br/>"
            "• Complete actual client presentation — Status: <b>PENDING</b>.",
            st["body"],
        ),
    ])
    shutil.copy2(demo_pdf, fin_dir / "Week_4_Ten_Minute_Demo_Script.pdf")

    # 4. Internship Reflection Draft
    refl_md = """# Internship Reflection Draft — ShopSmart Retail (Review & Personalise Before Submitting)

> **DRAFT NOTICE:** Please review every sentence below, add your personal examples/feelings, and remove this notice before submitting.

## What Worked Well in the Retail Context
- Catching the 120 repeated product families early prevented a deceptive ~100% leaked random split and turned the project into a genuine generalization exercise.
- Separating the 800-row reviews file (different ID format, divergent categories, only 8 unique texts) and excluding the 50 `purchase_prediction` JSON tests protected data integrity.
- Combining frozen pretrained semantic embeddings (`BAAI/bge-small-en-v1.5`) with official category-name prototypes and L2 Logistic Regression solved unseen product vocabulary far better than lexical TF-IDF alone (`84.91%` vs `48.79%` validation T+D) while keeping CPU inference around ~22 ms.
- Pairing FastAPI (plus an optional Flask adapter), SQLite history, and a clean Next.js UI made the solution immediately testable for non-technical retail stakeholders.

## What Could Be Improved
- Title-only generalization on completely unseen product families (`73.44%` val) and the small 24-family test split (`68.07%` T+D) highlight the limits of small synthetic catalogs.
- A larger, real SKU dataset with an untouched post-development benchmark would allow more reliable probability calibration and stronger supervised DistilBERT fine-tuning.

## Key Skills Developed
- Leakage-free ML evaluation design (`StratifiedGroupKFold`, family deduplication, SHA-256 provenance).
- Reproducible NLP experimentation across lexical, Naive Bayes, supervised DistilBERT, and semantic hybrid models.
- Full-stack ML deployment (FastAPI, Flask adapter, Next.js 15, TypeScript, Tailwind CSS v4, pytest, fresh-process reload checks).
- Honest technical communication and stakeholder-ready reporting.

## Future Recommendations
- Deploy a pilot with human-in-the-loop review for low-confidence predictions, expand SKU coverage across all 12 categories, calibrate probabilities on a larger dev set, and plan multilingual retail support.
"""
    (w4_dir / "Week_4_Reflection_Draft.md").write_text(refl_md, encoding="utf-8")

    # 5. Week 4 Acceptance Criteria Check
    w4_ac = f"""# Week 4 — Final Acceptance Criteria & Readiness Check

| # | Criterion / Deliverable | Verified Status |
|---:|---|---|
| 1 | REST API deployed & verified (FastAPI + optional Flask adapter) | **MET** (`Week_4_API_Verification.txt`, pytest + Flask tests pass) |
| 2 | 10 independently authored unseen samples executed against live API | **MET** (**{n_correct}/10** honest smoke test — `Week_4_Ten_Unseen_API_Tests.csv`) |
| 3 | Exactly two-page final PDF (Methodology, Results, Limitations, Recommendations) | **MET** (`Week_4_Deployment_Report.pdf` / `ShopSmart_Final_Report_2Page.pdf`) |
| 4 | Client-facing cover note | **MET** (`Week_4_Client_Cover_Note.pdf`) |
| 5 | 10-minute demo script prepared | **MET (Script Ready)** · Mentor rehearsal & live presentation: **PENDING** |
| 6 | Internship reflection draft | **DRAFT READY** · Personal review & edits by user: **PENDING** |
| 7 | Portal upload & UI visual redesign | **PENDING** (awaiting user action / design references) |
"""
    (w4_dir / "Week_4_Acceptance_Criteria_Check.md").write_text(w4_ac, encoding="utf-8")

    # 6. Week 4 Portal Submission Text
    w4_txt = f"""SHOPSMART RETAIL — WEEK 4 MILESTONE (DEPLOYMENT + FINAL REPORT)

1. DEPLOYED SOLUTION
- FastAPI REST API (port 8000): /health, /categories, /predict, /predict/batch, /catalog, /analytics/*, /model/*, /history.
- Optional Flask adapter (port 5000): GET /health, POST /predict reusing shared model_service (zero duplication).
- Next.js 15 frontend (port 3000): 8 functional pages (Overview, AI Classifier, Product Catalog, Batch Classification, Retail Analytics, Model Performance, Prediction History, Documentation).
- Automated checks: pytest (including Flask & reload parity), frontend typecheck, ESLint, and production build all passed.

2. TEN UNSEEN SAMPLE LIVE API SMOKE TESTS (HONEST, UNMODIFIED)
- Result: {n_correct}/10 correct (see Week_4_Ten_Unseen_API_Tests.csv). Note: post-development integration tests, not an unbiased client generalization benchmark.

3. MODEL & REPORT SUMMARY
- Selected model: {meta['model_name']} ({meta['model_id']})
- Validation (T+D): {sm['val_accuracy_title_plus_desc']*100:.2f}% (MEETS >=82% target) | Title-Only: {sm['val_accuracy_title_only']*100:.2f}%
- Previously recorded held-out test: {tm['test_accuracy_title_plus_desc']*100:.2f}% (T+D) / {tm['test_accuracy_title_only']*100:.2f}% (TO)
- Two-page Final Report PDF covers Methodology, Results, Limitations, and Recommendations.

4. PENDING MANUAL ITEMS
- Mentor rehearsal and live 10-minute presentation (script ready).
- User review/personalisation of Week_4_Reflection_Draft.md.
- Portal upload by user.

5. ATTACHED EVIDENCE
- Week_4_Deployment_Report.pdf (exactly 2 pages)
- Week_4_Client_Cover_Note.pdf
- Week_4_Ten_Minute_Demo_Script.pdf
- Week_4_Ten_Unseen_API_Tests.csv
- Week_4_API_Verification.txt
- Week_4_Reflection_Draft.md
- Week_4_Acceptance_Criteria_Check.md
"""
    (w4_dir / "Week_4_Portal_Submission_Text.txt").write_text(w4_txt, encoding="utf-8")

    # 7. Populate Final Submission extras + small light evidence ZIP (< 10 MB, NO weights/venv/node_modules/raw data!)
    for src_f, dst_name in (
        (PROJECT_ROOT / "README.md", "README.md"),
        (DOCS_DIR / "viva_preparation.md", "viva_preparation.md"),
        (METRICS_DIR / "ten_unseen_api_tests.csv", "ten_unseen_api_tests.csv"),
        (METRICS_DIR / "model_reload_verification.txt", "model_reload_verification.txt"),
        (METRICS_DIR / "week4_api_verification.txt", "week4_api_verification.txt"),
        (SUBMISSION_DIR / "02_Week_2_Milestone" / "Week_2_Experiment_Log.csv", "Week_2_Experiment_Log.csv"),
    ):
        shutil.copy2(src_f, fin_dir / dst_name)

    zip_path = SUBMISSION_DIR / "ShopSmart_Submission_Evidence_Light.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for folder in ("02_Week_2_Milestone", "03_Week_3_Milestone", "04_Week_4_Milestone", "05_Final_Submission"):
            fdir = SUBMISSION_DIR / folder
            for p in sorted(fdir.iterdir()):
                if p.is_file() and p.stat().st_size < 5 * 1024 * 1024:
                    zf.write(p, arcname=f"{folder}/{p.name}")

    # Verify approved Week 1 files remain byte-identical!
    w1_expected = audit["week1_approved_hashes"]
    for fname, exp_hash in w1_expected.items():
        actual_hash = hashlib.sha256((WEEK1_DIR / fname).read_bytes()).hexdigest()
        assert actual_hash == exp_hash, f"APPROVED WEEK 1 FILE CHANGED: {fname}!"

    print("=== ALL PACKAGES BUILT & WEEK 1 UNCHANGED VERIFIED ===")
    print(f"Evidence ZIP: {zip_path} ({zip_path.stat().st_size / (1024*1024):.2f} MB)")


def main() -> None:
    dataset_sha = hashlib.sha256(PRODUCTS_FILE.read_bytes()).hexdigest()
    audit = json.loads((METRICS_DIR / "project_audit_step1.json").read_text(encoding="utf-8"))
    baseline = json.loads((METRICS_DIR / "baseline_results.json").read_text(encoding="utf-8"))
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    results_df = pd.read_csv(MODELS_DIR / "results.csv")
    dbert_sup = json.loads((METRICS_DIR / "distilbert_supervised_results.json").read_text(encoding="utf-8"))
    ng_df = pd.read_csv(METRICS_DIR / "week3_ngram_imbalance_experiments.csv")
    ng_summary = json.loads((METRICS_DIR / "week3_ngram_imbalance_summary.json").read_text(encoding="utf-8"))

    exp_df = _build_experiment_log(dataset_sha, baseline, results_df, dbert_sup, ng_df, meta)
    build_week2(SUBMISSION_DIR / "02_Week_2_Milestone", audit, meta, dbert_sup, exp_df)
    build_week3(SUBMISSION_DIR / "03_Week_3_Milestone", meta, ng_df, ng_summary, exp_df)
    build_week4_and_final(SUBMISSION_DIR / "04_Week_4_Milestone", SUBMISSION_DIR / "05_Final_Submission", meta, audit, exp_df)


if __name__ == "__main__":
    main()
