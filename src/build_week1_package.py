"""Generate the complete Week 1 Revision submission package from actual verified metrics."""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.config import FIGURES_DIR, METRICS_DIR, WEEK1_DIR


def build_week1_markdown_files(
    inventory: dict,
    quality: dict,
    splits: dict,
    baseline: dict,
) -> None:
    pc = quality["product_catalog"]
    rv = quality["product_reviews"]
    ec = quality["ecommerce_tests"]

    t_only = baseline["title_only"]
    t_both = baseline["title_plus_description"]
    maj = baseline["majority_class_baseline"]

    inv_map = {f["filename"]: f for f in inventory["files"]}

    # TASK 1: Client Brief in 5 concise sentences, quoting official brief / acceptance criteria
    brief_md = """# Week 1 — Task 1: Restated ShopSmart Retail Client Brief

Below is the ShopSmart Retail brief restated in five concise sentences, each directly quoting the corresponding portion of the official client brief or mandatory acceptance criteria.

1. **Goal & Data:** We are building an automated product category classifier trained on the client's 5,000-record e-commerce catalog containing product titles and descriptions — *"Create a product category classifier for an e-commerce catalog using the provided 5000-row CSV containing product titles and descriptions."*
2. **Model & Taxonomy:** We will train and evaluate lightweight text classifiers (such as Naive Bayes and Logistic Regression, with DistilBERT considered if warranted) to assign each product into one of 12 retail categories — *"Train or fine-tune a lightweight text classifier, Naive Bayes or DistilBERT, to assign products to one of 12 categories."*
3. **Interactive Web Interface:** The solution includes a user-facing web application where users enter a product title and receive the predicted category along with model confidence — *"Build a simple web UI to test single predictions."* and *"Web UI accepts a product title and returns category and confidence."*
4. **Accuracy & Error Analysis:** The classifier must reach at least 82% validation accuracy under a leakage-free evaluation protocol and be accompanied by a 12-class confusion matrix — *"Validation accuracy >= 82%."* and *"A confusion matrix is provided."*
5. **Reproducible Deployment Artifact:** The final trained preprocessing and classification pipeline must be persisted to disk so it can be reliably reloaded for serving and testing — *"Trained model is saved and loadable."*
"""

    # TASK 2: Data & Tooling Inventory
    data_inv_md = f"""# Week 1 — Task 2: Data & Tooling Inventory

## 1. Supplied Client Files (`data/raw/`, verified SHA-256 checksums)

| File | Size (Bytes) | SHA-256 (prefix) | Shape / Contents | Key Data Quality Findings | Role & Acceptance Criteria Supported |
|---|---:|---|---|---|---|
| `aiml_shopmart_products.csv` | {inv_map['aiml_shopmart_products.csv']['size_bytes']:,} | `{inv_map['aiml_shopmart_products.csv']['sha256'][:16]}…` | {pc['rows']:,} rows × {pc['columns']} cols; {pc['num_categories']} categories | Zero missing values, zero exact row duplicates, zero description→category conflicts; **high repetition**: {pc['unique_titles_raw']} unique titles ({pc['unique_base_titles']} base families × 7 variants) and {pc['unique_descriptions_raw']} unique descriptions (10/category). Pet Supplies has {pc['minority_class_count']} rows vs {pc['majority_class_count']} in the other 11 classes. 1 non-ASCII character (`×` in whiteboard title); 1 likely typo (`Stapless`). | Primary training/validation/test source (**Criteria 1, 2, 3, 4**). |
| `aiml_product_reviews.csv` | {inv_map['aiml_product_reviews.csv']['size_bytes']:,} | `{inv_map['aiml_product_reviews.csv']['sha256'][:16]}…` | {rv['rows']:,} rows × {rv['columns']} cols; {rv['unique_product_ids']} distinct `product_id`s | Only **{rv['unique_review_texts']} unique review texts** across {rv['rows']} rows. **Incompatible ID format** (`PROD-0195` 4-digit vs catalog `PROD-00001` 5-digit; **0 exact ID overlap**). **Different category taxonomy** (10 labels such as `Auto`, `Clothing`, `Furniture`, `Grocery`). Rating/sentiment mismatch: {rv['rating_vs_sentiment_anomalies']['rating_4_or_5_not_positive']} reviews rated 4–5 are not `positive`; {rv['review_length_char_mismatch_count']} rows have `review_length_chars != len(review_text)`. | Supplementary independent analytics only (**NOT merged** with catalog; **NOT used** for classifier training/eval). |
| `aiml_ecommerce_tests.json` | {inv_map['aiml_ecommerce_tests.json']['size_bytes']:,} | `{inv_map['aiml_ecommerce_tests.json']['sha256'][:16]}…` | {ec['num_test_cases']} JSON test cases | All {ec['num_test_cases']} cases specify `model_target = "purchase_prediction"` with behavioral features (`{', '.join(ec['input_fields'])}`) and binary labels (`{ec['expected_label_distribution']}`). | **Excluded** from category classifier evaluation (wrong task & input schema). Documented as limitation. |

### Full SHA-256 Checksums
- `aiml_shopmart_products.csv`: `{inv_map['aiml_shopmart_products.csv']['sha256']}`
- `aiml_product_reviews.csv`: `{inv_map['aiml_product_reviews.csv']['sha256']}`
- `aiml_ecommerce_tests.json`: `{inv_map['aiml_ecommerce_tests.json']['sha256']}`

## 2. Verified Development Environment & Tooling
- **OS & Workspace:** Windows, isolated Git repo inside `ShopSmart_Retail_Client_Project/`
- **Python Environment:** Python 3.10.11 in isolated virtual environment (`venv\\Scripts\\python.exe`); `pip check` verified clean
- **Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB VRAM) available if transformer fine-tuning is needed
- **ML & NLP Stack:** NumPy, Pandas, scikit-learn, SciPy, Joblib
- **Visualization & Reporting:** Matplotlib, Seaborn, ReportLab, Pillow
- **Notebooks:** Jupyter, IPyKernel, nbconvert, nbformat
- **Web Stack (Planned/Built):** FastAPI + Uvicorn + Pydantic backend; Next.js (Node.js v22.20.0, npm 10.9.3) + React + TypeScript + Tailwind CSS v4 frontend
- **Testing:** Pytest + HTTPX (API & regression suites)
"""

    # TASK 3: Acceptance Criteria Map
    t_only_status = "MET (Baseline)" if t_only["val_accuracy"] >= 0.82 else "NOT YET MET (Active Priority)"
    t_both_status = "MET (Baseline)" if t_both["val_accuracy"] >= 0.82 else "NOT YET MET (Active Priority)"
    overall_c1_status = (
        f"IN PROGRESS — Title-only Val Acc = {t_only['val_accuracy']*100:.2f}% ({t_only_status}); "
        f"Title+Desc Val Acc = {t_both['val_accuracy']*100:.2f}% ({t_both_status}). "
        f"Further model comparison (Week 2) required under strict leakage-free group split."
    )
    ac_map_md = f"""# Week 1 — Task 3: Acceptance Criteria Traceability Map

| # | Official Acceptance Criterion | Target Week | Implementation Method | Required Evidence | Current Verified Status (Week 1) |
|---:|---|---|---|---|---|
| 1 | Validation accuracy >= 82% | Week 1 (baseline) → Week 2 (target) | Leakage-free stratified group-aware split (seed=42, 60/20/20 by 120 product families). Compare TF-IDF + Logistic Regression baseline, Multinomial/Complement Naive Bayes, n-gram tuning, and DistilBERT only if justified. | `outputs/metrics/baseline_results.json`, `models/results.csv`, cross-validation & held-out test metrics | **{overall_c1_status}** |
| 2 | Web UI accepts a product title and returns category and confidence | Week 3 | FastAPI `POST /predict` (`product_title` required, `description` optional) backed by saved model probabilities; Next.js AI Classifier UI displaying predicted category, confidence score, top-3 alternatives, and manual-review flag. | Live UI + API tests (`tests/`), `backend/`, `frontend/` | **PLANNED (Week 3)** — Baseline supports title-only & title+description inference. |
| 3 | Trained model is saved and loadable | Week 1 (baseline) → Week 2 (production) | Persist complete fitted sklearn pipeline via `joblib` alongside class mapping, metadata JSON, and reload-parity unit test. | `models/baseline_logistic_regression.joblib` (verified now); `models/production_pipeline.joblib` + `models/model_metadata.json` (Week 2) | **VERIFIED (Week 1 Baseline Saved)** — Production pipeline scheduled for Week 2. |
| 4 | A confusion matrix is provided | Week 1 (baseline) → Week 2 (final) | 12-class Seaborn/Matplotlib confusion matrix evaluated strictly on the unseen-family validation set (and final test set in Week 2). | `outputs/figures/baseline_confusion_matrix.png`, `outputs/figures/baseline_confusion_matrix_title_only.png` | **VERIFIED (Week 1 Baseline Generated)** — Both title+description and title-only matrices exported. |

### Open / Unresolved Items Flagged
- **Criterion 1 (82% Validation Accuracy):** Because we strictly enforce zero product-family leakage (no repeated description or variant title crosses splits), generalizing from **72 training product families (6/category)** to **24 completely unseen validation families (2/category)** is substantially harder than a leaked random split. Title-only baseline accuracy is **{t_only['val_accuracy']*100:.2f}%** and title+description baseline accuracy is **{t_both['val_accuracy']*100:.2f}%**. Next step (Phase 5 / Week 2) systematically evaluates Naive Bayes variants, character/word n-grams, feature engineering, and pretrained semantic models (DistilBERT / embeddings) to close the gap honestly without relaxing the leakage-free protocol.
"""

    # Portal Submission Text (concise, metric-backed)
    sp_tr = splits["splits"]["train"]
    sp_va = splits["splits"]["val"]
    sp_te = splits["splits"]["test"]
    portal_txt = f"""SHOPSMART RETAIL — WEEK 1 MILESTONE (REVISION SUBMISSION)
Project: AI-Powered E-Commerce Product Classification & Catalog Intelligence Platform

1. DATASET AUDIT (VERIFIED)
- Primary catalog (aiml_shopmart_products.csv): {pc['rows']:,} rows, {pc['columns']} columns, {pc['num_categories']} categories.
- Quality: 0 missing values, 0 exact row duplicates, 0 description->category conflicts.
- Class balance: 11 categories x {pc['majority_class_count']} records; {pc['minority_class_name']} x {pc['minority_class_count']} records.
- Repetition finding (critical for leakage prevention): {pc['unique_product_ids']:,} unique product IDs, {pc['unique_titles_raw']} unique titles ({pc['unique_base_titles']} base products x 7 variants: Base, Pro, Plus, Lite, Bundle, Combo Pack, Value Edition), and {pc['unique_descriptions_raw']} unique descriptions (10 product families per category).
- Text lengths: Title mean {pc['title_word_count_stats']['mean']} words ({pc['title_word_count_stats']['min']}-{pc['title_word_count_stats']['max']}); Description mean {pc['description_word_count_stats']['mean']} words ({pc['description_word_count_stats']['min']}-{pc['description_word_count_stats']['max']}).
- Price (catalog analytics only, excluded from features): INR {pc['price_inr_stats_catalog_only']['min']:,.0f}-{pc['price_inr_stats_catalog_only']['max']:,.0f} (mean INR {pc['price_inr_stats_catalog_only']['mean']:,.2f}).
- Reviews file (aiml_product_reviews.csv): {rv['rows']} rows, {rv['unique_product_ids']} product IDs, only {rv['unique_review_texts']} unique review texts, 0 exact ID overlap with catalog (PROD-0195 vs PROD-00001), divergent taxonomy -> treated as independent supplementary analytics only.
- E-commerce JSON (aiml_ecommerce_tests.json): {ec['num_test_cases']} cases, all target purchase_prediction -> excluded from category classifier evaluation.

2. PREPROCESSING & LEAKAGE-FREE SPLITS
- Cleaning: NFKC Unicode normalization (e.g., whiteboard '×' -> 'x'), typographic punctuation cleanup, whitespace collapse, suffix stripping for base product-family grouping.
- Feature policy: Inputs = product_title and description only; target = category; excluded = product_id, category, price_inr.
- Split strategy: Reproducible stratified group-aware split by family_id (seed=42, 60/20/20):
  * Train: {sp_tr['rows']:,} rows ({sp_tr['groups']} families, 6/category)
  * Validation: {sp_va['rows']:,} rows ({sp_va['groups']} families, 2/category)
  * Held-out Test (untouched): {sp_te['rows']:,} rows ({sp_te['groups']} families, 2/category)
- Verified zero overlap across splits for family_id, normalized title, base title, normalized description, and product_id.

3. WEEK 1 BASELINE MODEL (TF-IDF 1-2 n-grams + Logistic Regression)
- Majority-class baseline (val): {maj['val_accuracy']*100:.2f}% (class: {maj['majority_class']})
- Title-Only Baseline:
  * Train accuracy: {t_only['train_accuracy']*100:.2f}%
  * Validation accuracy: {t_only['val_accuracy']*100:.2f}% (family-level: {t_only['val_family_level_accuracy']*100:.2f}%)
  * Macro Precision / Recall / F1: {t_only['val_macro_precision']:.4f} / {t_only['val_macro_recall']:.4f} / {t_only['val_macro_f1']:.4f}
  * Train time: {t_only['train_duration_seconds']:.3f}s
- Title + Description Baseline:
  * Train accuracy: {t_both['train_accuracy']*100:.2f}%
  * Validation accuracy: {t_both['val_accuracy']*100:.2f}% (family-level: {t_both['val_family_level_accuracy']*100:.2f}%)
  * Macro Precision / Recall / F1: {t_both['val_macro_precision']:.4f} / {t_both['val_macro_recall']:.4f} / {t_both['val_macro_f1']:.4f}
  * Train time: {t_both['train_duration_seconds']:.3f}s

4. ACCEPTANCE CRITERIA STATUS & NEXT STEPS
- Criterion 1 (Val Acc >= 82%): In progress (honest baseline under strict unseen-family split reported above; Week 2 compares Naive Bayes, n-gram tuning, and semantic/transformer approaches).
- Criterion 2 (Web UI): Scheduled for Week 3 (FastAPI + Next.js).
- Criterion 3 (Saved & loadable model): Met for Week 1 baseline (models/baseline_logistic_regression.joblib).
- Criterion 4 (Confusion matrix): Met (outputs/figures/baseline_confusion_matrix.png & title-only variant).

5. ATTACHED EVIDENCE
- Week_1_Dataset_and_Baseline_Report.pdf (one-page report with actual metrics & confusion matrix)
- Week_1_Client_Brief.md
- Week_1_Data_Inventory.md
- Week_1_Acceptance_Criteria_Map.md
- baseline_results.json
- baseline_confusion_matrix.png
"""

    (WEEK1_DIR / "Week_1_Client_Brief.md").write_text(brief_md, encoding="utf-8")
    (WEEK1_DIR / "Week_1_Data_Inventory.md").write_text(data_inv_md, encoding="utf-8")
    (WEEK1_DIR / "Week_1_Acceptance_Criteria_Map.md").write_text(ac_map_md, encoding="utf-8")
    (WEEK1_DIR / "Week_1_Portal_Submission_Text.txt").write_text(portal_txt, encoding="utf-8")


def build_week1_pdf(quality: dict, splits: dict, baseline: dict) -> Path:
    pdf_path = WEEK1_DIR / "Week_1_Dataset_and_Baseline_Report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=12 * mm,
        rightMargin=12 * mm,
        topMargin=10 * mm,
        bottomMargin=10 * mm,
        title="ShopSmart Retail - Week 1 Dataset and Baseline Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom", parent=styles["Heading1"],
        fontSize=14.5, leading=17, textColor=colors.HexColor("#0F172A"), spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "SubCustom", parent=styles["Normal"],
        fontSize=8.5, leading=10.5, textColor=colors.HexColor("#475569"), spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "H2Custom", parent=styles["Heading2"],
        fontSize=9.8, leading=11.5, textColor=colors.HexColor("#1E3A5F"), spaceBefore=5, spaceAfter=2.5,
    )
    body_style = ParagraphStyle(
        "BodyCustom", parent=styles["Normal"],
        fontSize=8.0, leading=10.2, textColor=colors.HexColor("#1E293B"), spaceAfter=2,
    )
    small_style = ParagraphStyle(
        "SmallCustom", parent=styles["Normal"],
        fontSize=7.2, leading=8.8, textColor=colors.HexColor("#475569"),
    )

    pc = quality["product_catalog"]
    rv = quality["product_reviews"]
    ec = quality["ecommerce_tests"]
    sp_tr = splits["splits"]["train"]
    sp_va = splits["splits"]["val"]
    sp_te = splits["splits"]["test"]
    t_only = baseline["title_only"]
    t_both = baseline["title_plus_description"]
    maj = baseline["majority_class_baseline"]

    story = []
    story.append(Paragraph("ShopSmart Retail — Week 1 Dataset &amp; Baseline Report", title_style))
    story.append(Paragraph(
        "CYNARIS AI/ML Client Project (Revision Submission)  |  Seed: 42  |  Leakage-Free Stratified Group Split",
        subtitle_style,
    ))

    # 1. KPI Summary Table
    story.append(Paragraph("1. Verified Dataset Statistics (aiml_shopmart_products.csv)", h2_style))
    kpi_data = [
        ["Records", "Categories", "Unique IDs", "Unique Titles", "Unique Descs", "Missing / Dupes", "Class Balance"],
        [
            f"{pc['rows']:,}",
            f"{pc['num_categories']}",
            f"{pc['unique_product_ids']:,}",
            f"{pc['unique_titles_raw']} (120×7)",
            f"{pc['unique_descriptions_raw']} (10/cat)",
            f"0 / 0",
            f"11×420; Pet: 380",
        ],
    ]
    kpi_tbl = Table(kpi_data, colWidths=[24 * mm, 21 * mm, 25 * mm, 30 * mm, 28 * mm, 27 * mm, 31 * mm])
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A5F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.6),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F1F5F9")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 2.5))
    story.append(Paragraph(
        f"<b>Text lengths:</b> Title mean {pc['title_word_count_stats']['mean']} words "
        f"({pc['title_word_count_stats']['min']}–{pc['title_word_count_stats']['max']}); "
        f"Description mean {pc['description_word_count_stats']['mean']} words "
        f"({pc['description_word_count_stats']['min']}–{pc['description_word_count_stats']['max']}). "
        f"<b>Price (catalog only, excluded from features):</b> INR {pc['price_inr_stats_catalog_only']['min']:,.0f}–"
        f"{pc['price_inr_stats_catalog_only']['max']:,.0f} (mean INR {pc['price_inr_stats_catalog_only']['mean']:,.2f}). "
        f"<b>Audit anomalies:</b> 1 non-ASCII char ('×' in whiteboard title), 1 likely typo ('Stapless'), "
        f"0 description→category conflicts.",
        body_style,
    ))

    # 2. Preprocessing & Split Table
    story.append(Paragraph("2. Preprocessing Methodology &amp; Leakage-Free Group Split", h2_style))
    story.append(Paragraph(
        "<b>Cleaning:</b> NFKC Unicode normalization (e.g., '×'→'x'), typographic punctuation cleanup, whitespace collapse, "
        "and variant-suffix stripping (Pro, Plus, Lite, Bundle, Combo Pack, Value Edition) to identify all 120 product families. "
        "<b>Feature policy:</b> Inputs = <i>product_title</i> and <i>description</i> only; target = <i>category</i>; "
        "excluded = <i>product_id</i>, <i>category</i>, <i>price_inr</i>. All TF-IDF vectorizers are fit strictly on training data. "
        "<b>Leakage check:</b> Verified <b>0 overlap</b> across train/val/test for family_id, normalized title, base title, and description.",
        body_style,
    ))
    split_data = [
        ["Split", "Rows", "Row Share", "Product Families", "Families / Cat", "Unique Titles", "Role"],
        ["Train", f"{sp_tr['rows']:,}", f"{sp_tr['row_share']*100:.1f}%", f"{sp_tr['groups']}", "6", f"{sp_tr['unique_titles']}", "Fit vectorizer & model"],
        ["Validation", f"{sp_va['rows']:,}", f"{sp_va['row_share']*100:.1f}%", f"{sp_va['groups']}", "2", f"{sp_va['unique_titles']}", "Model comparison & selection"],
        ["Test (held out)", f"{sp_te['rows']:,}", f"{sp_te['row_share']*100:.1f}%", f"{sp_te['groups']}", "2", f"{sp_te['unique_titles']}", "Untouched final evaluation"],
    ]
    sp_tbl = Table(split_data, colWidths=[28 * mm, 18 * mm, 21 * mm, 28 * mm, 24 * mm, 24 * mm, 43 * mm])
    sp_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0D9488")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("ALIGN", (1, 0), (5, -1), "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("ALIGN", (6, 0), (6, -1), "LEFT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(sp_tbl)

    # 3. Baseline Results Table
    story.append(Paragraph("3. Week 1 Baseline Model Results — TF-IDF (1–2 n-grams) + Logistic Regression", h2_style))
    res_data = [
        ["Configuration", "Train Acc", "Val Acc (Rows)", "Val Acc (Families)", "Macro Prec", "Macro Rec", "Macro F1", "Train Time"],
        ["Majority Class (" + maj["majority_class"] + ")", "—", f"{maj['val_accuracy']*100:.2f}%", "—", "—", "—", f"{maj['val_macro_f1']:.4f}", "—"],
        ["LR — Title Only", f"{t_only['train_accuracy']*100:.2f}%", f"{t_only['val_accuracy']*100:.2f}%", f"{t_only['val_family_level_accuracy']*100:.2f}%", f"{t_only['val_macro_precision']:.4f}", f"{t_only['val_macro_recall']:.4f}", f"{t_only['val_macro_f1']:.4f}", f"{t_only['train_duration_seconds']:.3f}s"],
        ["LR — Title + Description", f"{t_both['train_accuracy']*100:.2f}%", f"{t_both['val_accuracy']*100:.2f}%", f"{t_both['val_family_level_accuracy']*100:.2f}%", f"{t_both['val_macro_precision']:.4f}", f"{t_both['val_macro_recall']:.4f}", f"{t_both['val_macro_f1']:.4f}", f"{t_both['train_duration_seconds']:.3f}s"],
    ]
    res_tbl = Table(res_data, colWidths=[48 * mm, 19 * mm, 24 * mm, 25 * mm, 18 * mm, 18 * mm, 17 * mm, 17 * mm])
    res_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A5F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.4),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8FAFC"), colors.white, colors.HexColor("#ECFDF5")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(res_tbl)

    # 4. Side-by-side Charts (Confusion Matrix + Category Distribution)
    story.append(Paragraph("4. Baseline Confusion Matrix &amp; Dataset Visuals", h2_style))
    cm_img = Image(str(FIGURES_DIR / "baseline_confusion_matrix.png"), width=98 * mm, height=76 * mm)
    cat_img = Image(str(FIGURES_DIR / "category_distribution.png"), width=86 * mm, height=52 * mm)
    img_tbl = Table([[cm_img, cat_img]], colWidths=[100 * mm, 86 * mm])
    img_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 1),
        ("RIGHTPADDING", (0, 0), (-1, -1), 1),
        ("TOPPADDING", (0, 0), (-1, -1), 1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
    ]))
    story.append(img_tbl)

    # 5. Findings & Limitations
    story.append(Paragraph("5. Key Findings, Supplementary File Audit &amp; Next Steps", h2_style))
    story.append(Paragraph(
        f"• <b>Why group-aware splitting matters:</b> Every description repeats ~41–42 times across 7 variants; a random row split leaks exact duplicates "
        f"and inflates accuracy artificially. With 0 overlap across families, generalizing from 72 train families to 24 unseen validation families is genuinely challenging.<br/>"
        f"• <b>Acceptance criterion (≥82%):</b> Baseline LR achieves <b>{t_only['val_accuracy']*100:.2f}%</b> (title-only) and "
        f"<b>{t_both['val_accuracy']*100:.2f}%</b> (title+description). Week 2 evaluates Naive Bayes, char/word n-grams, and pretrained semantic models/DistilBERT "
        f"to improve honest unseen-family accuracy without compromising evaluation integrity.<br/>"
        f"• <b>Supplementary files excluded from modeling:</b> <i>aiml_product_reviews.csv</i> ({rv['rows']} rows, {rv['unique_review_texts']} unique texts, "
        f"0 exact ID overlap with catalog, divergent taxonomy, {rv['rating_vs_sentiment_anomalies']['rating_4_or_5_not_positive']} rating≥4 non-positive rows) "
        f"is retained for independent analytics only. <i>aiml_ecommerce_tests.json</i> ({ec['num_test_cases']} <i>purchase_prediction</i> cases) is unrelated to category classification.<br/>"
        f"• <b>Saved artifacts:</b> <i>models/baseline_logistic_regression.joblib</i> | <i>outputs/metrics/baseline_results.json</i> | <i>outputs/figures/baseline_confusion_matrix.png</i>.",
        small_style,
    ))

    doc.build(story)
    return pdf_path


def main() -> None:
    inventory = json.loads((METRICS_DIR / "data_inventory.json").read_text(encoding="utf-8"))
    quality = json.loads((METRICS_DIR / "data_quality_report.json").read_text(encoding="utf-8"))
    splits = json.loads((METRICS_DIR / "split_summary.json").read_text(encoding="utf-8"))
    baseline = json.loads((METRICS_DIR / "baseline_results.json").read_text(encoding="utf-8"))

    build_week1_markdown_files(inventory, quality, splits, baseline)
    pdf_path = build_week1_pdf(quality, splits, baseline)
    size_kb = pdf_path.stat().st_size / 1024
    print(f"=== WEEK 1 SUBMISSION PACKAGE GENERATED ===")
    print(f"PDF: {pdf_path} ({size_kb:.1f} KB)")
    for f in sorted(WEEK1_DIR.iterdir()):
        print(f"  - {f.name} ({f.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
