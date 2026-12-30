"""Generate final evidence-based docs, concise PDF report, and Weeks 2-4 + Final submission folders."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.config import DOCS_DIR, FIGURES_DIR, METRICS_DIR, MODELS_DIR, SUBMISSION_DIR


def _build_final_pdf(
    quality: dict,
    splits: dict,
    baseline: dict,
    meta: dict,
    results_df: pd.DataFrame,
    out_pdf: Path,
) -> Path:
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=13 * mm,
        rightMargin=13 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
        title="ShopSmart Retail - Final AI/ML Project Report",
    )
    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("T", parent=styles["Heading1"], fontSize=16, leading=19, textColor=colors.HexColor("#0F172A"), spaceAfter=3)
    sub_s = ParagraphStyle("S", parent=styles["Normal"], fontSize=8.8, leading=11, textColor=colors.HexColor("#475569"), spaceAfter=8)
    h2_s = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=10.5, leading=12.5, textColor=colors.HexColor("#1E3A5F"), spaceBefore=7, spaceAfter=3)
    body_s = ParagraphStyle("B", parent=styles["Normal"], fontSize=8.3, leading=10.8, textColor=colors.HexColor("#1E293B"), spaceAfter=3)

    pc = quality["product_catalog"]
    rv = quality["product_reviews"]
    ec = quality["ecommerce_tests"]
    sm = meta["selected_metrics"]
    tm = meta["final_test_metrics"]
    c82 = meta["criterion_82_status"]

    story = []
    story.append(Paragraph("ShopSmart Retail — Final Project Report", title_s))
    story.append(Paragraph(
        "AI-Powered E-Commerce Product Classification &amp; Catalog Intelligence Platform  |  CYNARIS 4-Week Internship",
        sub_s,
    ))

    # Executive Summary
    story.append(Paragraph("1. Executive Summary &amp; Acceptance Criteria Status", h2_s))
    ac_data = [
        ["#", "Mandatory Acceptance Criterion", "Verified Result", "Status"],
        ["1", "Validation accuracy >= 82%", f"Title+Desc: {sm['val_accuracy_title_plus_desc']*100:.2f}% | Title-Only: {sm['val_accuracy_title_only']*100:.2f}%", "MET (T+D)" if c82["title_plus_desc_val_meets"] else "REVIEW"],
        ["2", "Web UI accepts title & returns category + confidence", "Next.js 15 /classifier + FastAPI POST /predict (tested)", "MET"],
        ["3", "Trained model is saved and loadable", f"models/production_pipeline.joblib ({meta['pipeline_joblib_size_kb']} KB + local encoder)", "MET"],
        ["4", "A confusion matrix is provided", "12-class val & test matrices exported as PNG + interactive UI", "MET"],
    ]
    t_ac = Table(ac_data, colWidths=[8 * mm, 69 * mm, 82 * mm, 24 * mm])
    t_ac.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A5F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.7),
        ("ALIGN", (0, 0), (0, -1), "CENTER"),
        ("ALIGN", (3, 0), (3, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(t_ac)

    # Dataset & Leakage Control
    story.append(Paragraph("2. Data Audit &amp; Leakage-Free Split Protocol", h2_s))
    sp_tr = splits["splits"]["train"]
    sp_va = splits["splits"]["val"]
    sp_te = splits["splits"]["test"]
    story.append(Paragraph(
        f"The primary catalog (<i>aiml_shopmart_products.csv</i>) has <b>{pc['rows']:,} rows</b>, {pc['columns']} columns, "
        f"<b>{pc['num_categories']} categories</b> (11×420; Pet Supplies: 380), 0 missing values, and 0 exact duplicate rows. "
        f"Crucially, it contains only <b>{pc['unique_descriptions_raw']} unique descriptions</b> (10 families/category) and "
        f"<b>{pc['unique_titles_raw']} unique titles</b> (×7 variants). To prevent duplicate leakage, we built a stratified "
        f"group-aware split (seed 42): <b>Train = {sp_tr['rows']:,} rows ({sp_tr['groups']} families)</b>, "
        f"<b>Val = {sp_va['rows']:,} rows ({sp_va['groups']} families)</b>, "
        f"<b>Test = {sp_te['rows']:,} rows ({sp_te['groups']} families)</b>, with verified <b>0 overlap</b> across groups, titles, and descriptions. "
        f"<i>aiml_product_reviews.csv</i> ({rv['rows']} rows, {rv['unique_review_texts']} unique texts, 0 exact ID overlap) "
        f"is retained solely for independent analytics. <i>aiml_ecommerce_tests.json</i> ({ec['num_test_cases']} <i>purchase_prediction</i> cases) is excluded from category evaluation.",
        body_s,
    ))

    # Model Comparison Table
    story.append(Paragraph("3. Model Comparison (Strict Unseen-Family Evaluation)", h2_s))
    comp_rows = [["Mode", "Model", "Group CV", "Val Acc", "Val Macro F1", "Fam Acc"]]
    for _, r in results_df.sort_values(["mode", "val_accuracy"], ascending=[True, False]).iterrows():
        comp_rows.append([
            "Title+Desc" if r["mode"] == "title_plus_description" else "Title Only",
            str(r["model_name"]).replace("Logistic Regression", "LR").replace("Embeddings", "Emb."),
            f"{r['cv_mean_accuracy']*100:.1f}%" if r["cv_mean_accuracy"] > 0 else "—",
            f"{r['val_accuracy']*100:.2f}%",
            f"{r['val_macro_f1']:.3f}",
            f"{r['val_family_accuracy']*100:.1f}%",
        ])
    t_comp = Table(comp_rows, colWidths=[20 * mm, 82 * mm, 19 * mm, 20 * mm, 22 * mm, 20 * mm])
    t_comp.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0D9488")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.1),
        ("ALIGN", (2, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story.append(t_comp)

    story.append(PageBreak())
    story.append(Paragraph("3b. Visual Model Comparison &amp; Held-Out Test Confusion Matrix", h2_s))
    story.append(Image(str(FIGURES_DIR / "model_comparison.png"), width=182 * mm, height=78 * mm))
    story.append(Spacer(1, 8))
    story.append(Image(str(FIGURES_DIR / "final_test_confusion_matrix.png"), width=138 * mm, height=110 * mm))

    story.append(PageBreak())
    story.append(Paragraph("4. Final Model Evaluation &amp; Held-Out Test Results", h2_s))
    story.append(Paragraph(
        f"<b>Selected Production Model:</b> {meta['model_name']} (<code>{meta['model_id']}</code>)<br/>"
        f"• <b>Held-out Test (Title + Desc):</b> {tm['test_accuracy_title_plus_desc']*100:.2f}% row accuracy "
        f"({tm['test_family_accuracy_title_plus_desc']*100:.2f}% family-level), Macro F1 = {tm['test_macro_f1_title_plus_desc']:.4f}<br/>"
        f"• <b>Held-out Test (Title Only):</b> {tm['test_accuracy_title_only']*100:.2f}% row accuracy "
        f"({tm['test_family_accuracy_title_only']*100:.2f}% family-level), Macro F1 = {tm['test_macro_f1_title_only']:.4f}<br/>"
        f"• <b>Median CPU Inference Latency:</b> {meta['latency_ms']['single_title_only_ms']:.2f} ms (title-only) / "
        f"{meta['latency_ms']['single_title_plus_desc_ms']:.2f} ms (title+description)<br/>"
        f"• <b>Offline Artifact Size:</b> {meta['pipeline_joblib_size_kb']} KB joblib wrapper + {meta['encoder_size_mb']} MB local encoder directory.",
        body_s,
    ))
    story.append(Image(str(FIGURES_DIR / "final_confusion_matrix.png"), width=182 * mm, height=75 * mm))
    story.append(Spacer(1, 5))
    story.append(Image(str(FIGURES_DIR / "per_category_performance.png"), width=174 * mm, height=78 * mm))

    story.append(Paragraph("5. Platform Delivery &amp; Limitations", h2_s))
    story.append(Paragraph(
        "• <b>Full-Stack Platform:</b> FastAPI backend (12+ REST endpoints, Pydantic validation, CSV batch limit, SQLite prediction history) "
        "integrated with Next.js 15 / React 19 / TypeScript / Tailwind CSS v4 frontend across 8 functional pages (Overview, AI Classifier, "
        "Product Catalog, Batch Classification, Retail Analytics, Model Performance, Prediction History, Documentation).<br/>"
        "• <b>Confidence &amp; Safety:</b> Predicted scores are uncalibrated probability estimates. Predictions below the configurable threshold "
        "(default 45%), single-word titles, or narrow top-2 margins (&lt;8%) trigger manual-review warnings.<br/>"
        "• <b>Verification:</b> Automated pytest suite verifies dataset integrity, zero split leakage, reload parity, regression cases, and API endpoints; "
        "frontend passes TypeScript typecheck, ESLint, and production build.",
        body_s,
    ))

    doc.build(story)
    return out_pdf


def main() -> None:
    quality = json.loads((METRICS_DIR / "data_quality_report.json").read_text(encoding="utf-8"))
    splits = json.loads((METRICS_DIR / "split_summary.json").read_text(encoding="utf-8"))
    baseline = json.loads((METRICS_DIR / "baseline_results.json").read_text(encoding="utf-8"))
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    results_df = pd.read_csv(MODELS_DIR / "results.csv")

    pc = quality["product_catalog"]
    rv = quality["product_reviews"]
    ec = quality["ecommerce_tests"]
    sm = meta["selected_metrics"]
    tm = meta["final_test_metrics"]
    c82 = meta["criterion_82_status"]

    # 1. docs/data_quality_report.md
    dq_md = f"""# Data Quality Report

## 1. Product Catalog (`aiml_shopmart_products.csv`)
- **Shape:** {pc['rows']:,} rows × {pc['columns']} columns (`{', '.join(pc['column_names'])}`)
- **Categories:** {pc['num_categories']} (11 categories × {pc['majority_class_count']} records; `{pc['minority_class_name']}` × {pc['minority_class_count']} records)
- **Missing values / exact duplicates:** 0 / 0
- **Cardinality:** {pc['unique_product_ids']:,} unique IDs · {pc['unique_titles_raw']} unique titles ({pc['unique_base_titles']} base families × 7 variants) · {pc['unique_descriptions_raw']} unique descriptions (10/category)
- **Label consistency:** 0 descriptions with >1 category; 0 titles with >1 description; 0 base-title conflicts
- **Text length stats (words):** Title mean {pc['title_word_count_stats']['mean']} ({pc['title_word_count_stats']['min']}–{pc['title_word_count_stats']['max']}); Description mean {pc['description_word_count_stats']['mean']} ({pc['description_word_count_stats']['min']}–{pc['description_word_count_stats']['max']})
- **Price (INR, catalog analytics only):** min {pc['price_inr_stats_catalog_only']['min']:,.0f}, median {pc['price_inr_stats_catalog_only']['median']:,.0f}, mean {pc['price_inr_stats_catalog_only']['mean']:,.2f}, max {pc['price_inr_stats_catalog_only']['max']:,.0f}
- **Minor text anomalies:** Non-ASCII `×` in whiteboard title (normalized to `x`); likely typo `Stapless Stapler 20-Sheet`.

## 2. Product Reviews (`aiml_product_reviews.csv` — Independent Analytics Only)
- **Shape:** {rv['rows']:,} rows × {rv['columns']} columns · {rv['unique_product_ids']} distinct `product_id`s
- **Sentiments:** {rv['sentiment_counts']}
- **Only {rv['unique_review_texts']} unique review texts** across {rv['rows']} rows
- **Non-merge rationale:** 0 exact `product_id` overlap (`PROD-0195` vs `PROD-00001`), divergent category taxonomy (`Auto`, `Clothing`, `Furniture`, `Grocery` not in catalog), {rv['rating_vs_sentiment_anomalies']['rating_4_or_5_not_positive']} rows rated 4–5 labeled non-positive, and {rv['review_length_char_mismatch_count']} rows where `review_length_chars != len(review_text)`.

## 3. E-Commerce Tests (`aiml_ecommerce_tests.json` — Excluded from Classifier Eval)
- **Count:** {ec['num_test_cases']} JSON test cases
- **Target:** 100% `purchase_prediction` using behavioral fields (`{', '.join(ec['input_fields'])}`)
- **Label distribution:** `{ec['expected_label_distribution']}`
"""
    (DOCS_DIR / "data_quality_report.md").write_text(dq_md, encoding="utf-8")

    # 2. docs/model_evaluation.md
    table_lines = [
        "| Mode | Model | Group CV | Val Acc | Val Fam Acc | Val Macro F1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, r in results_df.sort_values(["mode", "val_accuracy"], ascending=[True, False]).iterrows():
        table_lines.append(
            f"| `{r['mode']}` | {r['model_name']} | {r['cv_mean_accuracy']*100:.2f}% | "
            f"{r['val_accuracy']*100:.2f}% | {r['val_family_accuracy']*100:.2f}% | {r['val_macro_f1']:.4f} |"
        )
    me_md = f"""# Model Evaluation Report

## Protocol
- **Split:** Stratified group-aware 60/20/20 by `family_id` (seed=42): 72 train / 24 val / 24 untouched test families (0 overlap verified).
- **Selection:** Hyperparameters tuned using 6-fold `StratifiedGroupKFold` strictly on training families. Test set evaluated ONCE after model selection.

## Week 1 Baseline vs Candidate Models
- **Majority-class baseline (val):** {baseline['majority_class_baseline']['val_accuracy']*100:.2f}% (`{baseline['majority_class_baseline']['majority_class']}`)
- **Week 1 LR baseline (title-only):** {baseline['title_only']['val_accuracy']*100:.2f}% val (Macro F1 {baseline['title_only']['val_macro_f1']:.4f})
- **Week 1 LR baseline (title+desc):** {baseline['title_plus_description']['val_accuracy']*100:.2f}% val (Macro F1 {baseline['title_plus_description']['val_macro_f1']:.4f})

{chr(10).join(table_lines)}

## Selected Production Model
- **Model:** {meta['model_name']} (`{meta['model_id']}`)
- **Validation (Title + Desc):** **{sm['val_accuracy_title_plus_desc']*100:.2f}%** (fam {sm['val_family_accuracy_title_plus_desc']*100:.2f}%, Macro F1 {sm['val_macro_f1_title_plus_desc']:.4f}) — ≥82% Target: **{'MET' if c82['title_plus_desc_val_meets'] else 'NOT MET'}**
- **Validation (Title Only):** **{sm['val_accuracy_title_only']*100:.2f}%** (fam {sm['val_family_accuracy_title_only']*100:.2f}%, Macro F1 {sm['val_macro_f1_title_only']:.4f}) — ≥82% Target: **{'MET' if c82['title_only_val_meets'] else 'NOT MET'}**
- **Held-out Test (Title + Desc):** **{tm['test_accuracy_title_plus_desc']*100:.2f}%** (fam {tm['test_family_accuracy_title_plus_desc']*100:.2f}%, Macro F1 {tm['test_macro_f1_title_plus_desc']:.4f})
- **Held-out Test (Title Only):** **{tm['test_accuracy_title_only']*100:.2f}%** (fam {tm['test_family_accuracy_title_only']*100:.2f}%, Macro F1 {tm['test_macro_f1_title_only']:.4f})
- **Median CPU Latency:** {meta['latency_ms']['single_title_only_ms']:.2f} ms (title-only), {meta['latency_ms']['single_title_plus_desc_ms']:.2f} ms (title+desc)

## Key Figures
- `outputs/figures/baseline_confusion_matrix.png`
- `outputs/figures/final_confusion_matrix.png`
- `outputs/figures/final_test_confusion_matrix.png`
- `outputs/figures/model_comparison.png`
- `outputs/figures/per_category_performance.png`
"""
    (DOCS_DIR / "model_evaluation.md").write_text(me_md, encoding="utf-8")

    # 3. docs/acceptance_criteria_checklist.md
    ac_md = f"""# Acceptance Criteria Checklist

| # | Criterion | Measured Evidence | Status |
|---:|---|---|---|
| 1 | Validation accuracy >= 82% | Val Title+Desc: **{sm['val_accuracy_title_plus_desc']*100:.2f}%**; Val Title-Only: **{sm['val_accuracy_title_only']*100:.2f}%**; Test Title+Desc: **{tm['test_accuracy_title_plus_desc']*100:.2f}%**; Test Title-Only: **{tm['test_accuracy_title_only']*100:.2f}%** | **{'MET' if (c82['title_plus_desc_val_meets'] and c82['title_only_val_meets']) else ('MET (Title+Desc)' if c82['title_plus_desc_val_meets'] else 'NOT MET')}** |
| 2 | Web UI accepts a product title and returns category and confidence | `frontend/src/app/classifier/page.tsx` + `POST /predict` tested | **MET** |
| 3 | Trained model is saved and loadable | `models/production_pipeline.joblib` + local encoder verified with reload parity test | **MET** |
| 4 | A confusion matrix is provided | `outputs/figures/baseline_confusion_matrix.png`, `outputs/figures/final_confusion_matrix.png`, interactive UI `/model` | **MET** |
"""
    (DOCS_DIR / "acceptance_criteria_checklist.md").write_text(ac_md, encoding="utf-8")

    # 4. docs/final_project_report.md
    fpr_md = f"""# ShopSmart Retail — Final Project Report

See also the formatted PDF version: `SUBMISSION_READY/05_Final_Submission/ShopSmart_Final_Project_Report.pdf`.

- **Client:** ShopSmart Retail (Delhi, India)
- **Dataset:** 5,000 products, 12 categories, 120 product families (seed=42, 60/20/20 group-aware split, zero leakage verified)
- **Week 1 Baseline:** TF-IDF + Logistic Regression — {baseline['title_only']['val_accuracy']*100:.2f}% (title-only), {baseline['title_plus_description']['val_accuracy']*100:.2f}% (title+desc)
- **Production Model:** {meta['model_name']} (`{meta['model_id']}`)
  - Validation: **{sm['val_accuracy_title_plus_desc']*100:.2f}%** (title+desc) / **{sm['val_accuracy_title_only']*100:.2f}%** (title-only)
  - Held-out Test: **{tm['test_accuracy_title_plus_desc']*100:.2f}%** (title+desc) / **{tm['test_accuracy_title_only']*100:.2f}%** (title-only)
- **Why semantic embeddings beat lexical TF-IDF:** With only 72 training families across 12 categories and zero overlap across splits, unseen product titles frequently share no exact tokens with training examples. Frozen pretrained semantic embeddings capture world knowledge of product nouns and concepts, dramatically boosting unseen-family generalization without leaking data or overfitting.
- **Full-Stack Delivery:** FastAPI backend + Next.js 15 frontend with 8 functional pages, batch CSV classification, SQLite prediction history, and automated pytest + TypeScript + ESLint verification.
"""
    (DOCS_DIR / "final_project_report.md").write_text(fpr_md, encoding="utf-8")

    # 5. Populate SUBMISSION_READY/02..05 (Week 1 stays untouched!)
    w2 = SUBMISSION_DIR / "02_Week_2_Milestone"
    w3 = SUBMISSION_DIR / "03_Week_3_Milestone"
    w4 = SUBMISSION_DIR / "04_Week_4_Milestone"
    fin = SUBMISSION_DIR / "05_Final_Submission"
    for d in (w2, w3, w4, fin):
        d.mkdir(parents=True, exist_ok=True)

    provisional_note = (
        "> **PROVISIONAL PACKAGE:** Detailed official portal instructions for this week "
        "have not yet been supplied. Artifacts below are prepared strictly from verified project outputs.\n\n"
    )
    (w2 / "Week_2_Provisional_Summary.md").write_text(provisional_note + me_md, encoding="utf-8")
    shutil.copy2(MODELS_DIR / "results.csv", w2 / "results.csv")
    shutil.copy2(MODELS_DIR / "model_card.md", w2 / "model_card.md")
    shutil.copy2(FIGURES_DIR / "model_comparison.png", w2 / "model_comparison.png")
    shutil.copy2(FIGURES_DIR / "final_confusion_matrix.png", w2 / "final_confusion_matrix.png")

    (w3 / "Week_3_Provisional_Summary.md").write_text(
        provisional_note
        + "# Week 3 — Full-Stack API & Web UI Integration\n\n"
        + "- FastAPI backend: `backend/app.py` (12+ endpoints, Pydantic schemas, CSV batch upload, SQLite history)\n"
        + "- Next.js 15 frontend: `frontend/src/app/` (8 functional pages connected via same-origin `/api/*` proxy)\n"
        + "- Verification: automated pytest API tests, TypeScript check, ESLint check, and production build.\n",
        encoding="utf-8",
    )
    shutil.copy2(DOCS_DIR / "api_documentation.md", w3 / "api_documentation.md")
    shutil.copy2(DOCS_DIR / "system_architecture.md", w3 / "system_architecture.md")

    (w4 / "Week_4_Provisional_Summary.md").write_text(
        provisional_note
        + "# Week 4 — Testing, Documentation & Final Readiness\n\n"
        + "- Automated regression & reload parity suite (`tests/`)\n"
        + "- Windows launch scripts (`scripts/*.bat`)\n"
        + "- Viva prep, demo script, user guide, and final PDF report prepared.\n",
        encoding="utf-8",
    )
    shutil.copy2(DOCS_DIR / "acceptance_criteria_checklist.md", w4 / "acceptance_criteria_checklist.md")
    shutil.copy2(DOCS_DIR / "user_guide.md", w4 / "user_guide.md")
    shutil.copy2(DOCS_DIR / "demo_script.md", w4 / "demo_script.md")

    final_pdf = _build_final_pdf(
        quality, splits, baseline, meta, results_df, fin / "ShopSmart_Final_Project_Report.pdf"
    )
    for src_file in (
        MODELS_DIR / "model_card.md",
        MODELS_DIR / "model_metadata.json",
        MODELS_DIR / "results.csv",
        FIGURES_DIR / "final_confusion_matrix.png",
        FIGURES_DIR / "final_test_confusion_matrix.png",
        FIGURES_DIR / "model_comparison.png",
        FIGURES_DIR / "per_category_performance.png",
        DOCS_DIR / "acceptance_criteria_checklist.md",
        DOCS_DIR / "api_documentation.md",
    ):
        shutil.copy2(src_file, fin / src_file.name)

    print("=== FINAL DOCS & SUBMISSION PACKAGES COMPLETE ===")
    print(f"Final PDF: {final_pdf} ({final_pdf.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
