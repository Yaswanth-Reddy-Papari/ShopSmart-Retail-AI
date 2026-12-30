# ShopSmart Retail AI — Product Classification & Catalog Intelligence Platform

An end-to-end, reproducible AI/ML e-commerce product classification and catalog intelligence system built for **ShopSmart Retail** (Delhi, India) as part of a four-week CYNARIS AI/ML internship project. The platform classifies products into **12 retail categories** from product titles and optional descriptions using a leakage-free product-family evaluation protocol, a FastAPI inference backend (with an optional Flask adapter), SQLite prediction history, and a multi-theme Next.js 15 dark smoked-glass web application.

![Python](https://img.shields.io/badge/Python-3.10.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcpu-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-4.48.3-FFD21E?logo=huggingface&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115.14-009688?logo=fastapi&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1.3_(optional)-000000?logo=flask&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-15.1.6-000000?logo=nextdotjs&logoColor=white)
![React](https://img.shields.io/badge/React-19.0.0-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-5.7.3-3178C6?logo=typescript&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-4.0-06B6D4?logo=tailwindcss&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Prediction_History-003B57?logo=sqlite&logoColor=white)

## Project Demonstration

[Watch the Complete Project Demo](https://drive.google.com/file/d/1gm3w7k89ehG_ANjla2kP1uP7aV0AOI4X/view?usp=drive_link)

*`ShopSmart_Retail_AI_Platform_Demo.mp4` is a recording of the working **local** application running end to end (FastAPI backend + Next.js frontend). It is not a live hosted cloud website.*

![ShopSmart Retail Model Comparison](outputs/figures/model_comparison.png)

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Business Problem](#business-problem)
3. [Project Objectives](#project-objectives)
4. [Core Application Features](#core-application-features)
5. [Technology Stack](#technology-stack)
6. [Complete System Architecture](#complete-system-architecture)
7. [Dataset Overview](#dataset-overview)
8. [Data Cleaning and Leakage Prevention](#data-cleaning-and-leakage-prevention)
9. [Machine Learning Pipeline](#machine-learning-pipeline)
10. [Baseline and Improved Models](#baseline-and-improved-models)
11. [Model Selection Rationale](#model-selection-rationale)
12. [Final Evaluation Results](#final-evaluation-results)
13. [Confusion Matrix Explanation](#confusion-matrix-explanation)
14. [AI Classifier Prediction Workflow](#ai-classifier-prediction-workflow)
15. [Frontend Application and Theme System](#frontend-application-and-theme-system)
16. [API Documentation](#api-documentation)
17. [Repository Structure](#repository-structure)
18. [Installation and Dependency Setup](#installation-and-dependency-setup)
19. [Model Artifact Preparation](#model-artifact-preparation)
20. [Local Execution Guide](#local-execution-guide)
21. [Example Predictions](#example-predictions)
22. [Automated Testing and Visual QA](#automated-testing-and-visual-qa)
23. [Internship Milestones and Deliverables](#internship-milestones-and-deliverables)
24. [Limitations and Security Considerations](#limitations-and-security-considerations)
25. [Future Improvements](#future-improvements)
26. [Author and Acknowledgements](#author-and-acknowledgements)

---

## Project Overview

ShopSmart Retail AI combines rigorous, leakage-free NLP modeling with an interactive retail catalog intelligence workspace:

- **Primary model:** `shopsmart-bge-small-hybrid-v1` — frozen `BAAI/bge-small-en-v1.5` semantic embeddings fused with an L2-regularized Logistic Regression head and temperature-scaled category-name prototypes.
- **Dual input modes:** Genuine support for **title-only** and **title + description** classification from a single saved pipeline artifact (`models/production_pipeline.joblib`, `113.5 KB`).
- **Leakage-free evaluation:** Fixed seed-42 stratified 60/20/20 split by product family across 120 product families (`3,010` train / `994` val / `996` test) with verified zero overlap on family ID, normalized title, base title, description, and product ID.
- **Full-stack local application:** FastAPI REST backend (`port 8000`), optional Flask parity adapter (`port 5000`), SQLite prediction history, and an 8-route Next.js 15 frontend (`port 3000`) with 5 selectable dark smoked-glass themes.

---

## Business Problem

Growing e-commerce catalogs receive continuous SKU submissions across sellers and product variants (*Base*, *Pro*, *Plus*, *Lite*, *Combo Pack*, *Bundle*, *Value Edition*). Manual categorization is slow, inconsistent, and error-prone—especially when seller listings omit descriptions. ShopSmart Retail needed a lightweight, reproducible, locally runnable classifier capable of assigning products to **12 official retail categories** while surfacing confidence estimates so uncertain items can be routed for human review.

---

## Project Objectives

Derived from the official client brief ([docs/project_brief.md](docs/project_brief.md)) and mandatory acceptance criteria:

1. **Validation Accuracy >= 82%:** Achieve at least 82% validation accuracy under a leakage-free evaluation protocol. *(Met for **Title + Description** at `84.91%`; transparently reported as **`73.44%`** for **Title Only**.)*
2. **Web UI for Single Predictions:** Accept a product title (plus optional description) and return the predicted category and confidence estimate.
3. **Saved & Loadable Model:** Persist the trained preprocessing/classification pipeline with class mappings and verify fresh-process reload parity.
4. **Confusion Matrix:** Provide clear 12-class confusion matrices and per-category evaluation metrics.
5. **Engineering Guardrails:** Keep supplementary reviews unmerged, exclude misaligned purchase-prediction JSON cases from category accuracy, avoid exposing confidential client datasets, and preserve honest metrics without inflating results via random row splits.

---

## Core Application Features

- **AI Product Classifier:** Live single-character catalog autocomplete (via `/api/catalog`, debounced with stale-request cancellation), optional description input, configurable manual-review confidence threshold (default `45%`), top-3 alternative category probability bars, server latency readout, and `FoldSend` async button feedback.
- **Catalog Overview (`ContextMeter`):** Expandable 48-segment circular KPI meter displaying `5,000` products, `12` categories, `84.91%` validation accuracy (T+D) with `73.44%` title-only note, and `Zero Overlap` leakage verification.
- **Batch Classification:** Drag-and-drop UTF-8 CSV upload (max `2 MB` / `500` rows), downloadable CSV template, summary counts, flagged-review totals, and CSV export.
- **Product Catalog Browser:** Paginated search, category filter, and split filter (`train` / `val` / `test`) across catalog records.
- **Retail Analytics:** Catalog distributions, category average pricing (`INR`, excluded from ML inputs), title variant distribution, and strictly independent reviews analytics (`800` reviews, `8` unique texts).
- **Model Performance Workspace:** Interactive model comparison chart (`Title + Desc` / `Title Only`), detailed benchmark table, per-category F1 chart, interactive 12-class confusion matrix heatmap (`Val T+D`, `Val Title`, `Prev Test T+D`), and misclassified-family error analysis.
- **Prediction History:** SQLite-backed audit log displaying local browser timezone + UTC reference timestamps, input mode, confidence estimate, review flags, refresh, and confirmation-guarded clear action.
- **Technical Documentation:** Collapsible system architecture, FastAPI endpoint reference, model bundle notes, and dataset limitations.

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| **ML / NLP** | Python `3.10.11`, PyTorch `2.5.1+cpu`, Hugging Face Transformers `4.48.3`, `huggingface_hub 0.36.2`, `safetensors 0.8.0`, scikit-learn `1.5.2`, NumPy `1.26.4`, pandas `2.2.3`, SciPy `1.14.1`, joblib `1.4.2` |
| **Backend API** | FastAPI `0.115.14`, Uvicorn `0.32.1`, Pydantic `2.9.2`, `python-multipart 0.0.32`, Flask `3.1.3` (optional parity adapter) |
| **Persistence** | SQLite (`data/prediction_history.sqlite3` — local, ignored by Git) |
| **Frontend** | Next.js `15.1.6` (App Router), React `19.0.0`, TypeScript `5.7.3`, Tailwind CSS `4.0`, Motion `15.0.3`, Recharts `2.15.0`, Lucide Icons `0.468.0`, HugeIcons, `vgpu 0.7.1` (WebGPU `AeroShards`) |
| **QA & Tooling** | pytest `8.3.5`, ESLint `9.18.0`, Playwright `1.66.1` (Chromium visual QA), Matplotlib `3.9.4`, Seaborn `0.13.2`, ReportLab `4.2.5` |

---

## Complete System Architecture

### Full System Architecture

```mermaid
flowchart LR
    U["User Browser"] --> NX["Next.js 15 Frontend (App Router)"]
    NX --> UI["TypeScript + Tailwind v4 + 5 Dark Themes + UI Layer"]
    UI --> PX["Next.js /api/* Rewrite Proxy"]
    PX --> FA["FastAPI Backend (port 8000)"]
    FL["Optional Flask Adapter (port 5000)"] -.-> MS
    FA --> MS["Shared ProductionModelService Singleton"]
    MS --> JB["models/production_pipeline.joblib (113.5 KB)"]
    JB --> BGE["BAAI/bge-small-en-v1.5 Encoder (local safetensors)"]
    BGE --> LR["L2 Logistic Regression Head"]
    BGE --> PR["Category-Name Semantic Prototypes"]
    LR --> OUT["Predicted Category + Uncalibrated Confidence + Top 3"]
    PR --> OUT
    OUT --> MR["Manual-Review Flag (default < 45%)"]
    MR --> DB[("SQLite Prediction History")]
    MR --> NX
    FA --> CAT["Cleaned Catalog Data (products_clean.csv, excluded from Git)"]
    FA --> REV["Independent Reviews CSV (800 rows, never merged)"]
```

### Data Preparation & ML Training Pipeline

```mermaid
flowchart TD
    RAW["Client Product Catalog (5,000 rows, excluded from Git)"] --> CLN["Schema Validation, Unicode & Whitespace Cleaning"]
    CLN --> FAM["Product-Family Grouping (120 families x 7 variants)"]
    FAM --> SPL["Stratified Group-Aware 60/20/20 Split (seed 42)"]
    SPL --> TR["Train Set: 3,010 rows / 72 families"]
    SPL --> VA["Validation Set: 994 rows / 24 families"]
    SPL --> TE["Held-Out Test Set: 996 rows / 24 families (Previously Exposed)"]
    TR --> CV["Train-Only StratifiedGroupKFold Preprocessing & Tuning"]
    CV --> EXP["Baselines, NB, N-grams, Class Weights, MiniLM, Supervised DistilBERT, BGE Hybrid"]
    EXP --> CMP["Validation Set Comparison & Selection"]
    VA --> CMP
    CMP --> SEL["Selected: shopsmart-bge-small-hybrid-v1"]
    SEL --> ART["Saved Artifact: models/production_pipeline.joblib + metadata"]
    TE -. "Separate evaluation branch (already exposed; NOT for further tuning)" .-> LOG["Recorded Test Log: 68.07% T+D / 66.87% TO"]
```

### Runtime Prediction Workflow

```mermaid
flowchart LR
    IN["Product Title (required) + Description (optional)"] --> VAL["Pydantic / Text Validation"]
    VAL --> MODE{"Description provided?"}
    MODE -- "Yes" --> TD["title_plus_description Mode"]
    MODE -- "No" --> TO["title_only Mode"]
    TD --> EMB["BGE-Small-EN-v1.5 CLS Embeddings (L2-normalized)"]
    TO --> EMB
    EMB --> HYB["Hybrid Fusion: alpha * P(LR) + (1 - alpha) * Softmax(cos / T)"]
    HYB --> RES["Predicted Category + Confidence Estimate + Top 3 Alternatives"]
    RES --> CHK{"Below threshold, single-word, or margin < 0.08?"}
    CHK -- "Yes" --> FLAG["manual_review_recommended = true"]
    CHK -- "No" --> OK["manual_review_recommended = false"]
    FLAG --> UI["Frontend Result Panel + SQLite History"]
    OK --> UI
```

---

## Dataset Overview

All dataset files are **private client assets excluded from Git** (`.gitignore`). Summary counts verified independently from [outputs/metrics/split_summary.json](outputs/metrics/split_summary.json) and [outputs/metrics/data_quality_report.json](outputs/metrics/data_quality_report.json):

| Dataset | Rows | Structure / Key Findings | Usage Policy |
| --- | ---: | --- | --- |
| `aiml_shopmart_products.csv` | `5,000` | `5` columns (`product_id`, `product_title`, `description`, `category`, `price_inr`), `12` categories, `5,000` unique IDs, `840` unique titles, `120` unique descriptions (`120` families), `0` missing values, `0` exact duplicate rows. `11` categories have `420` rows (`8.40%`); `Pet Supplies` has `380` rows (`7.60%`, `1.11:1` ratio). | **Primary classifier source.** Only `product_title` and `description` are predictive inputs. |
| `aiml_product_reviews.csv` | `800` | `11` columns, `200` distinct product IDs, only `8` unique review texts (`483` positive / `151` neutral / `166` negative). Incompatible ID format (`PROD-0195` vs `PROD-00001`) and divergent category taxonomy. | **Independent supplementary analytics only.** Never merged into catalog or training data. |
| `aiml_ecommerce_tests.json` | `50` | All `50` test cases target binary `purchase_prediction` using behavioral session fields. | **Excluded from category classification evaluation.** |

![Category Distribution](outputs/figures/category_distribution.png)

---

## Data Cleaning and Leakage Prevention

Each product family in the catalog appears across 7 title variants (*Base*, *Pro*, *Plus*, *Lite*, *Combo Pack*, *Bundle*, *Value Edition*) sharing identical descriptions. A naive random row split would place near-duplicate variants into both training and validation sets, severely inflating accuracy through memorization.

To enforce honest generalization:
- **Deterministic cleaning:** Unicode/whitespace normalization, schema validation, and explicit exclusion of `product_id`, `category`, and `price_inr` from all model inputs.
- **Product-family grouping:** Grouped equivalent variants under `family_id` (`120` families total).
- **Stratified group-aware split (`seed=42`):**
  - **Train:** `3,010` rows / `72` families (`6` families per category; `504` unique titles)
  - **Validation:** `994` rows / `24` families (`2` families per category; `168` unique titles)
  - **Held-out Test:** `996` rows / `24` families (`2` families per category; `168` unique titles)
- **Zero-overlap verification (all `0` across every split pair):** `family_id`, `title_norm`, `base_title_norm`, `description_norm`, and `product_id`.
- **Train-only fitting:** All vectorizers, cross-validation (`StratifiedGroupKFold`), Logistic Regression heads, and fusion hyperparameters were fitted exclusively on training partitions.

---

## Machine Learning Pipeline

The selected production model (`shopsmart-bge-small-hybrid-v1`, implemented in [src/semantic_model.py](src/semantic_model.py)) blends two complementary signals over frozen L2-normalized CLS embeddings from `BAAI/bge-small-en-v1.5`:

$$P_{\text{hybrid}}(y \mid x) = \alpha \cdot P_{\text{LR}}(y \mid e(x)) + (1 - \alpha) \cdot \operatorname{softmax}\!\left(\frac{e(x)^\top e(c_y)}{\tau}\right)$$

Where:
- $e(x)$ is the normalized embedding of the input text (`title_only` or `title_plus_description`),
- $e(c_y)$ is the normalized prototype embedding for `"E-commerce product category: {label}"`,
- Selected parameters (tuned via train-only `StratifiedGroupKFold` CV):
  - **Title Only:** `C = 2.0`, `alpha = 0.25`, `temperature = 0.08`
  - **Title + Description:** `C = 2.0`, `alpha = 0.40`, `temperature = 0.04`

Confidence scores are **uncalibrated probability estimates**, not accuracy guarantees.

---

## Baseline and Improved Models

All metrics verified directly from [models/results.csv](models/results.csv), [outputs/metrics/baseline_results.json](outputs/metrics/baseline_results.json), [outputs/metrics/project_audit_step1.json](outputs/metrics/project_audit_step1.json), [outputs/metrics/distilbert_supervised_results.json](outputs/metrics/distilbert_supervised_results.json), and [outputs/metrics/week3_ngram_imbalance_summary.json](outputs/metrics/week3_ngram_imbalance_summary.json).

### Title + Description Mode

| Model | Family | CV Mean Acc | Val Acc | Val Macro F1 | Val Family Acc |
| --- | --- | ---: | ---: | ---: | ---: |
| **BGE-Small-EN-v1.5 Hybrid (Selected)** | HybridSemantic | **77.18%** | **84.91%** | **0.8377** | **83.33%** |
| BGE-Small-EN-v1.5 (Zero-Shot Prototype) | ZeroShotSemantic | 67.86% | 80.08% | 0.8085 | 79.17% |
| MiniLM-L6-v2 Embeddings + LR | PretrainedSemantic+LR | 62.50% | 73.94% | 0.7342 | 75.00% |
| BGE-Small-EN-v1.5 Embeddings + LR | PretrainedSemantic+LR | 65.08% | 65.09% | 0.6329 | 66.67% |
| DistilBERT Supervised FT (`distilbert-base-uncased`) | Supervised Transformer | — *(internal dev early stop)* | 62.07% | 0.5863 | 62.50% |
| LogisticRegression (Word+Char) | Lexical | 39.21% | 50.10% | 0.4639 | 50.00% |
| LogisticRegression (Word 1-2, `C=2.0`) | Lexical | 37.44% | 48.79% | 0.4884 | 50.00% |
| LogisticRegression (Char 3-5) | Lexical | 38.59% | 46.48% | 0.4264 | 45.83% |
| MultinomialNB (Word+Char) | Lexical | 40.22% | 45.77% | 0.4797 | 45.83% |
| ComplementNB (Word 1-2) | Lexical | 37.64% | 41.65% | 0.3996 | 41.67% |
| MultinomialNB (Word 1-2) | Lexical | 40.04% | 38.53% | 0.4126 | 37.50% |
| ComplementNB (Word+Char) | Lexical | 41.59% | 38.03% | 0.3583 | 37.50% |
| DistilBERT-MNLI (Zero-Shot NLI) | ZeroShotNLI | — | 25.35% | 0.1889 | 25.00% |

### Title Only Mode

| Model | Family | CV Mean Acc | Val Acc | Val Macro F1 | Val Family Acc |
| --- | --- | ---: | ---: | ---: | ---: |
| **BGE-Small-EN-v1.5 Hybrid (Selected)** | HybridSemantic | **71.43%** | **73.44%** | **0.7181** | **79.17%** |
| BGE-Small-EN-v1.5 Embeddings + LR | PretrainedSemantic+LR | 64.09% | 72.23% | 0.6868 | 70.83% |
| BGE-Small-EN-v1.5 (Zero-Shot Prototype) | ZeroShotSemantic | 62.70% | 71.63% | 0.7170 | 75.00% |
| MiniLM-L6-v2 Embeddings + LR | PretrainedSemantic+LR | 49.60% | 71.03% | 0.6865 | 75.00% |
| DistilBERT Supervised FT (`distilbert-base-uncased`) | Supervised Transformer | — *(internal dev early stop)* | 69.32% | 0.6745 | 70.83% |
| LogisticRegression (Word+Char) | Lexical | 21.90% | 41.55% | 0.4278 | 41.67% |
| MultinomialNB (Word+Char) | Lexical | 21.70% | 40.95% | 0.4219 | 41.67% |
| DistilBERT-MNLI (Zero-Shot NLI) | ZeroShotNLI | — | 38.03% | 0.3124 | 37.50% |
| ComplementNB (Word+Char) | Lexical | 19.29% | 37.32% | 0.3792 | 37.50% |
| LogisticRegression (Word 1-2, tuned `C=10.0`) | Lexical | 24.31% | 34.31% | 0.3591 | 33.33% |
| MultinomialNB (Word 1-2) | Lexical | 25.51% | 34.31% | 0.3365 | 33.33% |
| **Week 1 Baseline LR (Word 1-2, fixed `C=1.0`)** | **Lexical Baseline** | — | **33.70%** | **0.3510** | **33.33%** |
| ComplementNB (Word 1-2) | Lexical | 26.72% | 33.10% | 0.3278 | 33.33% |
| LogisticRegression (Char 3-5) | Lexical | 21.30% | 31.59% | 0.3194 | 33.33% |

**Week 1 Baseline Reconciliation (`33.70%` vs `34.31%`):** Per [outputs/metrics/project_audit_step1.json](outputs/metrics/project_audit_step1.json), `33.70%` (`335/994`, Macro F1 `0.3510`) is the exact approved Week 1 title-only baseline using fixed regularization `C=1.0`. The `34.31%` (`341/994`, Macro F1 `0.3591`) figure comes from the later `GridSearchCV` run that selected `C=10.0`—a difference of **6 validation rows** (less than one product family). Both numbers are accurate for their respective `C` settings.

**N-gram & Class-Imbalance Findings (Week 3):** Across `balanced` vs `none` class weights ([outputs/metrics/week3_ngram_imbalance_summary.json](outputs/metrics/week3_ngram_imbalance_summary.json)), `balanced` weighting yielded only a marginal average Macro F1 lift (`0.4159` vs `0.4122`) and `Pet Supplies` recall lift (`0.2976` vs `0.2857`), confirming the `1.11:1` imbalance is mild. SMOTE/oversampling was intentionally avoided because repeated product texts already exist and oversampling before splitting would introduce severe leakage.

**Supervised DistilBERT vs Zero-Shot NLI:** `DistilBERT-MNLI` (`typeform/distilbert-base-uncased-mnli`) is a **zero-shot NLI** baseline (`38.03%` TO / `25.35%` T+D). Separately, **supervised 12-class DistilBERT fine-tuning** (`distilbert-base-uncased`, class-weighted loss, `seed=42`, early stopping on an internal train-only grouped dev split) achieved `69.32%` TO (`534.34 s` CPU) and `62.07%` T+D (`211.87 s` CPU)—substantially stronger than zero-shot NLI, yet below the BGE hybrid on both validation and previously exposed test splits (`52.31%` TO / `57.83%` T+D logged).

---

## Model Selection Rationale

`shopsmart-bge-small-hybrid-v1` was selected over lexical baselines, MiniLM, zero-shot NLI, and supervised DistilBERT because:

1. **Generalizes across unseen product families:** Lexical models achieved `100%` training accuracy but collapsed to `31.59%–50.10%` on unseen families due to sparse vocabulary overlap (`72` training families vs `24` unseen validation families).
2. **Highest validation and CV accuracy across both modes:** Beats every candidate in both `Title + Description` (`84.91%` val, `77.18%` CV) and `Title Only` (`73.44%` val, `71.43%` CV).
3. **Stronger domain transfer from category prototypes:** Blending supervised Logistic Regression with category-name prototypes reduces overfitting on only `72` training families—critical when an unseen family introduces novel nouns.
4. **Compact, deterministic CPU inference:** `production_pipeline.joblib` is `113.5 KB` alongside the frozen `127.28 MiB` `bge-small-en-v1.5` encoder; no GPU is required at inference time.
5. **Verified offline reload parity:** Fresh-process reload check ([outputs/metrics/model_reload_verification.txt](outputs/metrics/model_reload_verification.txt)) passed with **`max_abs_diff = 0.00e+00 <= 1.00e-06`**.

---

## Final Evaluation Results

| Metric | Title + Description | Title Only | Target / Note |
| --- | ---: | ---: | --- |
| **Train-only Group CV Mean Accuracy** | `77.18%` | `71.43%` | 6-fold `StratifiedGroupKFold` |
| **Validation Accuracy (`994` rows / `24` families)** | **`84.91%`** | **`73.44%`** | **`>= 82%` met for T+D only** |
| **Validation Macro F1** | **`0.8377`** | **`0.7181`** | Balanced across 12 classes |
| **Validation Weighted F1** | `0.8387` | `0.7141` | Mild `1.11:1` imbalance |
| **Validation Family-Level Accuracy** | `83.33%` | `79.17%` | Across 24 unseen families |
| **Previously Recorded Held-Out Test Acc (`996` rows)** | **`68.07%`** | **`66.87%`** | Exposed in prior eval; NOT used for tuning |
| **Previously Recorded Test Macro F1** | `0.6411` | `0.6133` | Reflects high variance on 24 families |
| **Warm Median Single CPU Latency (`model_metadata.json`)** | `22.17 ms` | `21.17 ms` | Steady-state warm benchmark |
| **Live 10 Unseen API Smoke Tests** | — | — | `10/10` HTTP 200 (9 T+D, 1 TO; smoke test only) |

> **Transparency Statement:** The **>= 82% validation accuracy criterion** is met for **Title + Description (`84.91%`)**, **not** for **Title Only (`73.44%`)**. Previously recorded held-out test accuracy (`68.07%` T+D / `66.87%` TO) is lower than validation accuracy, illustrating generalization variance across only 24 distinct product families per split. The `10/10` unseen API smoke tests are post-development integration checks and do **not** establish 100% generalization accuracy.

![Per-Category Validation Performance](outputs/figures/per_category_performance.png)

---

## Confusion Matrix Explanation

The 12-class validation confusion matrix below ([outputs/figures/final_confusion_matrix.png](outputs/figures/final_confusion_matrix.png)) shows **rows = true category** and **columns = predicted category** on the 24 unseen validation families (`994` rows):

- **Perfect validation families (F1 = `1.000` in T+D):** *Automotive*, *Beauty & Personal Care*, *Books*, *Fashion*, *Grocery & Food*, *Home & Kitchen*, and *Toys & Games*.
- **Primary cross-category confusions in T+D:**
  - *Office Supplies* (F1 `0.250`, support `84`): confused primarily with desk/workspace electronics or stationery-adjacent items.
  - *Electronics* (F1 `0.519`, support `84`): half of unseen electronics families overlapped semantically with desk/office accessories.
  - *Health & Wellness* (F1 `0.667`, support `84`): one unseen family overlapped with *Sports & Outdoors* / *Pet Supplies* wellness cues.
- **Title-Only degradation:** Removing descriptions drops *Office Supplies* recall to `0.000` and *Electronics* F1 to `0.308`, directly illustrating why optional seller descriptions materially improve accuracy.

| Final Validation Confusion Matrix (`T+D`) | Previously Recorded Test Confusion Matrix (`T+D`) |
| :---: | :---: |
| ![Final Validation Confusion Matrix](outputs/figures/final_confusion_matrix.png) | ![Final Test Confusion Matrix](outputs/figures/final_test_confusion_matrix.png) |

---

## AI Classifier Prediction Workflow

1. **Input:** User enters a required `product_title` (assisted by live single-letter catalog autocomplete on `/classifier` when catalog data is loaded) and an optional `description`.
2. **Mode selection:** Automatically runs `title_plus_description` when a non-empty description is provided, otherwise `title_only`.
3. **Validation:** FastAPI validates non-empty alphanumeric text via Pydantic schemas and normalizes whitespace/Unicode.
4. **Scoring & alternatives:** Returns the predicted category, uncalibrated confidence estimate, and ranked top-3 alternative probabilities.
5. **Manual-review flagging:** Sets `manual_review_recommended = true` whenever any of the following hold (implemented in [backend/model_service.py](backend/model_service.py)):
   - Confidence estimate is below `review_threshold` (default `45%`, adjustable via UI slider or `MANUAL_REVIEW_THRESHOLD`).
   - Input is a single-word title with no description.
   - Margin between the #1 and #2 predicted categories is below `0.08`.
6. **Audit logging:** Persists single-item predictions to local SQLite (`data/prediction_history.sqlite3`).

---

## Frontend Application and Theme System

Documented in [docs/frontend_redesign_architecture.md](docs/frontend_redesign_architecture.md), the Next.js 15 App Router UI preserves all **8 routes** with a persistent dark smoked-glass workspace:

| Route | Purpose |
| --- | --- |
| `/` | Overview with expandable 48-segment `ContextMeter`, `Catalog Distribution` ribbon chart, production model status, live prediction confidence `ActivityRibbon`, and `Recent Classifications` |
| `/classifier` | Primary AI classification workspace with live single-letter autocomplete, optional description, threshold slider, `FoldSend` submit button, quick examples, result panel, and top-3 alternative bars |
| `/catalog` | Paginated search, category filter, and split filter over catalog records |
| `/batch` | Drag-and-drop UTF-8 CSV upload (max `2 MB` / `500` rows), template download, results summary, and CSV export |
| `/analytics` | Catalog pricing/variant charts and strictly independent reviews audit (`Sentiment` donut, `Star Rating` bars, repeated templates) |
| `/model` | Interactive model comparison chart, benchmark table, per-category F1 chart, 12-class confusion matrix heatmap, and error analysis table |
| `/history` | Local SQLite audit log with `Recent Activity`, timezone + UTC timestamps, refresh, and confirmation-guarded clear dialog |
| `/docs` | Collapsible architecture summary, REST API reference table, model bundle details, and dataset limitations |

### Key UI Components & Five Themes
- **Interactive components:** `ContextMeter` (`48` circular segments, `defaultOpen={false}`, `duration={360}`, `radius={22}`), `ProductAutocomplete`, `ActivityRibbon` (rolling digits, hairline scrubber, dashed guides), `RibbonBarChart` / `RibbonDonutChart`, `AnimatedList` (staggered `pop` tiles, fade rims, keyboard nav), `FoldSend` (`480ms` fold / `570ms` flight / `1700ms` reset), `MorphingSidebar` (`80px` collapsed capsule ↔ `268px` expanded), and `.glass-table-scroll` (thin themed scrollbars, sticky headers, subtle row entrance).
- **Five persisted dark themes (`localStorage`, pre-hydration anti-flash script, `color-scheme: dark`):**
  1. **Midnight Amethyst** *(Default)* — `#0D0B14` base, `#9280FF` / `#B8AFCC` lavender accents
  2. **Midnight Nitro** — `#0B0B0C` base, `#093E78` deep blue, `#C5F231` lime
  3. **Crimson Forest** — `#06110C` base, `#171717` charcoal, `#C72B2A` / `#A31C1B` crimson
  4. **Amber Royale** — deep mocha base (`#120D09`), `#F4D9A0` champagne gold, `#C8792C` burnt amber
  5. **Velvet Gold** — `#141117` charcoal-plum, `#6B587C` dusty purple, `#F3BF4C` gold
- **Honest fallback disclosures:**
  - **AeroShards (`vgpu` WebGPU):** Adaptive density (`1650` desktop / `1300` laptop / `750` mobile) with cursor-following attraction patch in `AeroShards.jsx`. Automatically falls back to a matching Canvas2D diamond field (`FallbackCanvasShards`) on browsers/headless environments without a WebGPU adapter.
  - **Cursor line trail (`ArcCursorLayer.tsx`):** Implements a lightweight original Canvas2D continuous glowing cursor-line fallback (disabled on touch and reduced motion). It is **not** the official licensed React Bits Pro **Arc Cursor**, which requires `REACTBITS_LICENSE_KEY` and was neither installed nor bypassed.

---

## API Documentation

Interactive OpenAPI / Swagger UI is available locally at `http://127.0.0.1:8000/docs`. All browser requests from Next.js are proxied via same-origin `/api/*` rewrites configured by `BACKEND_API_URL` in [frontend/next.config.ts](frontend/next.config.ts).

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service status, `model_loaded`, `model_id`, category/catalog/review counts, uptime |
| `GET` | `/categories` | Official 12 retail categories with product and family counts |
| `POST` | `/predict` | Classify a single product (`product_title` required, `description` and `review_threshold` optional); logs to SQLite |
| `POST` | `/predict/batch` | Batch classify uploaded UTF-8 `.csv` (`max 2 MB` / `max 500 rows`, requires `product_title` column) |
| `GET` | `/catalog` | Paginated catalog browser (`page`, `page_size`, `category`, `search`, `split`) |
| `GET` | `/analytics/overview` | Catalog stats, split counts, zero-leakage flag, active model summary |
| `GET` | `/analytics/categories` | Per-category pricing, word counts, and variant distributions |
| `GET` | `/analytics/reviews` | Independent reviews analytics and mismatch audit warnings |
| `GET` | `/model/info` | Active model metadata, confidence type, review threshold, and class list |
| `GET` | `/model/metrics` | Baseline results, model comparison table, confusion matrices, error analysis, latency |
| `GET` | `/history` | Fetch persisted SQLite predictions (`limit`, max `200`) |
| `DELETE` | `/history` | Delete all persisted SQLite prediction history records |

### Optional Flask Inference Adapter
[backend/flask_app.py](backend/flask_app.py) exposes `GET /health` and `POST /predict` on port `5000`, reusing the exact same `backend.model_service` singleton with zero duplicated inference logic. Launch locally with:
```bat
venv\Scripts\python.exe -m backend.flask_app
```

### Example Request (`POST /predict`)
```json
{
  "product_title": "USB Type-C Multiport Hub 7-in-1",
  "description": "Aluminum adapter with HDMI 4K output, USB 3.0 ports, and SD card reader",
  "review_threshold": 0.45
}
```

### Response Fields Returned by `POST /predict`
The FastAPI response schema ([backend/schemas.py](backend/schemas.py)) returns:
- `prediction_id` — SQLite row ID created for the request
- `predicted_category` — Top predicted category from the 12 official classes
- `confidence` — Uncalibrated probability estimate (`0.0–1.0`)
- `confidence_type` — `"uncalibrated_probability_estimate"`
- `top_predictions` — Ranked top 3 `{ category, confidence }` objects
- `model_id` / `model_name` — `"shopsmart-bge-small-hybrid-v1"` / `"BGE-Small-EN-v1.5 Hybrid (LR + Label Prototype)"`
- `input_mode_used` — `"title_only"` or `"title_plus_description"`
- `inference_ms` — Server-side inference latency in milliseconds
- `manual_review_recommended` — Boolean flag indicating human review is advised
- `manual_review_threshold` — Threshold evaluated for the request
- `review_reason` — Explanation string when flagged (otherwise `null`)

*(For actual recorded responses on 10 unseen inputs, see [Example Predictions](#example-predictions) below.)*

---

## Repository Structure

```text
ShopSmart_Retail_Client_Project/
├── backend/                  # FastAPI app, optional Flask adapter, schemas, SQLite DB, .env.example
├── data/                     # Excluded from Git: client CSVs/JSON & local prediction_history.sqlite3
├── docs/                     # Project brief, architecture, evaluation, API docs, user guide, viva/demo
├── frontend/                 # Next.js 15 App Router UI, 5 themes, vendor components, Playwright QA scripts
├── models/                   # Lightweight .joblib pipelines, metadata, model card, results.csv (weights ignored)
├── notebooks/                # Executed EDA and Week 1 baseline notebooks
├── outputs/
│   ├── figures/              # Aggregated evaluation & EDA PNG charts (tracked)
│   └── metrics/              # JSON/CSV metrics & verification logs (baseline_predictions.csv ignored)
├── scripts/                  # Windows launch scripts + cross-platform fetch_encoder.py
├── src/                      # Audit, cleaning, splitting, training, eval, fusion & packaging modules
├── tests/                    # Pytest suites (data, zero-leakage splits, model parity, FastAPI, Flask)
├── Dockerfile                # Backend container definition (CPU Torch + pre-fetched BGE encoder)
├── .dockerignore             # Container build exclusion rules
├── requirements.txt          # Full pinned Windows dev/ML environment (148 packages)
├── requirements-deploy.txt   # Lean Linux-safe backend deployment dependencies
└── README.md                 # This file
```

---

## Installation and Dependency Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Yaswanth-Reddy-Papari/ShopSmart-Retail-AI.git
cd ShopSmart-Retail-AI
```

### 2. Python Virtual Environment (Python 3.10.11 recommended)
```bat
python -m venv venv
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install -r requirements.txt
```
*(For Linux / minimal backend-only inference environments, use `requirements-deploy.txt` instead of `requirements.txt`—it configures PyTorch CPU wheels and omits Windows-only `pywinpty` and Jupyter packages.)*

### 3. Frontend Dependencies (Node.js 20+)
```bat
cd frontend
npm ci
copy .env.example .env.local
cd ..
```

---

## Model Artifact Preparation

The repository tracks the lightweight pipeline heads (`models/production_pipeline.joblib`, `113.5 KB`), baseline artifact (`models/baseline_logistic_regression.joblib`, `428.1 KB`), metadata, and tokenizer JSONs. The `127.28 MiB` `model.safetensors` encoder file exceeds GitHub's 100 MiB limit and is **excluded from Git**.

Restore the required frozen encoder (`BAAI/bge-small-en-v1.5`, SHA-256 `ea1d11a3f23d14fe09fc1826fc7944e89c09a634d2217d57a21dd136805ee3e8`) before launching the API:

```bat
venv\Scripts\python.exe scripts\fetch_encoder.py
```

### Runtime File Requirements (Fresh Clone Disclosure)

| Runtime Feature | Required Excluded File(s) | Behavior If Missing |
| --- | --- | --- |
| `POST /predict`, `POST /predict/batch`, `GET /health`, `GET /model/*` | `models/encoders/bge-small-en-v1.5/model.safetensors` | Restored cleanly by `scripts/fetch_encoder.py`. **Works without private client CSVs.** |
| `GET /catalog`, `GET /analytics/categories`, Overview chart, Classifier autocomplete | `data/processed/products_clean.csv` (private) | Returns HTTP `503` (not included in GitHub). Requires separately authorized client data. |
| `GET /analytics/reviews` | `data/raw/aiml_product_reviews.csv` (private) | Returns HTTP `503` (not included in GitHub). Requires separately authorized client data. |
| `GET /history`, `DELETE /history` | `data/prediction_history.sqlite3` | Auto-created empty on API startup. |

*Because private client datasets are intentionally excluded from GitHub, a full clone reproduces prediction, batch classification, model metrics, and history immediately after running `scripts/fetch_encoder.py`, whereas catalog browsing and review analytics require separately authorized local CSV placement.*

---

## Local Execution Guide

### Launch Both Backend & Frontend (Windows)
```bat
scripts\start_shopsmart.bat
```

### Or Launch Individually
- **FastAPI backend:** `scripts\start_backend.bat` → Swagger UI: `http://127.0.0.1:8000/docs` · Health: `http://127.0.0.1:8000/health`
- **Next.js frontend:** `scripts\start_frontend.bat` → Web UI: `http://localhost:3000`
- **Optional Flask adapter:** `venv\Scripts\python.exe -m backend.flask_app` → `http://127.0.0.1:5000/health`
- **Automated backend tests:** `scripts\run_tests.bat`

---

## Example Predictions

Actual unmodified live FastAPI smoke-test outputs recorded in [outputs/metrics/ten_unseen_api_tests.csv](outputs/metrics/ten_unseen_api_tests.csv) (independently authored post-development inputs; **integration smoke tests, not an unbiased accuracy benchmark**):

| ID | Product Title | Mode | Expected | Predicted | Confidence | Review Flag | Server ms |
| --- | --- | --- | --- | --- | ---: | --- | ---: |
| `UNSEEN-01` | USB Type-C Multiport Hub 7-in-1 | `title_plus_description` | Electronics | Electronics | `36.3%` | True | `1378.9` *(cold)* |
| `UNSEEN-02` | Men's Merino Wool Crew Sweater | `title_plus_description` | Fashion | Fashion | `49.6%` | False | `93.6` |
| `UNSEEN-03` | Ceramic Pour-Over Coffee Dripper | `title_plus_description` | Home & Kitchen | Home & Kitchen | `30.0%` | True | `84.5` |
| `UNSEEN-04` | Introduction to Statistical Learning Paperback | `title_plus_description` | Books | Books | `66.5%` | False | `95.4` |
| `UNSEEN-05` | Hydrating Hyaluronic Acid Face Gel | `title_plus_description` | Beauty & Personal Care | Beauty & Personal Care | `45.9%` | False | `145.9` |
| `UNSEEN-06` | Inflatable Stand-Up Paddleboard 10ft | `title_plus_description` | Sports & Outdoors | Sports & Outdoors | `34.9%` | True | `98.6` |
| `UNSEEN-07` | Remote Control Dinosaur Figure | `title_plus_description` | Toys & Games | Toys & Games | `50.6%` | False | `108.3` |
| `UNSEEN-08` | Infrared Forehead Fever Scanner | `title_plus_description` | Health & Wellness | Health & Wellness | `21.4%` | True | `115.0` |
| `UNSEEN-09` | Microfiber Car Wash Mitt Twin Pack | `title_plus_description` | Automotive | Automotive | `25.6%` | True | `124.4` |
| `UNSEEN-10` | Silicone Lick Mat for Large Dogs | `title_only` | Pet Supplies | Pet Supplies | `32.2%` | True | `320.9` *(cold TO)* |

---

## Automated Testing and Visual QA

| Verification Check | Status | Details |
| --- | --- | --- |
| **Backend pytest (`venv\Scripts\python.exe -m pytest -v`)** | **PASS (`16/16`)** | Data integrity, zero-leakage splits, baseline loadability, fresh-process reload parity, 12-class edge cases, FastAPI endpoints, batch CSV, Flask parity (`7` existing Pydantic/Starlette deprecation warnings) |
| **Model Reload Parity** | **PASS** | `max_abs_diff = 0.00e+00 <= 1.00e-06` across 5 sample predictions offline ([model_reload_verification.txt](outputs/metrics/model_reload_verification.txt)) |
| **10 Unseen Live API Smoke Tests** | **PASS (`10/10` HTTP 200)** | Recorded in [week4_api_verification.txt](outputs/metrics/week4_api_verification.txt) & [ten_unseen_api_tests.csv](outputs/metrics/ten_unseen_api_tests.csv) |
| **Frontend `npm run typecheck`** | **PASS** | 0 TypeScript errors |
| **Frontend `npm run lint`** | **PASS** | 0 ESLint errors, 0 warnings |
| **Frontend `npm run build`** | **PASS (`11/11` static routes)** | Verified using isolated `NEXT_DIST_DIR=.next-qa` production bundle |
| **Playwright Visual QA (`frontend/scripts/visual_qa_refinements.mjs`)** | **PASS (`19` PNGs + `.webm`)** | `0` console errors, `0` page errors, `0` failed requests, `0` horizontal overflows (`1920x1080`, `1440x900`, `390x844`), theme persistence verified (`velvet-gold`), sidebar `80px -> 268px`, ContextMeter expand/Escape & live autocomplete verified. *(WebGPU adapter unavailable in headless Chromium; Canvas2D fallback verified cleanly.)* |
| **Protected Artifact SHA-256 Check** | **PASS (`93/93`)** | All protected Week 1–4, model, split, and backend files byte-for-byte unchanged |
| **Linux / Docker Cloud Execution** | **Not yet verified** | Docker CLI installed locally, but Docker Desktop daemon was not running during audit; no cloud service has been deployed yet |

---

## Internship Milestones and Deliverables

| Milestone | Scope | Status & Key Git-Tracked Documentation |
| --- | --- | --- |
| **Week 1** | **Dataset preparation and baseline model** | Officially approved; `33.70%` fixed `C=1.0` title-only baseline, zero-leakage 60/20/20 family splits ([docs/data_quality_report.md](docs/data_quality_report.md), [outputs/metrics/baseline_results.json](outputs/metrics/baseline_results.json)) |
| **Week 2** | **Core model development** | Supervised 12-class DistilBERT (`69.32%` TO / `62.07%` T+D), MiniLM, zero-shot NLI, and BGE hybrid (`84.91%` T+D / `73.44%` TO) ([docs/model_evaluation.md](docs/model_evaluation.md)) |
| **Week 3** | **Model optimization and evaluation** | N-gram & `class_weight` imbalance experiments, reload parity (`0.00e+00`), optional Flask adapter ([outputs/metrics/week3_ngram_imbalance_summary.json](outputs/metrics/week3_ngram_imbalance_summary.json), [outputs/metrics/model_reload_verification.txt](outputs/metrics/model_reload_verification.txt)) |
| **Week 4** | **Local deployment and final reporting** | FastAPI + Next.js integration, 10 unseen API smoke tests, final docs, viva & demo scripts ([docs/final_project_report.md](docs/final_project_report.md), [docs/acceptance_criteria_checklist.md](docs/acceptance_criteria_checklist.md), [docs/demo_script.md](docs/demo_script.md), [docs/viva_preparation.md](docs/viva_preparation.md)) |

*Note: Private client data and local `SUBMISSION_READY/` milestone PDF/ZIP packages remain stored locally and excluded from GitHub.*

---

## Limitations and Security Considerations

1. **Title-Only Accuracy Gap:** `Title Only` validation accuracy (`73.44%`) falls below the `82%` target; only `Title + Description` (`84.91%`) clears `82%`.
2. **Held-Out Test Variance & Exposure:** Previously recorded held-out test accuracy (`68.07%` T+D / `66.87%` TO) is lower than validation accuracy due to small family count (`24` families per split) and semantic overlap in *Office Supplies*, *Electronics*, and *Health & Wellness*. Because the test split has already been evaluated, it should not be used for further tuning.
3. **Uncalibrated Probabilities:** Raw confidence estimates are not temperature-calibrated against held-out reliability curves and should not be interpreted as guaranteed correctness.
4. **Memory Footprint for Cloud Hosting:** Measured local steady-state RSS reached **`535.44 MB`** after importing FastAPI/uvicorn and lazily loading both `title_only` and `title_plus_description` encoders (two separate `AutoModel` instances inside `production_pipeline.joblib`), exceeding `512 MB` free-tier container limits. Minimum recommended hosting RAM is **`1 GB+`** (`2 GB` recommended) without encoder sharing.
5. **Public-Hosting Security Gaps (Local-First Design):**
   - `DELETE /history` has no authentication.
   - `GET /history` is global/shared across callers.
   - `POST /predict` and `POST /predict/batch` lack rate limiting (`100` sequential CPU items measured `~10.9 s`).
   - `CORS_ORIGINS` uses `allow_credentials=True`, so explicit origins (never `*`) must be set in production.
   - SQLite history resets on ephemeral containers without a mounted persistent volume.
6. **Dataset Limitations:** `aiml_product_reviews.csv` (`8` unique texts, mismatched IDs/taxonomy) and `aiml_ecommerce_tests.json` (`purchase_prediction` task) are unsuitable for product-category evaluation.

---

## Future Improvements

- **Shared encoder singleton:** Share one `AutoModel` + `AutoTokenizer` instance across `title_only` and `title_plus_description` pipelines to lower RSS by ~`91 MB` and reduce cold-start load time.
- **Batched embedding inference:** Vectorize `predict_batch()` encoder calls rather than invoking `predict_one()` in a loop to speed up large CSV uploads.
- **Probability calibration:** Apply temperature/Platt scaling fitted strictly on out-of-fold training-group probabilities to improve confidence reliability.
- **Expanded evaluation set:** Gather a larger, newly collected, unexposed multi-family test set—particularly for *Office Supplies*, *Electronics*, and *Health & Wellness*.
- **Production hardening:** Add API-key protection for `DELETE /history`, per-IP rate limiting, persistent Postgres/volume storage, and a Docker CI check verifying Linux builds.

---

## Author and Acknowledgements

- **Author:** **Yaswanth Reddy Papari**
  - GitHub: [https://github.com/Yaswanth-Reddy-Papari/ShopSmart-Retail-AI](https://github.com/Yaswanth-Reddy-Papari/ShopSmart-Retail-AI)
- **Internship Context:** CYNARIS AI/ML Client Project — ShopSmart Retail (Delhi, India)
- **Third-Party Libraries & Models:**
  - `BAAI/bge-small-en-v1.5` (Hugging Face) and `distilbert-base-uncased` (experiment comparison)
  - FastAPI, Flask, scikit-learn, PyTorch, Next.js, React, Tailwind CSS, Recharts, Motion, Lucide, HugeIcons, `vgpu`
  - *UI vendor components note:* Four user-supplied React Bits components reside under `frontend/src/components/vendor/` (`AeroShards`, `ActivityRibbon`, `AnimatedList`, `FoldSend`) without embedded local license headers; verify upstream redistribution terms before publishing publicly if applicable. Licensed React Bits Pro **Arc Cursor** is **not** installed or redistributed in this repository.
