# Model Evaluation Report

## Protocol
- **Split:** Stratified group-aware 60/20/20 by `family_id` (seed=42): 72 train / 24 val / 24 untouched test families (0 overlap verified).
- **Selection:** Hyperparameters tuned using 6-fold `StratifiedGroupKFold` strictly on training families. Test set evaluated ONCE after model selection.

## Week 1 Baseline vs Candidate Models
- **Majority-class baseline (val):** 8.45% (`Electronics`)
- **Week 1 LR baseline (title-only):** 33.70% val (Macro F1 0.3510)
- **Week 1 LR baseline (title+desc):** 48.79% val (Macro F1 0.4884)

| Mode | Model | Group CV | Val Acc | Val Fam Acc | Val Macro F1 |
|---|---|---:|---:|---:|---:|
| `title_only` | BGE-Small-EN-v1.5 Hybrid (LR + Label Prototype) | 71.43% | 73.44% | 79.17% | 0.7181 |
| `title_only` | BGE-Small-EN-v1.5 Embeddings + Logistic Regression | 64.09% | 72.23% | 70.83% | 0.6868 |
| `title_only` | BGE-Small-EN-v1.5 (Zero-Shot Prototype) | 62.70% | 71.63% | 75.00% | 0.7170 |
| `title_only` | MiniLM-L6-v2 Embeddings + Logistic Regression | 49.60% | 71.03% | 75.00% | 0.6865 |
| `title_only` | LogisticRegression (Word+Char) | 21.90% | 41.55% | 41.67% | 0.4278 |
| `title_only` | MultinomialNB (Word+Char) | 21.70% | 40.95% | 41.67% | 0.4219 |
| `title_only` | DistilBERT-MNLI (Zero-Shot NLI) | 0.00% | 38.03% | 37.50% | 0.3124 |
| `title_only` | ComplementNB (Word+Char) | 19.29% | 37.32% | 37.50% | 0.3792 |
| `title_only` | MultinomialNB (Word 1-2) | 25.51% | 34.31% | 33.33% | 0.3365 |
| `title_only` | LogisticRegression (Word 1-2) | 24.31% | 34.31% | 33.33% | 0.3591 |
| `title_only` | ComplementNB (Word 1-2) | 26.72% | 33.10% | 33.33% | 0.3278 |
| `title_only` | LogisticRegression (Char 3-5) | 21.30% | 31.59% | 33.33% | 0.3194 |
| `title_plus_description` | BGE-Small-EN-v1.5 Hybrid (LR + Label Prototype) | 77.18% | 84.91% | 83.33% | 0.8377 |
| `title_plus_description` | BGE-Small-EN-v1.5 (Zero-Shot Prototype) | 67.86% | 80.08% | 79.17% | 0.8085 |
| `title_plus_description` | MiniLM-L6-v2 Embeddings + Logistic Regression | 62.50% | 73.94% | 75.00% | 0.7342 |
| `title_plus_description` | BGE-Small-EN-v1.5 Embeddings + Logistic Regression | 65.08% | 65.09% | 66.67% | 0.6329 |
| `title_plus_description` | LogisticRegression (Word+Char) | 39.21% | 50.10% | 50.00% | 0.4639 |
| `title_plus_description` | LogisticRegression (Word 1-2) | 37.44% | 48.79% | 50.00% | 0.4884 |
| `title_plus_description` | LogisticRegression (Char 3-5) | 38.59% | 46.48% | 45.83% | 0.4264 |
| `title_plus_description` | MultinomialNB (Word+Char) | 40.22% | 45.77% | 45.83% | 0.4797 |
| `title_plus_description` | ComplementNB (Word 1-2) | 37.64% | 41.65% | 41.67% | 0.3996 |
| `title_plus_description` | MultinomialNB (Word 1-2) | 40.04% | 38.53% | 37.50% | 0.4126 |
| `title_plus_description` | ComplementNB (Word+Char) | 41.59% | 38.03% | 37.50% | 0.3583 |
| `title_plus_description` | DistilBERT-MNLI (Zero-Shot NLI) | 0.00% | 25.35% | 25.00% | 0.1889 |

## Selected Production Model
- **Model:** BGE-Small-EN-v1.5 Hybrid (LR + Label Prototype) (`shopsmart-bge-small-hybrid-v1`)
- **Validation (Title + Desc):** **84.91%** (fam 83.33%, Macro F1 0.8377) — ≥82% Target: **MET**
- **Validation (Title Only):** **73.44%** (fam 79.17%, Macro F1 0.7181) — ≥82% Target: **NOT MET**
- **Held-out Test (Title + Desc):** **68.07%** (fam 66.67%, Macro F1 0.6411)
- **Held-out Test (Title Only):** **66.87%** (fam 70.83%, Macro F1 0.6133)
- **Median CPU Latency:** 21.17 ms (title-only), 22.17 ms (title+desc)

## Key Figures
- `outputs/figures/baseline_confusion_matrix.png`
- `outputs/figures/final_confusion_matrix.png`
- `outputs/figures/final_test_confusion_matrix.png`
- `outputs/figures/model_comparison.png`
- `outputs/figures/per_category_performance.png`
