# Model Card — BGE-Small-EN-v1.5 Hybrid (LR + Label Prototype)

- **Model ID:** `shopsmart-bge-small-hybrid-v1`
- **Architecture:** Frozen pretrained semantic encoder (`BAAI/bge-small-en-v1.5`, saved offline at `models\encoders\bge-small-en-v1.5`, 128.18 MB) combining L2-regularized `LogisticRegression` probabilities with temperature-scaled cosine similarity to the 12 official category-name prototypes (`E-commerce product category: {label}`).
- **Task:** 12-class e-commerce product category classification (`title_only` and `title_plus_description` modes).
- **Excluded Features:** `product_id`, `category`, `price_inr`.
- **Evaluation Protocol:** Strict zero-leakage stratified group split across 120 product families (72 train / 24 val / 24 untouched test, seed=42). Fusion weight `alpha` and temperature `T` tuned exclusively on train-only 6-fold `StratifiedGroupKFold`.

## Verified Metrics

| Split & Mode | Row Accuracy | Family Accuracy | Macro F1 | Weighted F1 | ≥82% Target |
|---|---:|---:|---:|---:|:---:|
| Validation — Title + Desc | 84.91% | 83.33% | 0.8377 | 0.8387 | MET |
| Validation — Title Only | 73.44% | 79.17% | 0.7181 | 0.7141 | NOT MET |
| Test (Untouched) — Title + Desc | 68.07% | 66.67% | 0.6411 | 0.6368 | NOT MET |
| Test (Untouched) — Title Only | 66.87% | 70.83% | 0.6133 | 0.6114 | NOT MET |

## Latency & Serving
- Median CPU inference: **21.17 ms** (title-only), **22.17 ms** (title+description).
- Confidence scores are **uncalibrated probability estimates**. Default manual-review threshold: **0.45** (also flags narrow top-2 margins < 0.08 and single-word titles).

## Limitations
- Evaluated on a synthetic 5,000-row catalog spanning 120 base product families; title-only accuracy is lower than title+description on ambiguous unseen items lacking description context.
- Reviews (`aiml_product_reviews.csv`) and purchase-prediction JSON (`aiml_ecommerce_tests.json`) were excluded from training and evaluation.
