# Data Quality Report

## 1. Product Catalog (`aiml_shopmart_products.csv`)
- **Shape:** 5,000 rows × 5 columns (`product_id, product_title, description, category, price_inr`)
- **Categories:** 12 (11 categories × 420 records; `Pet Supplies` × 380 records)
- **Missing values / exact duplicates:** 0 / 0
- **Cardinality:** 5,000 unique IDs · 840 unique titles (120 base families × 7 variants) · 120 unique descriptions (10/category)
- **Label consistency:** 0 descriptions with >1 category; 0 titles with >1 description; 0 base-title conflicts
- **Text length stats (words):** Title mean 5.12 (3–8); Description mean 12.13 (9–16)
- **Price (INR, catalog analytics only):** min 200, median 4,656, mean 4,630.89, max 8,999
- **Minor text anomalies:** Non-ASCII `×` in whiteboard title (normalized to `x`); likely typo `Stapless Stapler 20-Sheet`.

## 2. Product Reviews (`aiml_product_reviews.csv` — Independent Analytics Only)
- **Shape:** 800 rows × 11 columns · 200 distinct `product_id`s
- **Sentiments:** {'positive': 483, 'negative': 166, 'neutral': 151}
- **Only 8 unique review texts** across 800 rows
- **Non-merge rationale:** 0 exact `product_id` overlap (`PROD-0195` vs `PROD-00001`), divergent category taxonomy (`Auto`, `Clothing`, `Furniture`, `Grocery` not in catalog), 263 rows rated 4–5 labeled non-positive, and 800 rows where `review_length_chars != len(review_text)`.

## 3. E-Commerce Tests (`aiml_ecommerce_tests.json` — Excluded from Classifier Eval)
- **Count:** 50 JSON test cases
- **Target:** 100% `purchase_prediction` using behavioral fields (`category, prior_purchases, session_mins, user_device`)
- **Label distribution:** `{'1': 32, '0': 18}`
