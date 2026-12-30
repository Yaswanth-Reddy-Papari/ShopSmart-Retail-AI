# Viva / Interview Preparation Guide

## Key Technical Questions & Evidence-Based Answers

1. **Why didn't you use a standard random `train_test_split`?**  
   The 5,000-row catalog contains only **120 unique descriptions** (10 families/category) and **840 unique titles** (7 variant suffixes per family: Base, Pro, Plus, Lite, Bundle, Combo Pack, Value Edition). A random split puts near-identical variants in both train and validation, leaking exact text and yielding misleadingly inflated accuracy (~100%). We enforced a **stratified group-aware 60/20/20 split by `family_id`** (72 train / 24 val / 24 test families) with verified zero overlap.

2. **Why did you NOT merge `aiml_product_reviews.csv` with the product catalog?**  
   Three verified incompatibilities: (a) **0 exact ID overlap** (`PROD-0195` 4-digit vs `PROD-00001` 5-digit format), (b) **divergent category taxonomies** (reviews use `Auto`, `Clothing`, `Furniture`, `Grocery` vs catalog `Automotive`, `Fashion`, `Home & Kitchen`, `Grocery & Food`), and (c) only **8 unique review texts** across 800 rows with rating/sentiment contradictions.

3. **Why wasn't `aiml_ecommerce_tests.json` used to evaluate the classifier?**  
   All 50 JSON test cases specify `model_target = "purchase_prediction"` using behavioral session inputs (`user_device`, `session_mins`, `prior_purchases`, `category`) rather than product text. Using it for category classification would be methodologically invalid.

4. **Why exclude `price_inr` and `product_id` from model inputs?**  
   `product_id` is an arbitrary surrogate key. `price_inr` is retained only for catalog analytics; the client brief specifies classifying from product titles and descriptions, and our API supports title-only inference where price is unavailable.

5. **How do you handle low-confidence or ambiguous inputs?**  
   The inference service computes class probability estimates for all 12 categories, returns the top 3, and flags `manual_review_recommended = true` when confidence falls below a configurable threshold, the margin between top-1 and top-2 is narrow (<0.08), or a single-word title lacks description context. Probability scores are clearly labeled as model estimates, not accuracy guarantees.

6. **How did you evaluate model choices without leaking the test set?**  
   Hyperparameter tuning used **6-fold `StratifiedGroupKFold`** strictly on the 72 training product families. Model selection used the fixed 24-family validation set. The 24-family test set remained untouched until final evaluation of the selected production model.
