# ShopSmart Retail — Official Project Brief

## Client Profile
- **Company:** ShopSmart Retail
- **Industry:** Retail / E-Commerce
- **Company Size:** 200–1,000 employees
- **Location:** Delhi, India
- **Stage:** Scale-up
- **Engagement:** CYNARIS AI/ML Client Project (4 weeks)

## Official Client Brief (Verbatim)
> Create a product category classifier for an e-commerce catalog using the provided 5000-row CSV containing product titles and descriptions. Train or fine-tune a lightweight text classifier, Naive Bayes or DistilBERT, to assign products to one of 12 categories. Build a simple web UI to test single predictions.

## Mandatory Acceptance Criteria
1. Validation accuracy >= 82%.
2. Web UI accepts a product title and returns category and confidence.
3. Trained model is saved and loadable.
4. A confusion matrix is provided.

## Scope & Engineering Guardrails
- Use only `product_title` and `description` as predictive NLP inputs; exclude `product_id`, `category`, and `price_inr`.
- Enforce strict leakage-free stratified group-aware splitting across product families (seed 42).
- Keep `aiml_product_reviews.csv` strictly separate as independent supplementary analytics.
- Exclude `aiml_ecommerce_tests.json` (`purchase_prediction` task) from category classifier evaluation.
- Preserve honest measured metrics without inflating accuracy via random row splits.
