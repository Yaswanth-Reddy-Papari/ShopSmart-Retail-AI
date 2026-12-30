# Live Demo Script (5 Minutes)

1. **Problem & Data Audit (60s):** Open `/` (Overview). Point out the 5,000 products, 12 categories, **120 product families**, zero-leakage split indicator, and active model summary.
2. **Core AI Classifier (90s):** Open `/classifier`.
   - Click a quick example (e.g., *Wireless Bluetooth Headphones Pro*) with description → show category, confidence bar, top-3 predictions, latency, and `title_plus_description` mode.
   - Clear the description and test *Adjustable Dog Harness* → show `title_only` mode works smoothly.
   - Test a short ambiguous input (e.g., *Bundle*) → show the manual-review flag triggering.
3. **Batch Classification (45s):** Open `/batch`, click **Download Template CSV**, re-upload the CSV, show summary KPIs, flagged count, and CSV export.
4. **Catalog & Analytics (45s):** Open `/catalog` to filter by `split=val` or search a product. Open `/analytics`, briefly show price/variant charts, then switch to **Reviews (Independent)** to highlight the non-merge disclaimer and 8 unique review templates.
5. **Model Performance & Honesty (60s):** Open `/model`. Show the model comparison table (group CV vs validation vs untouched test), per-category F1 chart, interactive 12-class confusion matrix (toggle Val vs Test), and sample misclassified families.
6. **API & Tests (30s):** Show `http://127.0.0.1:8000/docs` and mention `scripts\run_tests.bat` covering data integrity, zero leakage, model reload parity, and API validation.
