# User Guide — ShopSmart Retail Platform

## Starting the Application
Double-click or execute `scripts\start_shopsmart.bat` from Windows Command Prompt / PowerShell. Wait ~5 seconds, then open:
- **Web App:** http://localhost:3000
- **API Swagger Docs:** http://127.0.0.1:8000/docs

## Pages & Workflows
1. **Overview (`/`):** Live KPIs for catalog size, category balance, validation accuracy, leakage verification, and active model summary.
2. **AI Classifier (`/classifier`):** Core workflow. Enter a product title (required) and optional description. Adjust the manual-review confidence slider if needed, then click **Classify Product** to inspect the predicted category, confidence bar, top-3 ranked alternatives, latency, and review recommendation.
3. **Product Catalog (`/catalog`):** Search and filter all 5,000 cleaned client records by keyword, category, or split (`train` / `val` / `test`).
4. **Batch Classification (`/batch`):** Download the CSV template, upload up to 500 products (max 2 MB), review flagged low-confidence items, and export predictions as CSV.
5. **Retail Analytics (`/analytics`):** Inspect category price/length/variant distributions. Switch to **Reviews (Independent)** to inspect the 800-row reviews file along with its non-merge disclaimer and quality findings.
6. **Model Performance (`/model`):** Compare baseline and candidate models, inspect per-category F1 scores, explore the interactive 12-class confusion matrix, and review misclassified product families.
7. **Prediction History (`/history`):** View or clear past single-item predictions stored in local SQLite.
8. **Documentation (`/docs`):** Compact architecture, endpoint reference, and dataset limitations.

## Troubleshooting
- **Frontend shows "API Offline":** Confirm `scripts\start_backend.bat` is running on port `8000`.
- **CSV upload rejected:** Ensure UTF-8 encoding, `.csv` extension, a `product_title` column, and ≤500 rows / ≤2 MB.
