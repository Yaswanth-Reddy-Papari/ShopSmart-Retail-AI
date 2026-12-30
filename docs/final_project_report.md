# ShopSmart Retail — Final Project Report

See also the formatted PDF version: `SUBMISSION_READY/05_Final_Submission/ShopSmart_Final_Project_Report.pdf`.

- **Client:** ShopSmart Retail (Delhi, India)
- **Dataset:** 5,000 products, 12 categories, 120 product families (seed=42, 60/20/20 group-aware split, zero leakage verified)
- **Week 1 Baseline:** TF-IDF + Logistic Regression — 33.70% (title-only), 48.79% (title+desc)
- **Production Model:** BGE-Small-EN-v1.5 Hybrid (LR + Label Prototype) (`shopsmart-bge-small-hybrid-v1`)
  - Validation: **84.91%** (title+desc) / **73.44%** (title-only)
  - Held-out Test: **68.07%** (title+desc) / **66.87%** (title-only)
- **Why semantic embeddings beat lexical TF-IDF:** With only 72 training families across 12 categories and zero overlap across splits, unseen product titles frequently share no exact tokens with training examples. Frozen pretrained semantic embeddings capture world knowledge of product nouns and concepts, dramatically boosting unseen-family generalization without leaking data or overfitting.
- **Full-Stack Delivery:** FastAPI backend + Next.js 15 frontend with 8 functional pages, batch CSV classification, SQLite prediction history, and automated pytest + TypeScript + ESLint verification.
