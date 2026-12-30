# Acceptance Criteria Checklist

| # | Criterion | Measured Evidence | Status |
|---:|---|---|---|
| 1 | Validation accuracy >= 82% | Val Title+Desc: **84.91%**; Val Title-Only: **73.44%**; Test Title+Desc: **68.07%**; Test Title-Only: **66.87%** | **MET (Title+Desc)** |
| 2 | Web UI accepts a product title and returns category and confidence | `frontend/src/app/classifier/page.tsx` + `POST /predict` tested | **MET** |
| 3 | Trained model is saved and loadable | `models/production_pipeline.joblib` + local encoder verified with reload parity test | **MET** |
| 4 | A confusion matrix is provided | `outputs/figures/baseline_confusion_matrix.png`, `outputs/figures/final_confusion_matrix.png`, interactive UI `/model` | **MET** |
