"""Programmatically create reproducible Week 1 Jupyter notebooks prior to execution."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

from src.config import PROJECT_ROOT

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)


def create_eda_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# 01 — ShopSmart Retail Data Audit & Exploratory Data Analysis\n\n"
            "This notebook independently audits the three client-provided datasets, verifies data integrity "
            "and SHA-256 checksums, identifies product-family repetition for leakage prevention, and visualizes "
            "catalog distributions.\n\n"
            "**Rules enforced:**\n"
            "- Reviews (`aiml_product_reviews.csv`) are NOT merged with the product catalog.\n"
            "- E-commerce JSON (`aiml_ecommerce_tests.json`) targets `purchase_prediction` and is excluded from classification evaluation."
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "from IPython.display import display, Image\n\n"
            "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "METRICS = ROOT / 'outputs' / 'metrics'\n"
            "FIGURES = ROOT / 'outputs' / 'figures'\n\n"
            "inventory = json.loads((METRICS / 'data_inventory.json').read_text(encoding='utf-8'))\n"
            "quality = json.loads((METRICS / 'data_quality_report.json').read_text(encoding='utf-8'))\n"
            "products = pd.read_csv(ROOT / 'data' / 'processed' / 'products_clean.csv')\n"
            "reviews = pd.read_csv(ROOT / 'data' / 'raw' / 'aiml_product_reviews.csv')\n"
            "print('Loaded cleaned products:', products.shape, '| raw reviews:', reviews.shape)"
        ),
        nbf.v4.new_markdown_cell("## 1. File Inventory & SHA-256 Checksums"),
        nbf.v4.new_code_cell(
            "inv_df = pd.DataFrame(inventory['files'])\n"
            "display(inv_df)"
        ),
        nbf.v4.new_markdown_cell("## 2. Product Catalog Audit & Cardinality"),
        nbf.v4.new_code_cell(
            "pc = quality['product_catalog']\n"
            "summary_rows = [\n"
            "    ('Rows', pc['rows']),\n"
            "    ('Columns', pc['columns']),\n"
            "    ('Categories', pc['num_categories']),\n"
            "    ('Unique product_id', pc['unique_product_ids']),\n"
            "    ('Unique raw titles', pc['unique_titles_raw']),\n"
            "    ('Unique base titles', pc['unique_base_titles']),\n"
            "    ('Unique descriptions', pc['unique_descriptions_raw']),\n"
            "    ('Product families', pc['unique_product_families']),\n"
            "    ('Missing values (total)', sum(pc['missing_values_per_column'].values())),\n"
            "    ('Exact duplicate rows', pc['exact_duplicate_rows']),\n"
            "    ('Desc -> >1 category conflicts', pc['label_consistency_checks']['descriptions_with_multiple_categories']),\n"
            "]\n"
            "display(pd.DataFrame(summary_rows, columns=['Metric', 'Verified Value']))\n"
            "print('\\nCategory counts:')\n"
            "display(products['category'].value_counts().rename_axis('category').reset_index(name='count'))"
        ),
        nbf.v4.new_markdown_cell("## 3. Variant Structure & Text/Price Statistics"),
        nbf.v4.new_code_cell(
            "print('Variant label distribution across 5,000 rows:')\n"
            "display(products['variant_label'].value_counts().rename_axis('variant').reset_index(name='count'))\n\n"
            "print('Text length & price statistics (price excluded from ML features):')\n"
            "display(products[['title_word_count', 'desc_word_count', 'combined_word_count', 'price_inr']].describe().round(2))\n\n"
            "print('Non-ASCII titles detected:', pc['non_ascii_titles'])\n"
            "print('Suspicious typos detected:', pc['suspicious_typos'])"
        ),
        nbf.v4.new_markdown_cell("## 4. Independent Reviews & Purchase-Prediction JSON Audit"),
        nbf.v4.new_code_cell(
            "rv = quality['product_reviews']\n"
            "ec = quality['ecommerce_tests']\n"
            "print('Reviews rows:', rv['rows'], '| Unique product IDs:', rv['unique_product_ids'], '| Unique review texts:', rv['unique_review_texts'])\n"
            "print('Sentiment counts:', rv['sentiment_counts'])\n"
            "print('Exact product_id overlap with catalog:', rv['id_format_comparison']['exact_id_overlap'])\n"
            "print('Categories only in reviews:', rv['category_taxonomy_mismatch']['in_reviews_only'])\n"
            "print('Categories only in catalog:', rv['category_taxonomy_mismatch']['in_products_only'])\n"
            "print('Rating >= 4 with non-positive sentiment:', rv['rating_vs_sentiment_anomalies']['rating_4_or_5_not_positive'])\n"
            "print('review_length_chars != len(review_text):', rv['review_length_char_mismatch_count'])\n"
            "print('\\nE-commerce JSON test cases:', ec['num_test_cases'], '| Targets:', ec['model_targets'])"
        ),
        nbf.v4.new_markdown_cell("## 5. Visualizations"),
        nbf.v4.new_code_cell(
            "display(Image(filename=str(FIGURES / 'category_distribution.png')))\n"
            "display(Image(filename=str(FIGURES / 'text_length_distribution.png')))\n"
            "display(Image(filename=str(FIGURES / 'data_quality_summary.png')))"
        ),
    ]
    nb["cells"] = cells
    out = NOTEBOOKS_DIR / "01_data_audit_and_eda.ipynb"
    nbf.write(nb, out)
    return out


def create_baseline_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# 02 — ShopSmart Retail Week 1 Baseline Model\n\n"
            "Evaluates the Week 1 baseline (**TF-IDF 1–2 n-grams + Logistic Regression**) on the leakage-free "
            "stratified group-aware split (seed=42, 60/20/20 across 120 product families). Both **title-only** "
            "and **title + description** input modes are reported alongside the majority-class baseline."
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import joblib\n"
            "import pandas as pd\n"
            "from IPython.display import display, Image\n\n"
            "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "METRICS = ROOT / 'outputs' / 'metrics'\n"
            "FIGURES = ROOT / 'outputs' / 'figures'\n\n"
            "splits = json.loads((METRICS / 'split_summary.json').read_text(encoding='utf-8'))\n"
            "baseline = json.loads((METRICS / 'baseline_results.json').read_text(encoding='utf-8'))\n"
            "preds = pd.read_csv(METRICS / 'baseline_predictions.csv')\n"
            "print('Zero leakage verified:', splits['zero_leakage_verified'])\n"
            "print('All 12 categories in all splits:', splits['all_categories_present_in_all_splits'])"
        ),
        nbf.v4.new_markdown_cell("## 1. Group-Aware Split Summary & Leakage Verification"),
        nbf.v4.new_code_cell(
            "split_rows = []\n"
            "for name, info in splits['splits'].items():\n"
            "    split_rows.append({\n"
            "        'split': name,\n"
            "        'rows': info['rows'],\n"
            "        'row_share_%': round(info['row_share'] * 100, 2),\n"
            "        'groups': info['groups'],\n"
            "        'group_share_%': round(info['group_share'] * 100, 2),\n"
            "        'unique_titles': info['unique_titles'],\n"
            "        'unique_descriptions': info['unique_descriptions'],\n"
            "    })\n"
            "display(pd.DataFrame(split_rows))\n"
            "display(pd.DataFrame([splits['leakage_checks']]).T.rename(columns={0: 'overlap_count'}))"
        ),
        nbf.v4.new_markdown_cell("## 2. Baseline Model Metrics Comparison"),
        nbf.v4.new_code_cell(
            "rows = [\n"
            "    {\n"
            "        'model': 'Majority Class (' + baseline['majority_class_baseline']['majority_class'] + ')',\n"
            "        'train_acc': None,\n"
            "        'val_acc': baseline['majority_class_baseline']['val_accuracy'],\n"
            "        'val_family_acc': None,\n"
            "        'macro_prec': None,\n"
            "        'macro_rec': None,\n"
            "        'macro_f1': baseline['majority_class_baseline']['val_macro_f1'],\n"
            "        'train_time_s': None,\n"
            "    },\n"
            "    {\n"
            "        'model': 'TF-IDF + LR (Title Only)',\n"
            "        'train_acc': baseline['title_only']['train_accuracy'],\n"
            "        'val_acc': baseline['title_only']['val_accuracy'],\n"
            "        'val_family_acc': baseline['title_only']['val_family_level_accuracy'],\n"
            "        'macro_prec': baseline['title_only']['val_macro_precision'],\n"
            "        'macro_rec': baseline['title_only']['val_macro_recall'],\n"
            "        'macro_f1': baseline['title_only']['val_macro_f1'],\n"
            "        'train_time_s': baseline['title_only']['train_duration_seconds'],\n"
            "    },\n"
            "    {\n"
            "        'model': 'TF-IDF + LR (Title + Description)',\n"
            "        'train_acc': baseline['title_plus_description']['train_accuracy'],\n"
            "        'val_acc': baseline['title_plus_description']['val_accuracy'],\n"
            "        'val_family_acc': baseline['title_plus_description']['val_family_level_accuracy'],\n"
            "        'macro_prec': baseline['title_plus_description']['val_macro_precision'],\n"
            "        'macro_rec': baseline['title_plus_description']['val_macro_recall'],\n"
            "        'macro_f1': baseline['title_plus_description']['val_macro_f1'],\n"
            "        'train_time_s': baseline['title_plus_description']['train_duration_seconds'],\n"
            "    },\n"
            "]\n"
            "display(pd.DataFrame(rows))"
        ),
        nbf.v4.new_markdown_cell("## 3. Per-Class Validation Performance (Title + Description)"),
        nbf.v4.new_code_cell(
            "pc_both = pd.DataFrame(baseline['title_plus_description']['val_metrics']['per_class']).T\n"
            "display(pc_both)\n"
            "print('\\nSample misclassified validation product families (Title + Description):')\n"
            "err = preds[~preds['correct_title_plus_desc']][['product_title', 'true_category', 'pred_title_plus_desc', 'conf_title_plus_desc']].drop_duplicates('product_title').head(15)\n"
            "display(err)"
        ),
        nbf.v4.new_markdown_cell("## 4. Confusion Matrices & Reload Verification"),
        nbf.v4.new_code_cell(
            "display(Image(filename=str(FIGURES / 'baseline_confusion_matrix.png')))\n"
            "display(Image(filename=str(FIGURES / 'baseline_confusion_matrix_title_only.png')))\n\n"
            "bundle = joblib.load(ROOT / 'models' / 'baseline_logistic_regression.joblib')\n"
            "sample_titles = ['Wireless Bluetooth Headphones', 'Non-Stick Frying Pan 28cm', 'Dog Harness Adjustable']\n"
            "print('Reloaded model test predictions (title_only):')\n"
            "for t in sample_titles:\n"
            "    pred = bundle['title_only_pipeline'].predict([t])[0]\n"
            "    conf = float(bundle['title_only_pipeline'].predict_proba([t]).max())\n"
            "    print(f'  {t!r:42s} -> {pred} ({conf*100:.1f}%)')"
        ),
    ]
    nb["cells"] = cells
    out = NOTEBOOKS_DIR / "02_baseline_model.ipynb"
    nbf.write(nb, out)
    return out


if __name__ == "__main__":
    p1 = create_eda_notebook()
    p2 = create_baseline_notebook()
    print(f"Created notebooks: {p1.name}, {p2.name}")
