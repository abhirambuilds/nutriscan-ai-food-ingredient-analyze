# NutriScan AI — Dataset Pipeline

This directory contains the research-grade dataset pipeline for the NutriScan AI food ingredient analyzer.

---

## Directory Structure

```
datasets/
│
├── raw/                        ← Downloaded raw Kaggle datasets (git-ignored)
│   ├── open_food_facts/        ← Dataset 1: Open Food Facts TSV
│   ├── fda_food_additives/     ← Dataset 2: FDA Indirect Food Additives
│   └── food_ingredients_allergens.csv  ← Dataset 3: Food Ingredients & Allergens
│
├── processed/                  ← Cleaned, analysis-ready output files
│   ├── ingredients_master.csv
│   ├── allergens_processed.csv
│   └── ingredient_risk_processed.csv
│
├── scripts/
│   ├── download_datasets.py    ← Step 1: Download all 3 Kaggle datasets
│   ├── build_ingredients_dataset.py   ← Step 2: Build master ingredient list
│   ├── build_allergen_dataset.py      ← Step 3: Build allergen lookup table
│   └── build_risk_dataset.py          ← Step 4: Build ingredient risk mapping
│
├── allergens.json              ← Live allergen DB (used by allergen_detector.py)
└── ingredient_risk.json        ← Live risk DB (used by risk_classifier.py)
```

---

## Kaggle Datasets Used

| # | Dataset | Source |
|---|---------|--------|
| 1 | Open Food Facts | [openfoodfacts/world-food-facts](https://www.kaggle.com/datasets/openfoodfacts/world-food-facts) |
| 2 | FDA Indirect Food Additives | [fda/indirect-food-additives](https://www.kaggle.com/datasets/fda/indirect-food-additives) |
| 3 | Food Ingredients and Allergens | [uom190346a/food-ingredients-and-allergens](https://www.kaggle.com/datasets/uom190346a/food-ingredients-and-allergens) |

---

## Prerequisites

### 1. Install dependencies

```bash
pip install kagglehub[pandas-datasets] pandas
```

### 2. Set up Kaggle API credentials

Create a Kaggle account and download your `kaggle.json` token from [kaggle.com/settings](https://www.kaggle.com/settings).

Place it at:
- **Windows**: `C:\Users\<YourUser>\.kaggle\kaggle.json`
- **Linux/macOS**: `~/.kaggle/kaggle.json`

---

## Running the Pipeline

Run all steps in order from the project root:

```bash
# Step 1 — Download raw data from Kaggle (requires API key)
python datasets/scripts/download_datasets.py

# Step 2 — Build master ingredients list from Open Food Facts
python datasets/scripts/build_ingredients_dataset.py

# Step 3 — Build allergen lookup table
python datasets/scripts/build_allergen_dataset.py

# Step 4 — Build ingredient risk level mapping
python datasets/scripts/build_risk_dataset.py
```

After running the pipeline, the `allergens.json` and `ingredient_risk.json` files in this directory will be automatically updated with research-grade data, improving the detection accuracy of the NutriScan AI API.

---

## What Each Script Does

### `download_datasets.py`
Downloads all three Kaggle datasets using `kagglehub` and saves them to `datasets/raw/`.

### `build_ingredients_dataset.py`
- Reads Open Food Facts TSV (100k rows by default; remove `nrows` for full build)
- Cleans ingredient text: strips percentages, parenthetical notes, special characters
- Explodes comma-delimited ingredient lists to one ingredient per row
- Deduplicates and saves to `processed/ingredients_master.csv`

### `build_allergen_dataset.py`
- Loads `food_ingredients_allergens.csv` from Kaggle Dataset 3
- Auto-detects allergen columns and extracts both column-name and cell-value allergens
- Merges extracted allergens with 28 FALCPA/EU priority seed allergens
- Saves to `processed/allergens_processed.csv` and **overwrites `datasets/allergens.json`**

### `build_risk_dataset.py`
- Loads FDA Indirect Food Additives CSV files from the raw directory
- Applies heuristic classification: GRAS → low, prohibited keywords → high, rest → medium
- Merges FDA-derived risks with a comprehensive 50+ entry seed risk map
- Saves to `processed/ingredient_risk_processed.csv` and **overwrites `datasets/ingredient_risk.json`**
