"""
datasets/scripts/download_datasets.py

NutriScan AI — Dataset Downloader
Downloads three Kaggle datasets into datasets/raw/ using kagglehub.

Prerequisites:
  pip install kagglehub[pandas-datasets]
  Set up Kaggle API credentials (~/.kaggle/kaggle.json)
"""

import os
import shutil
import kagglehub
from kagglehub import KaggleDatasetAdapter

# Root paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(SCRIPT_DIR, "..", "raw")
os.makedirs(RAW_DIR, exist_ok=True)


def download_open_food_facts():
    """
    Dataset 1: Open Food Facts
    https://www.kaggle.com/datasets/openfoodfacts/world-food-facts
    """
    print("\n[1/3] Downloading Open Food Facts dataset...")
    path = kagglehub.dataset_download("openfoodfacts/world-food-facts")
    dest = os.path.join(RAW_DIR, "open_food_facts")
    if os.path.exists(dest):
        shutil.rmtree(dest)
    shutil.copytree(path, dest)
    print(f"  Saved to: {dest}")
    return dest


def download_fda_food_additives():
    """
    Dataset 2: FDA Indirect Food Additives
    https://www.kaggle.com/datasets/fda/indirect-food-additives
    """
    print("\n[2/3] Downloading FDA Indirect Food Additives dataset...")
    path = kagglehub.dataset_download("fda/indirect-food-additives")
    dest = os.path.join(RAW_DIR, "fda_food_additives")
    if os.path.exists(dest):
        shutil.rmtree(dest)
    shutil.copytree(path, dest)
    print(f"  Saved to: {dest}")
    return dest


def download_food_ingredients_allergens():
    """
    Dataset 3: Food Ingredients and Allergens
    https://www.kaggle.com/datasets/uom190346a/food-ingredients-and-allergens
    Downloads the dataset and copies the CSV to datasets/raw/.
    """
    print("\n[3/3] Downloading Food Ingredients and Allergens dataset...")
    path = kagglehub.dataset_download("uom190346a/food-ingredients-and-allergens")
    
    # Find the CSV file in the downloaded path
    csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
    if not csv_files:
        raise FileNotFoundError("No CSV file found in the downloaded dataset.")
    
    source_file = os.path.join(path, csv_files[0])
    dest_path = os.path.join(RAW_DIR, "food_ingredients_allergens.csv")
    
    shutil.copy2(source_file, dest_path)
    print(f"  Saved to: {dest_path}")
    
    return dest_path


if __name__ == "__main__":
    print("=" * 60)
    print("NutriScan AI — Kaggle Dataset Downloader")
    print("=" * 60)

    try:
        download_open_food_facts()
    except Exception as e:
        print(f"  [ERROR] Open Food Facts: {e}")

    try:
        download_fda_food_additives()
    except Exception as e:
        print(f"  [ERROR] FDA Food Additives: {e}")

    try:
        download_food_ingredients_allergens()
    except Exception as e:
        print(f"  [ERROR] Food Ingredients & Allergens: {e}")

    print("\nAll downloads complete. Check datasets/raw/ for output.")
