"""
datasets/scripts/validate_datasets.py

NutriScan AI — Dataset Validation Script (Step 5)
Loads all processed datasets and prints summary statistics to verify
the success of the data pipeline.
"""

import os
import json

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROC_DIR   = os.path.join(SCRIPT_DIR, "..", "processed")

FILES = {
    "Ingredients": os.path.join(PROC_DIR, "ingredients_clean.json"),
    "Allergens":   os.path.join(PROC_DIR, "allergens_clean.json"),
    "Risk entries": os.path.join(PROC_DIR, "ingredient_risk.json"),
}

def validate():
    print("=" * 40)
    print("NutriScan AI — Dataset Validation")
    print("=" * 40)

    for label, path in FILES.items():
        if not os.path.exists(path):
            print(f"{label:<15}: [ERROR] File not found at {path}")
            continue

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                
            # Count entries based on data type
            if isinstance(data, list):
                count = len(data)
            elif isinstance(data, dict):
                count = len(data)
            else:
                count = 0
                
            print(f"{label:<15}: {count:,}")
            
        except Exception as e:
            print(f"{label:<15}: [ERROR] Failed to read file. {e}")

    print("=" * 40)

if __name__ == "__main__":
    validate()
