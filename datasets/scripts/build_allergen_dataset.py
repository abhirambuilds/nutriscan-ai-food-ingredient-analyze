"""
datasets/scripts/build_allergen_dataset.py

NutriScan AI — Allergen Dataset Builder (Step 3)
Reads the Food Ingredients and Allergens dataset, extracts allergen-related
columns, cleans and normalizes values, deduplicates, and saves a JSON list.

Input:  datasets/raw/food_ingredients_allergens.csv
Output: datasets/processed/allergens_clean.json
        datasets/allergens.json  ← updates the live allergen DB used by the API

Usage:
    python datasets/scripts/build_allergen_dataset.py
"""

import os
import re
import json
import pandas as pd
from typing import List, Set

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
RAW_FILE     = os.path.join(SCRIPT_DIR, "..", "raw", "food_ingredients_allergens.csv")
PROC_DIR     = os.path.join(SCRIPT_DIR, "..", "processed")
OUT_FILE     = os.path.join(PROC_DIR, "allergens_clean.json")
LIVE_DB_FILE = os.path.join(SCRIPT_DIR, "..", "allergens.json")  # used by allergen_detector.py

os.makedirs(PROC_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Seed allergens — FALCPA (USA) + EU top-14 priority allergens.
# These are always included regardless of what the CSV contains.
# ---------------------------------------------------------------------------
SEED_ALLERGENS: List[str] = [
    "milk",
    "eggs",
    "fish",
    "crustacean shellfish",
    "shellfish",
    "tree nuts",
    "peanuts",
    "wheat",
    "soybeans",
    "soy",
    "sesame",
    "gluten",
    "almond",
    "cashew",
    "walnut",
    "pecan",
    "pistachio",
    "hazelnut",
    "brazil nut",
    "macadamia nut",
    "pine nut",
    "shrimp",
    "crab",
    "lobster",
    "mustard",
    "celery",
    "lupin",
    "molluscs",
    "sulphites",
    "sulfites",
]


# ---------------------------------------------------------------------------
# Step 1 — Load raw CSV
# ---------------------------------------------------------------------------
def load_raw() -> pd.DataFrame:
    """Loads the Food Ingredients and Allergens CSV."""
    if not os.path.exists(RAW_FILE):
        raise FileNotFoundError(
            f"\n[ERROR] Raw file not found:\n  {RAW_FILE}\n"
            "Run datasets/scripts/download_datasets.py first.\n"
            "Falling back to seed allergens only."
        )

    print(f"Loading dataset from: {RAW_FILE}")
    df = pd.read_csv(RAW_FILE, on_bad_lines="skip", encoding="utf-8")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    return df


# ---------------------------------------------------------------------------
# Step 2 — Identify allergen-related columns
# ---------------------------------------------------------------------------
def find_allergen_columns(df: pd.DataFrame) -> List[str]:
    """
    Identifies columns in the dataframe that relate to allergens or ingredients.
    Matches on column name keywords: 'allergen', 'ingredient', 'contains'.
    """
    keywords = ["allergen", "ingredient", "contains", "allergy"]
    matched = [
        col for col in df.columns
        if any(kw in col.lower() for kw in keywords)
    ]
    print(f"  Allergen/ingredient columns detected: {matched}")
    return matched


# ---------------------------------------------------------------------------
# Step 3 — Normalize a raw allergen/ingredient string
# ---------------------------------------------------------------------------
def normalize(text: str) -> str:
    """
    Normalizes a raw allergen token:
      1. Convert to lowercase
      2. Remove special characters (keep letters and spaces)
      3. Collapse extra whitespace
      4. Strip leading/trailing whitespace
    """
    if not isinstance(text, str):
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove special characters — keep only letters and spaces
    text = re.sub(r'[^a-z\s]', ' ', text)

    # 3. Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text)

    # 4. Strip
    return text.strip()


# ---------------------------------------------------------------------------
# Step 4 — Extract allergen tokens from the dataframe
# ---------------------------------------------------------------------------
def extract_allergens_from_df(df: pd.DataFrame) -> Set[str]:
    """
    Extracts allergen names from all allergen-related columns.

    Handles two column patterns:
      A. Free-text values (e.g. "peanuts", "milk, soy") → split and normalize
      B. Boolean-style (Yes / No / True / False) → use column name as allergen token
    """
    allergen_cols = find_allergen_columns(df)
    extracted: Set[str] = set()

    for col in allergen_cols:
        col_values = df[col].dropna().astype(str).str.strip()
        bool_markers = {"yes", "no", "true", "false", "1", "0", "nan"}
        unique_lower  = set(col_values.str.lower().unique())

        if unique_lower.issubset(bool_markers | {""}):
            # Pattern B — boolean column: derive allergen name from column header
            col_clean = normalize(col)
            # Strip generic prefixes like "allergen ", "contains ", etc.
            for prefix in ("allergen", "contains", "allergy"):
                col_clean = col_clean.replace(prefix, "").strip()
            if col_clean and len(col_clean) >= 3:
                extracted.add(col_clean)
        else:
            # Pattern A — free-text column: each cell may be a comma-separated list
            for cell in col_values:
                parts = re.split(r'[,;/|]', cell)
                for part in parts:
                    token = normalize(part)
                    if token and len(token) >= 3 and token not in bool_markers:
                        extracted.add(token)

    return extracted


# ---------------------------------------------------------------------------
# Step 5 — Build, deduplicate, and sort
# ---------------------------------------------------------------------------
def build() -> List[str]:
    # Always start from the seed list
    all_allergens: Set[str] = set(SEED_ALLERGENS)

    # Try to enrich from Kaggle CSV
    try:
        df = load_raw()
        kaggle_allergens = extract_allergens_from_df(df)
        print(f"\n  Allergens extracted from dataset: {len(kaggle_allergens)}")
        all_allergens |= kaggle_allergens
    except FileNotFoundError as e:
        print(f"\n[WARNING] {e}")
        print("  Building from seed list only.")

    # Remove empty values
    all_allergens = {a for a in all_allergens if a and len(a) >= 3}

    # Sort for consistent, human-readable output
    sorted_allergens = sorted(all_allergens)
    print(f"\n  Total unique allergens after deduplication: {len(sorted_allergens)}")

    return sorted_allergens


# ---------------------------------------------------------------------------
# Step 6 — Save
# ---------------------------------------------------------------------------
def save(allergens: List[str]) -> None:
    # Save processed clean JSON
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(allergens, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved processed file:\n    {OUT_FILE}")

    # Also update the live allergens.json used by allergen_detector.py
    with open(LIVE_DB_FILE, "w", encoding="utf-8") as f:
        json.dump(allergens, f, indent=4, ensure_ascii=False)
    print(f"  Updated live allergen DB:\n    {LIVE_DB_FILE}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("NutriScan AI — Build Allergen Dataset")
    print("=" * 60)

    allergens = build()
    save(allergens)

    # Preview
    print("\nSample output (first 15 entries):")
    for item in allergens[:15]:
        print(f"  - {item}")

    print("\nDone.")
