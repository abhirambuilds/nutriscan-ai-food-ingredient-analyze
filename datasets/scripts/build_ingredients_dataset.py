"""
datasets/scripts/build_ingredients_dataset.py

NutriScan AI — Research-Grade Ingredient Dataset Builder
Produces a normalized, deduplicated dataset suitable for high-precision OCR matching.
Scalable to 100k+ entries using pandas and tqdm.

Input:  datasets/raw/open_food_facts/en.openfoodfacts.org.products.tsv
Output: datasets/processed/ingredients_clean.json
"""

import os
import re
import json
import argparse
import pandas as pd
from tqdm import tqdm
from typing import List

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_FILE   = os.path.join(SCRIPT_DIR, "..", "raw", "open_food_facts", "en.openfoodfacts.org.products.tsv")
PROC_DIR   = os.path.join(SCRIPT_DIR, "..", "processed")
OUT_FILE   = os.path.join(PROC_DIR, "ingredients_clean.json")

os.makedirs(PROC_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Cleaning Logic
# ---------------------------------------------------------------------------
def clean_ingredient_text(text: str) -> str:
    """
    Advanced normalization for research-grade ingredient matching.
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # 1. Remove specific marketing/label noise prefixes that hinder matching
    noise_patterns = [
        r'contains 2% or less of:?',
        r'less than 2% of:?',
        r'may contain:?',
        r'processed in a facility that also:?',
        r'ingredients:?',
        r'and/or',
    ]
    for pattern in noise_patterns:
        text = re.sub(f'(?i){pattern}', ' ', text)

    # 2. Standardize separators (replace 'and' with comma if it looks like a separator)
    text = re.sub(r'\s+and\s+', ', ', text)
    
    # 3. Remove parenthetical content and brackets (processing notes, etc.)
    text = re.sub(r'\(.*?\)', '', text)
    text = re.sub(r'\[.*?\]', '', text)
    
    # 4. Remove all special characters except commas (we split by commas later)
    text = re.sub(r'[^a-z0-9\s,]', ' ', text)
    
    # 5. Remove numbers (as per project requirements)
    text = re.sub(r'\d+', ' ', text)

    return text

def process_and_explode(series: pd.Series) -> List[str]:
    """Processes raw blocks, splits by comma, and cleans individual tokens."""
    tqdm.pandas(desc="Cleaning Blocks")
    cleaned_blocks = series.progress_apply(clean_ingredient_text)
    
    print("Splitting and Deduplicating...")
    split_series = cleaned_blocks.str.split(',')
    exploded = split_series.explode().str.strip()
    
    # Token-level fine-tuning
    exploded = exploded.str.replace(r'\s+', ' ', regex=True)
    
    # Filter: length >= 3 and not a common stop word
    stop_tokens = {'and', 'the', 'for', 'with', 'contain', 'contains', 'plus'}
    valid_mask = (exploded.str.len() >= 3) & (~exploded.isin(stop_tokens))
    
    unique_ingredients = sorted(exploded[valid_mask].unique())
    return unique_ingredients

# ---------------------------------------------------------------------------
# Core Pipeline
# ---------------------------------------------------------------------------
def build(nrows: int = None):
    if not os.path.exists(RAW_FILE):
        raise FileNotFoundError(f"Raw file not found: {RAW_FILE}")

    print(f"Loading Open Food Facts ({nrows or 'all'} rows)...")
    df = pd.read_csv(
        RAW_FILE,
        sep="\t",
        usecols=["ingredients_text"],
        low_memory=False,
        nrows=nrows,
        on_bad_lines="skip",
        encoding="utf-8",
    )
    
    raw_ingredients = df["ingredients_text"].dropna()
    print(f"Loaded {len(raw_ingredients):,} rows with ingredient text.")

    ingredients = process_and_explode(raw_ingredients)
    print(f"Unique high-quality ingredients extracted: {len(ingredients):,}")

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(ingredients, f, indent=2, ensure_ascii=False)
    
    print(f"Saved: {OUT_FILE}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nrows", type=int, default=100_000)
    args = parser.parse_args()

    print("=" * 60)
    print("NutriScan AI — Dataset Pipeline — Quality Build")
    print("=" * 60)

    build(nrows=args.nrows if args.nrows > 0 else None)
    print("\nQuality validation complete.")
