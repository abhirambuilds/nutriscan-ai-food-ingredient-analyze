"""
datasets/scripts/build_risk_dataset.py

NutriScan AI — Ingredient Risk Dataset Builder (Step 4)
Reads the FDA Indirect Food Additives dataset, classifies each additive by
risk level based on its additive class/category, and merges with a curated
seed risk map to produce a comprehensive JSON risk database.

Risk Classification Rules:
    HIGH   — Artificial sweeteners, Artificial colorants
    MEDIUM — Preservatives, Stabilizers, Emulsifiers, Flavor enhancers
    LOW    — Natural ingredients, GRAS substances, Vitamins, Minerals

Input:  datasets/raw/fda_food_additives/   (any CSV inside)
Output: datasets/processed/ingredient_risk.json
        datasets/ingredient_risk.json  ← updates the live risk DB used by the API

Usage:
    python datasets/scripts/build_risk_dataset.py
"""

import os
import re
import json
import pandas as pd
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
FDA_RAW_DIR  = os.path.join(SCRIPT_DIR, "..", "raw", "fda_food_additives")
PROC_DIR     = os.path.join(SCRIPT_DIR, "..", "processed")
OUT_FILE     = os.path.join(PROC_DIR, "ingredient_risk.json")
LIVE_DB_FILE = os.path.join(SCRIPT_DIR, "..", "ingredient_risk.json")  # used by risk_classifier.py

os.makedirs(PROC_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Risk Classification Rules
# Each tuple: (keyword_in_additive_class, risk_level)
# Rules are checked in order — first match wins.
# ---------------------------------------------------------------------------
CLASS_RULES: List[tuple] = [
    # HIGH risk classes
    ("artificial sweetener",    "high"),
    ("sweetener",               "high"),
    ("artificial color",        "high"),
    ("synthetic color",         "high"),
    ("color additive",          "high"),
    ("dye",                     "high"),
    ("bleaching agent",         "high"),
    ("prohibited",              "high"),
    ("banned",                  "high"),
    # MEDIUM risk classes
    ("preservative",            "medium"),
    ("antimicrobial",           "medium"),
    ("antifungal",              "medium"),
    ("stabilizer",              "medium"),
    ("emulsifier",              "medium"),
    ("thickener",               "medium"),
    ("flavor enhancer",         "medium"),
    ("flavoring agent",         "medium"),
    ("flavor",                  "medium"),
    ("humectant",               "medium"),
    ("firming agent",           "medium"),
    ("anticaking agent",        "medium"),
    ("anti-caking",             "medium"),
    ("leavening agent",         "medium"),
    ("processing aid",          "medium"),
    ("solvent",                 "medium"),
    # LOW risk classes
    ("natural",                 "low"),
    ("gras",                    "low"),
    ("generally recognized",    "low"),
    ("vitamin",                 "low"),
    ("mineral",                 "low"),
    ("nutrient",                "low"),
    ("dietary",                 "low"),
    ("antioxidant",             "low"),
    ("acidulant",               "low"),
    ("acidity regulator",       "low"),
]

# ---------------------------------------------------------------------------
# Curated seed risk map — comprehensive baseline always included.
# ---------------------------------------------------------------------------
SEED_RISK: Dict[str, str] = {
    # ── HIGH ─────────────────────────────────────────────────────────────
    "sugar":                        "high",
    "high fructose corn syrup":     "high",
    "corn syrup":                   "high",
    "fructose":                     "high",
    "dextrose":                     "high",
    "aspartame":                    "high",
    "saccharin":                    "high",
    "sucralose":                    "high",
    "acesulfame potassium":         "high",
    "sodium nitrite":               "high",
    "sodium nitrate":               "high",
    "potassium bromate":            "high",
    "partially hydrogenated oil":   "high",
    "trans fat":                    "high",
    "butylated hydroxyanisole":     "high",
    "bha":                          "high",
    "bht":                          "high",
    "propyl gallate":               "high",
    "red 40":                       "high",
    "yellow 5":                     "high",
    "yellow 6":                     "high",
    "blue 1":                       "high",
    "blue 2":                       "high",
    "green 3":                      "high",
    "titanium dioxide":             "high",
    "caramel coloring":             "high",
    "artificial colors":            "high",
    "artificial sweeteners":        "high",
    # ── MEDIUM ───────────────────────────────────────────────────────────
    "salt":                         "medium",
    "palm oil":                     "medium",
    "monosodium glutamate":         "medium",
    "msg":                          "medium",
    "maltodextrin":                 "medium",
    "carrageenan":                  "medium",
    "xanthan gum":                  "medium",
    "guar gum":                     "medium",
    "soy lecithin":                 "medium",
    "sodium benzoate":              "medium",
    "potassium sorbate":            "medium",
    "calcium propionate":           "medium",
    "disodium inosinate":           "medium",
    "disodium guanylate":           "medium",
    "refined flour":                "medium",
    "enriched flour":               "medium",
    "white flour":                  "medium",
    "vegetable oil":                "medium",
    "artificial flavor":            "medium",
    "natural flavor":               "medium",
    "modified starch":              "medium",
    "cellulose":                    "medium",
    "polysorbate 80":               "medium",
    "sodium aluminum phosphate":    "medium",
    # ── LOW ──────────────────────────────────────────────────────────────
    "water":                        "low",
    "olive oil":                    "low",
    "canola oil":                   "low",
    "sunflower oil":                "low",
    "whole grain":                  "low",
    "whole wheat":                  "low",
    "brown rice":                   "low",
    "oats":                         "low",
    "honey":                        "low",
    "maple syrup":                  "low",
    "citric acid":                  "low",
    "ascorbic acid":                "low",
    "lactic acid":                  "low",
    "vinegar":                      "low",
    "turmeric":                     "low",
    "cinnamon":                     "low",
    "black pepper":                 "low",
    "garlic":                       "low",
    "onion":                        "low",
    "spinach":                      "low",
    "broccoli":                     "low",
    "quinoa":                       "low",
    "flaxseed":                     "low",
    "chia seeds":                   "low",
    "tocopherol":                   "low",
    "vitamin c":                    "low",
    "vitamin e":                    "low",
    "riboflavin":                   "low",
    "niacin":                       "low",
    "folic acid":                   "low",
    "beta carotene":                "low",
    "lecithin":                     "low",
    "pectin":                       "low",
    "calcium carbonate":            "low",
}


# ---------------------------------------------------------------------------
# Step 1 — Normalize text
# ---------------------------------------------------------------------------
def normalize(text: str) -> str:
    """Converts text to clean lowercase with single spaces."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


# ---------------------------------------------------------------------------
# Step 2 — Classify by additive class string
# ---------------------------------------------------------------------------
def classify_by_class(additive_class: str) -> Optional[str]:
    """
    Applies the CLASS_RULES to determine a risk level from a class/category string.
    Returns None if no rule matches.
    """
    normalized = normalize(additive_class)
    for keyword, risk in CLASS_RULES:
        if keyword in normalized:
            return risk
    return None


# ---------------------------------------------------------------------------
# Step 3 — Load FDA dataset
# ---------------------------------------------------------------------------
def load_fda_dataset() -> pd.DataFrame:
    """Loads the first CSV found in the FDA raw directory."""
    if not os.path.isdir(FDA_RAW_DIR):
        return pd.DataFrame()

    csvs = [f for f in os.listdir(FDA_RAW_DIR) if f.lower().endswith(".csv")]
    if not csvs:
        return pd.DataFrame()

    path = os.path.join(FDA_RAW_DIR, csvs[0])
    print(f"  Loading FDA dataset from: {path}")
    df = pd.read_csv(path, on_bad_lines="skip", low_memory=False)
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    return df


# ---------------------------------------------------------------------------
# Step 4 — Extract risk map from FDA dataframe
# ---------------------------------------------------------------------------
def extract_risk_from_fda(df: pd.DataFrame) -> Dict[str, str]:
    """
    Identifies ingredient name and class columns, then applies classification rules.
    """
    if df.empty:
        return {}

    # Find substance/ingredient name column
    name_col = next(
        (c for c in df.columns if any(
            kw in c.lower() for kw in ["name", "substance", "ingredient", "chemical"]
        )), None
    )

    # Find additive class/use/category column
    class_col = next(
        (c for c in df.columns if any(
            kw in c.lower() for kw in ["class", "category", "use", "type", "function"]
        )), None
    )

    print(f"  Name column:  {name_col}")
    print(f"  Class column: {class_col}")

    if name_col is None:
        print("  [WARNING] Could not identify a substance name column — skipping FDA data.")
        return {}

    fda_risk: Dict[str, str] = {}
    for _, row in df.iterrows():
        name = normalize(str(row.get(name_col, "")))
        if not name or len(name) < 3:
            continue

        if class_col:
            risk = classify_by_class(str(row.get(class_col, "")))
        else:
            risk = None

        if risk:
            fda_risk[name] = risk

    print(f"  FDA entries classified: {len(fda_risk)}")
    return fda_risk


# ---------------------------------------------------------------------------
# Step 5 — Build combined risk map
# ---------------------------------------------------------------------------
def build() -> Dict[str, str]:
    print("=" * 60)
    print("NutriScan AI — Build Ingredient Risk Dataset")
    print("=" * 60)

    # Start with curated seed map
    risk_map = dict(SEED_RISK)
    print(f"\n  Seed entries: {len(risk_map)}")

    # Enrich from FDA dataset
    try:
        fda_df = load_fda_dataset()
        if not fda_df.empty:
            fda_risks = extract_risk_from_fda(fda_df)
            # Seed map takes priority; FDA fills gaps only
            merged = {**fda_risks, **risk_map}
            risk_map = merged
            print(f"  After FDA merge: {len(risk_map)} total entries")
        else:
            print("\n  [INFO] FDA raw data not found — using seed dataset only.")
            print("         Run download_datasets.py to fetch it.")
    except Exception as e:
        print(f"\n  [WARNING] FDA processing error: {e}")
        print("  Proceeding with seed dataset only.")

    # Sort by key for readable output
    sorted_risk = dict(sorted(risk_map.items()))

    # Distribution summary
    from collections import Counter
    dist = Counter(sorted_risk.values())
    print("\n  Risk level distribution:")
    for level in ["high", "medium", "low"]:
        print(f"    {level:>6}: {dist.get(level, 0)}")

    return sorted_risk


# ---------------------------------------------------------------------------
# Step 6 — Save
# ---------------------------------------------------------------------------
def save(risk_map: Dict[str, str]) -> None:
    # Save processed output
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(risk_map, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved processed file:\n    {OUT_FILE}")

    # Update live DB used by risk_classifier.py
    with open(LIVE_DB_FILE, "w", encoding="utf-8") as f:
        json.dump(risk_map, f, indent=4, ensure_ascii=False)
    print(f"  Updated live risk DB:\n    {LIVE_DB_FILE}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    risk_map = build()
    save(risk_map)

    # Preview
    print("\nSample output (first 10 entries):")
    for ing, risk in list(risk_map.items())[:10]:
        print(f"  {ing:<40} → {risk}")

    print("\nDone.")
