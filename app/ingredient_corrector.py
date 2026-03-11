import json
import os
import re
from typing import List, Dict, Union
from rapidfuzz import process, fuzz

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DICTIONARY_PATH = os.path.join(BASE_DIR, "..", "datasets", "processed", "ingredients_clean.json")

# Global variable for dictionary
_ingredient_dict = None

def _load_dictionary():
    """Lazy load the ingredient dictionary."""
    global _ingredient_dict
    if _ingredient_dict is None:
        if os.path.exists(DICTIONARY_PATH):
            with open(DICTIONARY_PATH, "r", encoding="utf-8") as f:
                _ingredient_dict = json.load(f)
        else:
            print(f"Warning: Ingredient dictionary not found at {DICTIONARY_PATH}")
            _ingredient_dict = []

def clean_text(text: str) -> str:
    """Normalize text: lowercase, remove punctuation, remove extra spaces."""
    text = text.lower()
    # Remove punctuation except spaces
    text = re.sub(r'[^a-z0-9\s]', '', text)
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def split_ingredients(text: str) -> List[str]:
    """Robustly split ingredient text by comma, semicolon, or newline."""
    # Replace common separators with comma
    parts = re.split(r'[,\n;]', text)
    # Clean and filter
    ingredients = []
    for p in parts:
        cleaned = clean_text(p)
        if len(cleaned) >= 3:
            ingredients.append(cleaned)
    return ingredients

def correct_ingredients(ocr_ingredients: List[str], threshold: int = 80) -> List[Dict[str, Union[str, float]]]:
    """
    Corrects OCR spelling errors using fuzzy matching against a reference dictionary.
    Returns a list of dictionaries with original, corrected, and confidence.
    """
    _load_dictionary()
    if not _ingredient_dict:
        return [{"original": ing, "corrected": ing, "confidence": 100} for ing in ocr_ingredients]

    results = []
    # Deduplicate input list while preserving order
    unique_ocr = list(dict.fromkeys(ocr_ingredients))

    for ing in unique_ocr:
        # Fuzzy match against dictionary
        match = process.extractOne(ing, _ingredient_dict, scorer=fuzz.WRatio)
        
        if match and match[1] >= threshold:
            results.append({
                "original": ing,
                "corrected": match[0],
                "confidence": round(float(match[1]), 2)
            })
        else:
            results.append({
                "original": ing,
                "corrected": ing,
                "confidence": 100.0 if not match else round(float(match[1]), 2)
            })
    
    return results

if __name__ == "__main__":
    # Test example
    test_ocr_list = [
        "com syrup",
        "cakium cascinate",
        "soy locithin",
        "sugar",
        "sugar" # Test deduplication
    ]
    
    corrected = correct_ingredients(test_ocr_list)
    print("--- Fuzzy Correction Results ---")
    for res in corrected:
        print(f"Original: {res['original']} -> Corrected: {res['corrected']} (Conf: {res['confidence']}%)")
