from typing import List
from .ingredient_corrector import split_ingredients, correct_ingredients

def parse_ingredients(text: str) -> List[str]:
    """
    Parses a list of ingredients from raw OCR text with fuzzy correction.
    
    Processing Steps:
    1. Robust splitting by common delimiters.
    2. Fuzzy matching against clean ingredient dictionary.
    3. Deduplication and confidence filtering.

    Args:
        text (str): Raw string output from the OCR engine.

    Returns:
        List[str]: A list of corrected, lowercase ingredient strings.
    """
    if not text:
        return []

    # 1. Robust splitting (handles commas, newlines, semicolons)
    raw_tokens = split_ingredients(text)
    
    # 2. Fuzzy Correction
    # This step fixes common OCR errors like "com syrup" -> "corn syrup"
    correction_results = correct_ingredients(raw_tokens, threshold=80)
    
    # 3. Extract final list (already deduplicated by corrector)
    ingredients = [res["corrected"] for res in correction_results]

    return ingredients

if __name__ == "__main__":
    # Example usage
    sample_ocr = """
    Brand Name Cereal
    INGREDIENTS: Whole Grain Oats, Sugar, Corn Starch, Honey, Salt, 
    Tripotassium Phosphate, Natural Almond Flavor. 
    CONTAINS ALMOND INGREDIENTS.
    Distributed by General Mills.
    """
    
    parsed = parse_ingredients(sample_ocr)
    print("--- Parsed Ingredients ---")
    for i, ing in enumerate(parsed, 1):
        print(f"{i}. {ing}")
