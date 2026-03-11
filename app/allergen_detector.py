import json
import os
from typing import List, Set

def load_allergens(file_path: str = None) -> List[str]:
    """
    Loads allergens from a JSON file.
    Default path is 'datasets/allergens.json' relative to this script.
    """
    if file_path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(base_dir, '..', 'datasets', 'allergens.json')

    if not os.path.exists(file_path):
        # Return a base list if file is missing, or raise error
        return ["milk", "eggs", "fish", "shellfish", "tree nuts", "peanuts", "wheat", "soybeans", "sesame"]

    with open(file_path, 'r') as f:
        return json.load(f)

def detect_allergens(ingredients: List[str]) -> List[str]:
    """
    Compares a list of ingredients against a known allergen database.
    
    Args:
        ingredients (List[str]): List of normalized ingredient strings.

    Returns:
        List[str]: List of detected allergens found in the ingredients.
    """
    all_allergens = load_allergens()
    detected = set()

    for ingredient in ingredients:
        ingredient_lower = ingredient.lower()
        for allergen in all_allergens:
            allergen_lower = allergen.lower()
            # Check if allergen is in the ingredient (e.g., "wheat flour" contains "wheat")
            # or if ingredient is a subtype of allergen.
            if allergen_lower in ingredient_lower:
                detected.add(allergen_lower)

    return sorted(list(detected))

if __name__ == "__main__":
    # Example usage
    test_ingredients = ["whole grain oats", "sugar", "wheat flour", "honey", "soy lecithin", "almond pieces"]
    found = detect_allergens(test_ingredients)
    print(f"Ingredients: {test_ingredients}")
    print(f"Detected Allergens: {found}")
    # Output should include: wheat, soybeans (if soy in list), almond
