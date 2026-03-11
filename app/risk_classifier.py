import json
import os
import joblib
from typing import List, Dict

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RISK_DB_PATH = os.path.join(BASE_DIR, "..", "datasets", "ingredient_risk.json")
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "ingredient_classifier.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "..", "models", "vectorizer.pkl")
LABEL_ENCODER_PATH = os.path.join(BASE_DIR, "..", "models", "label_encoder.pkl")

# Global variables for the model
_clf = None
_vectorizer = None
_le = None

def _load_model():
    """Lazy load the ML model and vectorizer."""
    global _clf, _vectorizer, _le
    if _clf is None:
        if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH) and os.path.exists(LABEL_ENCODER_PATH):
            _clf = joblib.load(MODEL_PATH)
            _vectorizer = joblib.load(VECTORIZER_PATH)
            _le = joblib.load(LABEL_ENCODER_PATH)
        else:
            print(f"Warning: Model files not found at {MODEL_PATH}. Prediction may fail.")

def load_risk_data(file_path: str = RISK_DB_PATH) -> Dict[str, str]:
    """Loads ingredient risk levels from the JSON database."""
    if not os.path.exists(file_path):
        return {}
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def classify_risk(ingredients: List[str]) -> Dict[str, str]:
    """
    Rule-based risk classification using the JSON database.
    """
    risk_db = load_risk_data()
    classification = {}
    for ingredient in ingredients:
        ing_lower = ingredient.lower()
        if ing_lower in risk_db:
            classification[ingredient] = risk_db[ing_lower]
        else:
            for item, level in risk_db.items():
                if item.lower() in ing_lower:
                    classification[ingredient] = level
                    break
    return classification

def predict_risk(ingredients: List[str]) -> Dict[str, str]:
    """
    ML-based risk classification using the trained RandomForest model.
    """
    if not ingredients:
        return {}
    
    _load_model()
    if _clf is None or _vectorizer is None or _le is None:
        # Fallback to rule-based if model is unavailable
        return classify_risk(ingredients)

    try:
        # Vectorize
        X = _vectorizer.transform(ingredients)
        # Predict
        y_encoded = _clf.predict(X)
        # Decode labels
        y_labels = _le.inverse_transform(y_encoded)
        
        return dict(zip(ingredients, y_labels))
    except Exception as e:
        print(f"ML Prediction Error: {e}")
        return classify_risk(ingredients)

if __name__ == "__main__":
    # Test
    test_ingredients = ["sugar", "salt", "citric acid", "unknown synthetic chemical", "organic palm oil"]
    print("Rule-based Classification:")
    print(classify_risk(test_ingredients))
    print("\nML-based Prediction:")
    print(predict_risk(test_ingredients))
