import json
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "datasets", "processed", "ingredient_risk.json")
MODEL_PATH = os.path.join(BASE_DIR, "ingredient_classifier.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
LABEL_ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.pkl")

def train():
    print("=" * 60)
    print("NutriScan AI — Training Ingredient Risk Classifier")
    print("=" * 60)

    # 1. Load dataset
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Run build_risk_dataset.py first.")

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Convert dictionary to lists
    ingredients = list(data.keys())
    risks = list(data.values())

    df = pd.DataFrame({
        "ingredient": ingredients,
        "risk_level": risks
    })

    print(f"Dataset Size: {len(df)} entries")

    # 2. Vectorization (TF-IDF)
    print("Vectorizing ingredient names...")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), analyzer='char_wb')
    X = vectorizer.fit_transform(df["ingredient"])

    # 3. Label Encoding
    le = LabelEncoder()
    y = le.fit_transform(df["risk_level"])
    
    # Store labels for reference
    label_map = dict(zip(le.transform(le.classes_), le.classes_))
    print(f"Classes: {label_map}")

    # 4. Split dataset (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Train Model (RandomForest)
    print("Training RandomForestClassifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    # 6. Evaluate
    y_pred = clf.predict(X_test)
    print("\nModel Evaluation:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # 7. Save Model, Vectorizer, and LabelEncoder
    print(f"Saving model to {MODEL_PATH}...")
    joblib.dump(clf, MODEL_PATH)
    
    print(f"Saving vectorizer to {VECTORIZER_PATH}...")
    joblib.dump(vectorizer, VECTORIZER_PATH)
    
    print(f"Saving label encoder to {LABEL_ENCODER_PATH}...")
    joblib.dump(le, LABEL_ENCODER_PATH)

    print("\nTraining complete.")

if __name__ == "__main__":
    train()
