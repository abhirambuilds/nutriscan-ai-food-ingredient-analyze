# NutriScan — AI Powered Food Ingredient Analyzer

![Python](https://img.shields.io/badge/Python-3.10-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

NutriScan is an **AI-powered food ingredient analysis system** developed as part of a **government-supported research initiative focused on improving consumer awareness about food ingredients, allergens, and health risks**.

⚠️ **Project Development Timeline**

This project represents an **early-stage research prototype**.
The **initial version required approximately 2 months of development**, including:

* Dataset research and preparation
* Computer Vision preprocessing
* OCR optimization
* Ingredient parsing and correction
* Machine Learning risk classification
* Backend API development
* UI prototype creation

The system will continue evolving as part of the broader research effort.

---

# 🚀 Project Overview

Food labels often contain complex ingredient lists that are difficult for consumers to interpret.

NutriScan solves this problem by automatically analyzing ingredient labels and extracting meaningful insights using **Artificial Intelligence, Computer Vision, and Natural Language Processing**.

The system:

1. Scans food label images
2. Extracts text using OCR
3. Identifies ingredients
4. Detects allergens
5. Classifies ingredient health risk levels

---

# 🧠 Core Technology Stack

| Technology     | Role                             |
| -------------- | -------------------------------- |
| OpenCV         | Image preprocessing              |
| Tesseract OCR  | Text extraction from food labels |
| RapidFuzz      | Fuzzy correction for OCR errors  |
| NLP Processing | Ingredient normalization         |
| Scikit-Learn   | Machine Learning risk classifier |
| FastAPI        | REST API backend                 |
| Streamlit      | Interactive UI dashboard         |

---

# 🧪 Test Case Demonstrations

Below are **three real test cases** used to validate the system.

Each test case shows:

1️⃣ Input food label image
2️⃣ System analysis output

---

# 📷 Test Case 1 — Clean Ingredient Label

### Input Image

![Test Case 1](testing/test_clean_label.jpg)

### System Output

![Output Case 1](demo/output_test1.png)

This example represents a **clean ingredient list** with minimal visual noise.

---

# 📷 Test Case 2 — Dense Ingredient List

### Input Image

![Test Case 2](testing/test_dense_label.jpg)

### System Output

![Output Case 2](demo/output_test2.png)

This case tests the system's ability to parse **long and complex ingredient lists**.

---

# 📷 Test Case 3 — Angled Packaging Label

### Input Image

![Test Case 3](testing/test_noisy_label.jpg)

### System Output

![Output Case 3](demo/output_test3.png)

This scenario evaluates OCR performance on **real-world packaging photos with perspective distortion**.

---

# 📂 Repository Structure

```
nutriscan-ai-food-ingredient-analyzer
│
├── app/                        # Backend logic
│   ├── main.py
│   ├── preprocess.py
│   ├── ocr_engine.py
│   ├── ingredient_parser.py
│   ├── ingredient_corrector.py
│   ├── allergen_detector.py
│   └── risk_classifier.py
│
├── models/                     # Machine learning pipeline
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── ingredient_classifier.pkl
│   └── vectorizer.pkl
│
├── datasets/
│   ├── raw/                    # Raw Kaggle datasets
│   └── processed/              # Clean ingredient datasets
│
├── ui/
│   └── app.py                  # Streamlit dashboard
│
├── testing/                    # Input test images
│   ├── test_clean_label.jpg
│   ├── test_dense_label.jpg
│   └── test_noisy_label.jpg
│
├── demo/                       # Output screenshots
│   ├── output_test1.png
│   ├── output_test2.png
│   └── output_test3.png
│
├── requirements.txt
└── README.md
```

---

# 🏗️ System Architecture

```
Food Label Image
        │
        ▼
OpenCV Image Preprocessing
        │
        ▼
Tesseract OCR Text Extraction
        │
        ▼
Ingredient Parsing + Fuzzy Correction
        │
        ▼
Allergen Detection
        │
        ▼
Risk Classification (Machine Learning)
        │
        ▼
FastAPI Backend
        │
        ▼
Streamlit UI Dashboard
```

---

# 📊 Machine Learning Model

The system uses a **RandomForestClassifier** trained on ingredient datasets derived from:

* OpenFoodFacts dataset
* FDA food additives dataset
* Food ingredient allergen datasets

### Features

Ingredient text is converted to numeric vectors using **TF-IDF vectorization**.

### Risk Levels

```
LOW
MEDIUM
HIGH
```

---

# 📈 Model Performance

| Metric    | Score    |
| --------- | -------- |
| Accuracy  | **0.88** |
| Precision | **0.89** |
| Recall    | **0.88** |
| F1 Score  | **0.88** |

These results indicate strong performance for ingredient risk classification in early prototype testing.

---

# ⚙️ Installation

## Clone Repository

```
git clone https://github.com/abhirambuilds/nutriscan-ai-food-ingredient-analyze.git
cd nutriscan-ai-food-ingredient-analyze
```

---

## Create Virtual Environment

```
python -m venv venv
```

Activate environment

Windows

```
venv\Scripts\activate
```

---

## Install Dependencies

```
pip install -r requirements.txt
```

---

# 🔧 Install Tesseract OCR

Download from:

https://github.com/UB-Mannheim/tesseract/wiki

Typical installation path:

```
C:\Program Files\Tesseract-OCR\tesseract.exe
```

Update path in:

```
app/ocr_engine.py
```

---

# 🚦 Running the System

### Start Backend

```
uvicorn app.main:app --reload
```

API docs:

```
http://127.0.0.1:8000/docs
```

---

### Start UI

```
streamlit run ui/app.py
```

UI URL:

```
http://localhost:8501
```

---

# 📡 Example API Response

```json
{
 "ingredients": ["wheat flour","sugar","palm oil","lecithin"],
 "allergens": ["wheat","soy"],
 "risk_level": {
   "sugar": "high",
   "palm oil": "medium",
   "lecithin": "low"
 }
}
```

---

# 🔬 Research Context

NutriScan is being developed as part of a **government-supported research initiative exploring AI-driven food transparency tools**.

The goal is to create systems that can help consumers better understand:

* food ingredients
* allergens
* additive risks
* nutritional transparency

---

# 🚀 Future Improvements

* Mobile camera scanning
* Deep learning OCR models
* Ingredient explanation using LLMs
* Food nutrition scoring
* Cloud deployment

---

# ⚖️ License

Distributed under the **MIT License**.
