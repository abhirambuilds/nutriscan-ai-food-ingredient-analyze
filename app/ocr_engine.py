import pytesseract
import numpy as np
import re
import os

# Tesseract Configuration (Required for Windows)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def clean_ocr_text(text: str) -> str:
    """
    Cleans extracted OCR text: removes line breaks, special characters, 
    normalizes spaces, and converts to lowercase.
    """
    # Remove line breaks and replace with spaces
    text = text.replace('\n', ' ')
    
    # Remove special characters but keep commas and alphanumeric
    text = re.sub(r'[^a-zA-Z0-9, ]', '', text)
    
    # Normalize spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text.lower()

def extract_ingredients_section(text: str) -> str:
    """
    Extracts only the 'Ingredients' section from the full OCR text.
    Handles boundaries with other sections like 'Guaranteed Analysis' or 'Nutrition Facts'.
    """
    text_lower = text.lower()
    
    # Find start index of "ingredients"
    start_match = re.search(r'ingredients[:\s]', text_lower)
    if not start_match:
        return text # Return full text if keyword not found
    
    start_idx = start_match.end()
    
    # Look for common following sections to define the end
    end_keywords = [
        "guaranteed analysis", "nutrition facts", "distributed by", 
        "manufactured for", "calorie content", "caution", "storage"
    ]
    
    end_idx = len(text)
    for kw in end_keywords:
        match = re.search(kw, text_lower[start_idx:])
        if match:
            end_idx = min(end_idx, start_idx + match.start())
            
    return text[start_idx:end_idx].strip()

def extract_text(image: np.ndarray, psm: int = 6) -> str:
    """
    Extracts text from a preprocessed image using Tesseract with optimized settings.
    
    Args:
        image (np.ndarray): Preprocessed image.
        psm (int): Page Segmentation Mode. Default 6 (Assume a single uniform block of text).
                   Use 4 for more sparse/dense columns.

    Returns:
        str: Cleaned extracted ingredients text.
    """
    # OEM 3: LSTM engine (Default/Best)
    config = f'--oem 3 --psm {psm}'
    
    raw_text = pytesseract.image_to_string(image, config=config)
    
    # Clean and isolate the ingredients section
    processed_text = clean_ocr_text(raw_text)
    ingredients_only = extract_ingredients_section(processed_text)
    
    return ingredients_only

if __name__ == "__main__":
    import cv2
    sample_path = "preprocessed_advanced.jpg"
    if os.path.exists(sample_path):
        img = cv2.imread(sample_path)
        text = extract_text(img)
        print("--- Isolated Ingredients ---")
        print(text)
        print("----------------------------")
