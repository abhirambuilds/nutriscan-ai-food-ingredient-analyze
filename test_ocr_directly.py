import cv2
import pytesseract
import os
import numpy as np

# Tesseract Configuration
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def test_ocr():
    image_path = r"c:\Projects\nutriscan-ai-food-ingredient-analyze\testing\test_clean_label.jpg"
    print(f"Loading image: {image_path}")
    
    if not os.path.exists(image_path):
        print("Error: Image not found.")
        return

    img = cv2.imread(image_path)
    if img is None:
        print("Error: Could not read image.")
        return

    # Basic preprocessing
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

    print("Running Tesseract...")
    try:
        text = pytesseract.image_to_string(thresh, timeout=10)
        print("--- OCR Result ---")
        print(text[:500])
        print("------------------")
    except Exception as e:
        print(f"OCR Failed or Timed out: {e}")

if __name__ == "__main__":
    test_ocr()
