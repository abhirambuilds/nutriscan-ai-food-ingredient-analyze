from fastapi import FastAPI, UploadFile, File, HTTPException
import shutil
import os
import uuid
from typing import List, Dict

# Import core modules
from .preprocess import preprocess_image
from .ocr_engine import extract_text
from .ingredient_parser import parse_ingredients
from .allergen_detector import detect_allergens
from .risk_classifier import predict_risk

app = FastAPI(
    title="NutriScan AI API",
    description="Analyze food ingredients, detect allergens, and classify health risks from label images."
)

# Ensure temp directory exists for uploads
TEMP_DIR = "temp_uploads"
os.makedirs(TEMP_DIR, exist_ok=True)

@app.get("/")
async def root():
    return {"message": "Welcome to NutriScan AI. Use /scan endpoint to analyze food labels."}

@app.post("/scan")
async def scan_food_label(file: UploadFile = File(...)):
    """
    Accepts a food label image, processes it, and returns extracted ingredients,
    detected allergens, and risk classifications.
    """
    # 1. Accept and validate image upload
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image.")

    # 2. Save temporarily with a unique name
    file_id = str(uuid.uuid4())
    temp_file_path = os.path.join(TEMP_DIR, f"{file_id}_{file.filename}")
    
    try:
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        print(f"[{file_id}] Processing image: {file.filename}")

        # 3. Call preprocess_image()
        try:
            print(f"[{file_id}] Step 1: Preprocessing...")
            processed_img = preprocess_image(temp_file_path)
            
            # 4. Call extract_text()
            print(f"[{file_id}] Step 2: OCR Extracting text...")
            raw_text = extract_text(processed_img)
            print(f"[{file_id}] OCR Raw Text: {raw_text[:100]}...")
            
            # 5. Parse ingredients
            print(f"[{file_id}] Step 3: Parsing ingredients...")
            ingredients = parse_ingredients(raw_text)
            print(f"[{file_id}] Ingredients: {ingredients}")
            
            # 6. Detect allergens
            print(f"[{file_id}] Step 4: Detecting allergens...")
            detected_allergens = detect_allergens(ingredients)
            
            # 7. Classify risk (ML-based)
            print(f"[{file_id}] Step 5: Predicting risk levels...")
            risk_mapping = predict_risk(ingredients)
            
            print(f"[{file_id}] Analysis complete.")
            
            # 8. Return JSON response
            return {
                "ingredients": ingredients,
                "allergens": detected_allergens,
                "risk_level": risk_mapping,
                "raw_text": raw_text
            }

        except Exception as e:
            print(f"[{file_id}] Error during processing: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Processing Error: {str(e)}")

    finally:
        # Cleanup: Remove temporary file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
