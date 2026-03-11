import requests
import os
import sys

API_URL = "http://127.0.0.1:8000/scan"
IMAGE_PATH = r"c:\Projects\nutriscan-ai-food-ingredient-analyze\testing\test_clean_label.jpg"

def test_backend():
    print(f"Testing backend at {API_URL} with image {IMAGE_PATH}")
    
    if not os.path.exists(IMAGE_PATH):
        print(f"Error: Image not found at {IMAGE_PATH}")
        return

    try:
        with open(IMAGE_PATH, "rb") as f:
            files = {"file": ("test_clean_label.jpg", f, "image/jpeg")}
            response = requests.post(API_URL, files=files, timeout=30)
            
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            print("Success!")
            print(response.json())
        else:
            print(f"Error Response: {response.text}")
            
    except Exception as e:
        print(f"Failed to connect: {e}")

if __name__ == "__main__":
    test_backend()
