import cv2
import numpy as np
import os

def deskew(image):
    """Detects text skew and rotates the image to straighten it."""
    coords = np.column_stack(np.where(image > 0))
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def get_perspective_transform(image, debug=False):
    """Detects the largest rectangular contour and applies perspective transform."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blur, 75, 200)

    # Find contours
    cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            # Found a quadrilateral
            pts = approx.reshape(4, 2)
            # Sort points: top-left, top-right, bottom-right, bottom-left
            rect = np.zeros((4, 2), dtype="float32")
            s = pts.sum(axis=1)
            rect[0] = pts[np.argmin(s)]
            rect[2] = pts[np.argmax(s)]
            diff = np.diff(pts, axis=1)
            rect[1] = pts[np.argmin(diff)]
            rect[3] = pts[np.argmax(diff)]

            (tl, tr, br, bl) = rect
            widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
            widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
            maxWidth = max(int(widthA), int(widthB))

            heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
            heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
            maxHeight = max(int(heightA), int(heightB))

            dst = np.array([
                [0, 0],
                [maxWidth - 1, 0],
                [maxWidth - 1, maxHeight - 1],
                [0, maxHeight - 1]], dtype="float32")

            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
            return warped
    
    return image # Return original if no quad found

def preprocess_image(image_path: str, debug=False) -> np.ndarray:
    """
    Advanced preprocessing pipeline for maximized OCR accuracy.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at path: {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Unable to read image at path: {image_path}")

    # 1. Perspective Correction (if angled)
    image = get_perspective_transform(image)

    # 2. Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 3. Bilateral Filter (Noise reduction + Edge preservation)
    bilateral = cv2.bilateralFilter(gray, 9, 75, 75)

    # 4. CLAHE (Contrast Enhancement)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast = clahe.apply(bilateral)

    # 5. Adaptive Thresholding
    threshold = cv2.adaptiveThreshold(
        contrast, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )

    # 6. Morphological Opening (Remove small noise)
    kernel = np.ones((2, 2), np.uint8)
    opening = cv2.morphologyEx(threshold, cv2.MORPH_OPEN, kernel)

    # 7. Deskewing
    deskewed = deskew(opening)

    # 8. Resize (2x upscaling for small text)
    resized = cv2.resize(deskewed, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    if debug:
        # Save intermediate steps for analysis
        cv2.imwrite("debug_1_gray.jpg", gray)
        cv2.imwrite("debug_2_threshold.jpg", threshold)
        cv2.imwrite("debug_3_final.jpg", resized)

    return resized

if __name__ == "__main__":
    # Test harness
    test_path = "testing/test_noisy_label.jpg"
    if os.path.exists(test_path):
        try:
            result = preprocess_image(test_path, debug=True)
            cv2.imwrite("preprocessed_advanced.jpg", result)
            print("Successfully preprocessed image with advanced pipeline.")
        except Exception as e:
            print(f"Error: {e}")
