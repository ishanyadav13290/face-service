import os
import uuid
import time
import cv2
from deepface import DeepFace


# Upload directory

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# Save uploaded image

def save_temp_image(file):
    ext = file.filename.rsplit(".", 1)[1].lower()

    filename = f"{uuid.uuid4()}.{ext}"
    path = os.path.join(UPLOAD_DIR, filename)

    file.save(path)

    return path



# Delete temporary files

def cleanup(paths: list):
    for path in paths:
        if path and os.path.exists(path):
            os.remove(path)



# Resize image for faster processing

def optimize_image(path):
    img = cv2.imread(path)

    if img is None:
        return

    h, w = img.shape[:2]

    max_size = 800

    if max(h, w) > max_size:

        scale = max_size / max(h, w)

        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(
            img,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA
        )

        cv2.imwrite(path, resized)



# Face Verification

def verify_faces(img1_path: str, img2_path: str):

    result = {
        "match": False,
        "confidence": 0,
        "img1_real": False,
        "img2_real": False,
        "error": None,
    }

    try:

        total_start = time.time()

        
        # Optimize image size
       
        optimize_image(img1_path)
        optimize_image(img2_path)

       
        # Anti-spoof image 1
       
        start = time.time()

        spoof1 = DeepFace.extract_faces(
            img_path=img1_path,
            anti_spoofing=True
        )

        print(
            f"[TIME] Anti-spoof image1: "
            f"{round(time.time() - start, 2)} sec"
        )

        
        # Anti-spoof image 2
      
        start = time.time()

        spoof2 = DeepFace.extract_faces(
            img_path=img2_path,
            anti_spoofing=True
        )

        print(
            f"[TIME] Anti-spoof image2: "
            f"{round(time.time() - start, 2)} sec"
        )

        result["img1_real"] = all(
            face.get("is_real", False)
            for face in spoof1
        )

        result["img2_real"] = all(
            face.get("is_real", False)
            for face in spoof2
        )

        if not result["img1_real"] or not result["img2_real"]:
            result["error"] = (
                "One or both images failed anti-spoofing check."
            )
            return result

        
        # Face verification
        
        start = time.time()

        verification = DeepFace.verify(
            img1_path=img1_path,
            img2_path=img2_path,
            model_name="ArcFace",
            detector_backend="yunet",
            enforce_detection=True,
        )

        print(
            f"[TIME] Verification: "
            f"{round(time.time() - start, 2)} sec"
        )

        result["match"] = verification["verified"]

        distance = verification["distance"]
        threshold = verification["threshold"]

        confidence = max(
            0,
            round((1 - distance / threshold) * 100, 2)
        )

        result["confidence"] = min(confidence, 100)

        print(
            f"[TIME] Total Request Time: "
            f"{round(time.time() - total_start, 2)} sec"
        )

    except ValueError as e:

        error_message = str(e)

        if "install torch" in error_message.lower():
            result["error"] = (
                "PyTorch is required for anti-spoofing. "
                "Install it using: pip install torch"
            )
        else:
            result["error"] = (
                f"Face not detected: {error_message}"
            )

    except Exception as e:
        result["error"] = str(e)

    return result