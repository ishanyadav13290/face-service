import os
import uuid
from deepface import DeepFace

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

def save_temp_image(file):
    """Save uploaded file to a temp path, return that path"""
    ext = file.filename.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4()}.{ext}"
    path = os.path.join(UPLOAD_DIR, filename)
    file.save(path)
    return path

def cleanup(paths:list):
    """Delete temp files after processing"""
    for path in paths:
        if os.path.exists(path):
            os.remove(path)

def verify_faces(img1_path: str, img2_path: str):
    """
    Core logic:
    1. Anti-spoofing check on images
    2. Face match check
    Returns a result dict
    """
    result = {
        "match": False,
        "confidence": 0,
        "img1_real":False,
        "img2_real":False,
        "error": None,
    }

    try:
        # --- Anti-Spoofing Check ---
        # DeepFace chekcs if a face is a face in the image is a real (live) face
        # or a spoofed face (e.g. a photo, a mask, a printout, etc.)
        spoof1 = DeepFace.extract_faces(
            img_path=img1_path,
            anti_spoofing=True
        )
        spoof2 = DeepFace.extract_faces(
            img_path=img2_path,
            anti_spoofing=True
        )

        # extract_faces returns a list of face objects
        # Each face has an "is_real" boolean when anti_spoofing=True
        result["img1_real"] = all(face.get("is_real", False) for face in spoof1)
        result["img2_real"] = all(face.get("is_real", False) for face in spoof2)

        if not result["img1_real"] or not result["img2_real"]:
            result["error"] = "One or both images failed anti-spoofing check."
            return result

        # --- Face Verification ---
        verification = DeepFace.verify(
            img1_path=img1_path,
            img2_path=img2_path,
            model_name="Facenet512",
            detector_backend="retinaface",
            enforce_detection=True,
        )

        result["match"] = verification["verified"]
        # Convert distance to a human-readable confidence %
        distance = verification["distance"]
        threshold = verification["threshold"]
        confidence = max(0, round((1 - distance / threshold) * 100, 2))
        result["confidence"] = min(confidence, 100)

    except ValueError as e:
        error_message = str(e)
        if "install torch" in error_message.lower():
            result["error"] = (
                "PyTorch is required for anti-spoofing. "
                "Install it with `pip install torch` and restart the service."
            )
        else:
            result["error"] = f"Face not detected: {error_message}"
    except Exception as e:
        result["error"] = str(e)

    return result