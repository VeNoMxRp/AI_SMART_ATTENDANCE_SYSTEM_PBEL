
"""
recognize.py
------------
Face recognition helpers for browser-based attendance scanning.
The browser captures webcam frames and sends them to Flask.
"""

import cv2
import os
import json
import numpy as np

TRAINER_FILE = os.path.join("trainer", "trainer.yml")
LABELS_FILE = os.path.join("trainer", "labels.json")
FACE_CASCADE_PATH = (
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

CONFIDENCE_THRESHOLD = 70

_cached_recognizer = None
_cached_label_map = None
_cached_model_signature = None


def load_model():
    """Load the trained LBPH model and its label map."""
    if not os.path.exists(TRAINER_FILE) or not os.path.exists(LABELS_FILE):
        raise RuntimeError("Model not found. Please train the model first.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINER_FILE)

    with open(LABELS_FILE, "r", encoding="utf-8") as file:
        raw_labels = json.load(file)

    label_map = {int(key): value for key, value in raw_labels.items()}

    return recognizer, label_map


def get_cached_model():
    """Load the model once and reload it if the model files change."""
    global _cached_recognizer
    global _cached_label_map
    global _cached_model_signature

    if not os.path.exists(TRAINER_FILE) or not os.path.exists(LABELS_FILE):
        raise RuntimeError("Model not found. Please train the model first.")

    signature = (
        os.path.getmtime(TRAINER_FILE),
        os.path.getmtime(LABELS_FILE),
    )

    if (
        _cached_recognizer is None
        or _cached_label_map is None
        or signature != _cached_model_signature
    ):
        _cached_recognizer, _cached_label_map = load_model()
        _cached_model_signature = signature

    return _cached_recognizer, _cached_label_map


def check_duplicate_face(
    new_person_code,
    dataset_folder,
    match_ratio_cutoff=0.5
):
    """Check newly captured face images against the trained model."""
    try:
        recognizer, label_map = get_cached_model()
    except RuntimeError:
        return None

    if not os.path.isdir(dataset_folder):
        return None

    votes = {}
    total_checked = 0

    for img_name in os.listdir(dataset_folder):
        img_path = os.path.join(dataset_folder, img_name)

        face_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if face_img is None:
            continue

        total_checked += 1

        label_id, confidence = recognizer.predict(face_img)

        if confidence < CONFIDENCE_THRESHOLD and label_id in label_map:
            existing_code = label_map[label_id]["person_code"]

            if existing_code != new_person_code:
                votes[existing_code] = votes.get(existing_code, 0) + 1

    if not votes or total_checked == 0:
        return None

    best_code, best_votes = max(
        votes.items(),
        key=lambda item: item[1]
    )

    if best_votes / total_checked >= match_ratio_cutoff:
        return best_code

    return None


def recognize_frame(image_bytes):
    """
    Decode one browser-uploaded image and return recognized faces.

    Each result contains person_code, name, confidence and bounding box.
    This function does not mark attendance; app.py handles that.
    """
    if not image_bytes:
        raise ValueError("No image data received.")

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if frame is None:
        raise ValueError("Could not read the camera image.")

    recognizer, label_map = get_cached_model()

    face_detector = cv2.CascadeClassifier(FACE_CASCADE_PATH)

    if face_detector.empty():
        raise RuntimeError("Could not load the OpenCV face detector.")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5
    )

    results = []

    for (x, y, w, h) in faces:
        face_img = gray[y:y + h, x:x + w]
        face_img = cv2.resize(face_img, (200, 200))

        label_id, confidence = recognizer.predict(face_img)

        if confidence < CONFIDENCE_THRESHOLD and label_id in label_map:
            person_data = label_map[label_id]

            results.append({
                "recognized": True,
                "person_code": person_data["person_code"],
                "name": person_data["name"],
                "confidence": round(float(confidence), 2),
                "box": [int(x), int(y), int(w), int(h)]
            })
        else:
            results.append({
                "recognized": False,
                "name": "Unknown",
                "confidence": round(float(confidence), 2),
                "box": [int(x), int(y), int(w), int(h)]
            })

    return results
