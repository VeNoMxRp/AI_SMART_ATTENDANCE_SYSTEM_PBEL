
import cv2
import os

DATASET_DIR = "dataset"
FACE_CASCADE_PATH = (
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
NUM_SAMPLES = 100


def save_uploaded_faces(person_code, name, uploaded_files):
    """Detect and save face images uploaded by the browser."""

    face_detector = cv2.CascadeClassifier(FACE_CASCADE_PATH)

    if face_detector.empty():
        raise RuntimeError("Could not load the face detection model.")

    # Prevent directory traversal through form inputs.
    if any(x in person_code + name for x in ("/", "\\", "..")):
        raise ValueError("Invalid person code or name.")

    person_dir = os.path.join(
        DATASET_DIR, f"{person_code}_{name}"
    )
    os.makedirs(person_dir, exist_ok=True)

    count = 0

    for uploaded_file in uploaded_files:
        if count >= NUM_SAMPLES:
            break

        image_bytes = uploaded_file.read()
        if not image_bytes:
            continue

        import numpy as np

        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(50, 50)
        )

        # Only save frames containing exactly one face.
        if len(faces) != 1:
            continue

        x, y, w, h = faces[0]

        face_img = gray[y:y + h, x:x + w]
        face_img = cv2.resize(face_img, (200, 200))

        count += 1

        img_path = os.path.join(
            person_dir, f"img_{count}.jpg"
        )

        if not cv2.imwrite(img_path, face_img):
            raise RuntimeError("Could not save face image.")

    if count == 0:
        raise RuntimeError(
            "No face detected. Check lighting and camera position."
        )

    return count


# Original local webcam functionality
def capture_faces(person_code, name, num_samples=NUM_SAMPLES,
                  camera_index=0):

    face_detector = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    cam = cv2.VideoCapture(camera_index)

    if not cam.isOpened():
        raise RuntimeError(
            "Could not open webcam. Check camera index / permissions."
        )

    person_dir = os.path.join(
        DATASET_DIR, f"{person_code}_{name}"
    )
    os.makedirs(person_dir, exist_ok=True)

    count = 0

    while count < num_samples:
        ret, frame = cam.read()

        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=5
        )

        for (x, y, w, h) in faces:
            count += 1

            face_img = gray[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, (200, 200))

            cv2.imwrite(
                os.path.join(person_dir, f"img_{count}.jpg"),
                face_img
            )

            break

        cv2.imshow("Capturing Faces - Press Q to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()

    return count


if __name__ == "__main__":
    p_code = input("Enter person ID: ").strip()
    p_name = input("Enter full name: ").strip()

    capture_faces(p_code, p_name)
