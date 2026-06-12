from pathlib import Path

import cv2
import numpy as np
import torch

EMOTIONS = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "neutral",
    5: "sad",
    6: "surprise",
}

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model_emotion.pt"
_model = torch.jit.load(str(MODEL_PATH), map_location="cpu")
_model.eval()

_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def detect_faces(image_bgr: np.ndarray):
    """Return detected face boxes as (x, y, w, h)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return _face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=5,
        minSize=(30, 30),
    )


def preprocess_face(face_bgr: np.ndarray) -> torch.Tensor:
    """Convert a BGR face crop to the 1x3x48x48 tensor expected by the model."""
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_rgb = cv2.resize(face_rgb, (48, 48))
    arr = face_rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def predict_emotion(face_bgr: np.ndarray):
    """Return probability percentages and the dominant emotion for one face crop."""
    tensor = preprocess_face(face_bgr)
    with torch.no_grad():
        logits = _model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy() * 100
    dominant_idx = int(np.argmax(probs))
    return probs, EMOTIONS[dominant_idx]


def detect_emotions(image_bgr: np.ndarray):
    """Detect faces and classify each face emotion."""
    detections = []
    for x, y, w, h in detect_faces(image_bgr):
        face = image_bgr[y : y + h, x : x + w]
        probs, dominant = predict_emotion(face)
        detections.append(
            {
                "box": (int(x), int(y), int(w), int(h)),
                "dominant": dominant,
                "probabilities": {EMOTIONS[i]: float(probs[i]) for i in range(len(EMOTIONS))},
            }
        )
    return detections


def draw_predictions(image_bgr: np.ndarray):
    """Draw face boxes and emotion labels on a copy of the image."""
    output = image_bgr.copy()
    detections = detect_emotions(image_bgr)

    if not detections:
        cv2.putText(
            output,
            "NO FACE DETECTED",
            (30, 60),
            cv2.FONT_HERSHEY_DUPLEX,
            1.2,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        return output, detections

    for item in detections:
        x, y, w, h = item["box"]
        label = item["dominant"]
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            output,
            label,
            (x, max(25, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return output, detections
