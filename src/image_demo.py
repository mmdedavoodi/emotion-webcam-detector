import argparse
from pathlib import Path

import cv2

from emotion_detector import draw_predictions


def main():
    parser = argparse.ArgumentParser(description="Run emotion detection on one image.")
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--output", default="output.png", help="Path to save annotated image")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    annotated, detections = draw_predictions(image)
    cv2.imwrite(args.output, annotated)
    print(f"Detections: {detections}")
    print(f"Saved: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
