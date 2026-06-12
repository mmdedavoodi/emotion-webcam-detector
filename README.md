# Real-Time Facial Emotion Recognition with Webcam

A Python computer-vision project that detects faces with OpenCV and classifies facial emotion with a TorchScript PyTorch CNN model.

## Features

- Face detection using OpenCV Haar Cascade
- Emotion classification into 7 classes: angry, disgust, fear, happy, neutral, sad, surprise
- Webcam demo for real-time inference
- Image demo for testing single images
- Included TorchScript model for easy inference
- Cleaned Jupyter notebook for experimentation

## Project Structure

```text
.
├── assets/                 # Optional sample images
├── models/
│   └── model_emotion.pt    # TorchScript emotion model
├── notebooks/
│   └── Emotion_Detector_On_Real_Photos.ipynb
├── src/
│   ├── emotion_detector.py # Core face + emotion detection logic
│   ├── image_demo.py       # Run detection on one image
│   └── webcam_demo.py      # Run webcam demo
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run Webcam Demo

```bash
python src/webcam_demo.py
```

Press `q` to close the webcam window.

## Run Image Demo

```bash
python src/image_demo.py assets/dicaprio.png --output output.png
```

## Model

The model is a TorchScript CNN that receives a `1 x 3 x 48 x 48` image tensor and returns logits for 7 emotion classes.

## Notes

- Do not upload `__pycache__`, `.pyc` files, virtual environments, or compressed `.rar` backups.
- Replace sample images with images you own or images that have a clear license before publishing the repository publicly.
