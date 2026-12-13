# Automatic Video Privacy Protection (Streamlit + YOLO11)

A simple, clean Streamlit application that automatically detects people in uploaded videos or a live webcam feed and blurs their face, upper head, and neck region while keeping the rest of the frame clear.

## Models Used

- **Person Detection**: **YOLO11n** (`models/yolo11n.pt`, COCO class `person`) with automatic OpenCV HOG fallback.
- **Face Detection**: **OpenCV YuNet** (`models/face_detection_yunet_2023mar.onnx`) inside each person's upper region plus a full-frame safety pass, with Haar cascade + upper-person-region fallback when a face is not visible.

## Features

- **Upload Video Tab**: Supports MP4, AVI, MOV, and MKV; processes every frame while preserving resolution and FPS; handles empty frames cleanly; provides built-in video preview and one-click MP4 download.
- **Live Camera Tab**: Real-time webcam privacy blurring with Start/Stop toggle and camera selector.
- **Sidebar Controls**: Switch between Gaussian Blur and Pixelation, adjust blur strength, and tune person detection confidence.

## Run

```bash
cd "/Users/bright/Desktop/2-2026/Deep Learning/Assignment3_Streamlit"
streamlit run app.py
```

## Run Tests

```bash
python3 -m unittest discover -s tests -v
```
