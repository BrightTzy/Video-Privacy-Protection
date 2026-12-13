# Automatic Video Privacy Protection (Face & Head-to-Neck Blurring)

A simple Python web application built with **Streamlit**, **YOLO11**, and **OpenCV YuNet** that automatically detects people in uploaded videos or a live webcam feed and blurs their face, upper head, and neck while keeping the rest of the frame clear.

## Features

- **Upload Video**: Supports MP4, AVI, MOV, and MKV files. Processes the full video frame-by-frame while preserving original resolution and frame rate.
- **Live Camera**: Real-time webcam privacy blurring with Start/Stop toggle and low-latency streaming.
- **Multi-Person Detection**: Detects multiple people in each frame using **YOLO11n** (`yolo11n.pt`), with automatic OpenCV HOG fallback.
- **Face & Head-to-Neck Blurring**: Locates faces inside each person region using **OpenCV YuNet**, expands the blur region upward across the head and downward toward the neck, and falls back to the upper-person region when a face is not visible.
- **Customizable Blur**: Choose between **Gaussian Blur** and **Pixelate**, and adjust blur strength and detection confidence from the sidebar.
- **Preview & Download**: Preview the anonymized video directly in the browser and download it as an MP4 file.
- **Empty Frame Handling**: Frames with no detected people or faces pass through cleanly without errors.

## Project Structure

```text
Assignment3_Streamlit/
├── app.py                  # Streamlit web UI (Upload Video & Live Camera)
├── core/
│   ├── detector.py         # YOLO11n person detection + YuNet face detection
│   ├── blur.py             # Head-to-neck region estimation & selective blurring
│   └── video.py            # Video processing pipeline & threaded webcam reader
├── models/
│   ├── yolo11n.pt
│   └── face_detection_yunet_2023mar.onnx
├── tests/
│   └── test_core.py        # Unit tests
└── requirements.txt
```

## Installation

```bash
cd Assignment3_Streamlit
pip install -r requirements.txt
```

## Usage

Run the Streamlit app:

```bash
streamlit run app.py
```

1. Open the local URL shown in the terminal (usually `http://localhost:8501`).
2. Use the **Upload Video** tab to upload a video, click **Process Video**, preview the result, and download the anonymized MP4.
3. Or switch to the **Live Camera** tab and toggle **Start Live Camera** for real-time privacy blurring.

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
