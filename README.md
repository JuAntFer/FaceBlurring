# Face Blur Project 🕶️  

This project provides multiple approaches to **automatically detect and blur faces** in images or video streams, using **MediaPipe** and **YOLOv8**.  

## Features  
- 📷 **Image-based face blurring (MediaPipe)** → `main_mp.py`  
- 🎥 **Real-time webcam face blurring (MediaPipe)** → `main_video.py`  
- 🤖 **YOLOv8-based face blurring (more robust)** → `main_yolo.py`  
- 💾 Automatically saves blurred results in `./output/`  

---

## Installation  

1. Clone this repository 
2. Create a virtual environment (recommended)
3. Install dependencies: pip install -r requirements.txt

## Usage
1️⃣ Blur faces in a static image (MediaPipe) : python main_mp.py
Input: ./data/testImage.jpg
Output: ./output/blurred_testImage_mp.png

2️⃣ Real-time face blurring with webcam (MediaPipe) : python main_video.py
Opens your default webcam.
Press q to quit.
Saves a snapshot as ./output/blurred_snapshot.png.

3️⃣ Face blurring with YOLOv8 (Robust, deep learning-based) : python main_yolo.py
Input: ./data/testImage.jpg
Output: ./output/blurred_testImage_yolo.png