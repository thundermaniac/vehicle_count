# 🚗 Vehicle Detection & Wheel Counting using YOLOv8

This project uses **YOLOv8 (Ultralytics)** for real-time vehicle tracking and **secondary YOLO model inference** to detect and count vehicle wheels from cropped images within a specified **Region of Interest (ROI)** in a video.

---

## 📋 Features

- Real-time **object tracking** using YOLOv8  
- Detects **vehicles** and crops each vehicle entering a defined polygon ROI  
- Uses a **secondary YOLO model** to detect and count **wheels**  
- Combines original and annotated frames into a single video output  
- Automatically saves cropped vehicle images for inspection  

---

## 🧠 Workflow Overview

1. Load two YOLO models:
   - `model`: for general object detection (vehicles, persons, etc.)
   - `model2`: for fine-grained detection (e.g., counting wheels)
2. Open a video file and process it frame by frame.
3. Track vehicles using YOLO’s `track()` method.
4. Define a **Region of Interest (ROI)** polygon and detect intersections.
5. Crop vehicle images within the ROI.
6. Use the secondary YOLO model to detect and count wheels.
7. Annotate and merge both frames, displaying and exporting as a new annotated video.

---

## 🛠️ Requirements

### Python Version
- Python **3.9+**

### Dependencies
Install all required packages using:
```bash
pip install ultralytics opencv-python numpy shapely pillow
```

---

## 📁 Directory Setup

Ensure the following structure exists:
```
project/
│
├── best.pt                          # Custom YOLO model for wheel detection
├── yolov8n.pt                       # YOLOv8 base model
├── input_video.mp4                  # Input video file
├── results/
│   ├── annotated_video.avi          # Output video file
│   └── roi_crop/                    # Folder for cropped vehicle images
└── main.py                          # Your script file
```

You can change the paths in the code to match your environment:
```python
model2 = YOLO('/path/to/best.pt')
model = YOLO('/path/to/yolov8n.pt')
video_path = '/path/to/video.mp4'
save_dir = '/path/to/results/roi_crop'
```

---

## 🧩 ROI (Region of Interest)

You can define the **ROI polygon coordinates** where detection should be focused:
```python
roi_coordinates = [(1645, 253), (1633, 253), (1633, 1569), (1645, 1569)]
```

You can modify these values to match the area of interest in your video.

---

## ▶️ Run the Script

Run the script directly:
```bash
python main.py
```

The script will:
- Process the video
- Track vehicles entering the ROI
- Count wheels using a secondary model
- Generate an annotated video as output:
  ```
  results/annotated_video.avi
  ```

---

## 🧾 Output Details

- **annotated_video.avi** → final combined visualization  
- **roi_crop/** → directory containing cropped vehicle images (if saving enabled)

Each annotated frame will show:
- `vehicle: <type>`  
- `Wheel Count: <number>`

---

## ⚙️ Optional Adjustments

### Change Video FPS or Codec
```python
output_video_fps = 25.0
fourcc = cv2.VideoWriter_fourcc(*"MJPG")
```

### Display Window (Optional)
To view the video in real-time, uncomment:
```python
cv2.imshow("YOLOv8 Tracking", frame_with_annotations)
```

---

## 🧩 Troubleshooting

- **“Model not found” error:**  
  Ensure paths to `.pt` model files are correct.

- **Empty video output:**  
  Check if `video_path` is valid and the video can be opened by OpenCV.

- **ROI not working correctly:**  
  Adjust the `roi_coordinates` to match your desired region on the frame.

---

## 🏁 Author

**Developed by:**  Hariharan S.M  
**Frameworks:** Ultralytics YOLOv8, OpenCV, Shapely, Pillow  
