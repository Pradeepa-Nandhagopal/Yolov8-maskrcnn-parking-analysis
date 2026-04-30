# Yolov8-maskrcnn-parking-analysis
This project is designed for Parking Space Detection, utilizing two distinct computer vision models: YOLOv8 and Mask R-CNN. Its primary goal is to effectively identify vehicles and determine the occupancy status of predefined parking spaces within video streams.

# Parking Space Detection with YOLOv8 and Mask R-CNN

This repository contains implementations for detecting free parking spaces using two different object detection models: YOLOv8 and Mask R-CNN.

## Project Structure

```
.
├── yolov8_detector.py        # Contains YOLOv8 parking detection logic
├── maskrcnn_detector.py      # Contains Mask R-CNN parking detection logic
├── main.py                   # Entry point for running the models
├── requirements.txt          # Python dependencies
├── coco.txt                  # COCO class names (required for both models)
├── parking1.mp4              # Sample input video (replace with your own)
└── README.md                 # This file
```

## Setup

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/your-repo-name.git
    cd your-repo-name
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: The `ultralytics` package for YOLOv8 and `torchvision` for Mask R-CNN might require specific `torch` versions. Refer to their official documentation for compatibility.)*

3.  **Prepare input files:**
    *   `coco.txt`: Ensure this file lists the COCO class names, one per line. A default one is often generated or can be found online.
    *   `parking1.mp4`: Place your input video file in the project root. If you don't have one, a dummy video will be created for demonstration when run in Colab.

## Usage

You can run either model using `main.py`:

### Run YOLOv8:
```bash
python main.py --model yolov8 --video_path parking1.mp4 --class_list_path coco.txt
```

### Run Mask R-CNN:
```bash
python main.py --model maskrcnn --video_path parking1.mp4 --output_video_path output_maskrcnn.mp4
```

## Models

### YOLOv8
Uses the `ultralytics` library for YOLOv8s model. It detects 'cars' and checks if their centroids fall within predefined parking area polygons.

### Mask R-CNN
Uses `torchvision`'s pre-trained Mask R-CNN with a ResNet50-FPN backbone. It also detects 'cars' and determines occupancy based on bounding box overlap with parking slot polygons.

## Configuration

*   **Parking Areas:** The parking area coordinates are hardcoded in `yolov8_detector.py` and `maskrcnn_detector.py`. You will need to adjust these polygons to match the parking spaces in your specific video.
*   **Confidence Thresholds:** Detection confidence thresholds can be adjusted within the respective model files.

## Colab Notebook Setup

If you are running this in a Google Colab notebook, the initial setup cells (for installing dependencies and creating dummy files) handle the prerequisites directly in the notebook environment. The functions `run_yolov8_parking_detection` and `run_maskrcnn_parking_detection` can be called directly after their definitions.
**
