import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
import time
import os
import torch
import torch.nn as nn # Import nn module
# For Colab specific display - comment out or remove for local execution
# from google.colab.patches import cv2_imshow

# Add safe globals for PyTorch 2.6+ unpickling issues with YOLOv8 models
torch.serialization.add_safe_globals([nn.Sequential])

def run_yolov8_parking_detection(video_path, class_list_path, output_video_path):
    model = YOLO('yolov8s.pt')
    model_class_names = model.names # Get class names directly from the loaded model

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return

    # Get video properties for output video writer
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    if fps == 0: fps = 20 # Fallback for dummy video if FPS is 0

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for .mp4
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (1020, 500)) # Use the resized frame dimensions

    area1=[(52,364),(30,417),(73,412),(88,369)]
    area2=[(105,353),(86,428),(137,427),(146,358)]
    area3=[(159,354),(150,427),(204,425),(203,353)]
    area4=[(217,352),(219,422),(273,418),(261,347)]
    area5=[(274,345),(321,345),(338,415),(286,417)]
    area6=[(336,343),(382,340),(409,408),(357,410)]
    area7=[(396,338),(439,334),(479,399),(426,404)]
    area8=[(458,333),(495,330),(543,390),(494,397)]
    area9=[(511,327),(549,324),(603,383),(557,388)]
    area10=[(564,323),(596,315),(654,372),(615,381)]
    area11=[(616,316),(642,312),(703,363),(666,369)]
    area12=[(674,311),(707,308),(764,355),(730,360)]

    parking_areas = [
        area1, area2, area3, area4, area5, area6,
        area7, area8, area9, area10, area11, area12
    ]

    frame_idx = 0
    max_frames_to_process = 60

    while True:
        ret, frame = cap.read()
        if not ret or frame_idx >= max_frames_to_process:
            break

        frame = cv2.resize(frame, (1020, 500))

        results = model.predict(frame, verbose=False)
        a = results[0].boxes.data
        px = pd.DataFrame(a.cpu().numpy()).astype("float")

        occupied_areas = [False] * len(parking_areas)

        for index, row in px.iterrows():
            x1, y1, x2, y2 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            d = int(row[5])
            conf = row[4]
            cls_name = model_class_names[d]

            if 'car' in cls_name and conf > 0.5:
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                for i, area in enumerate(parking_areas):
                    results_point_test = cv2.pointPolygonTest(np.array(area, np.int32), ((cx, cy)), False)
                    if results_point_test >= 0:
                        occupied_areas[i] = True
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                        cv2.putText(frame, cls_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        free_spaces = 0
        for i, area in enumerate(parking_areas):
            color = (0, 0, 255) if occupied_areas[i] else (0, 255, 0)
            cv2.polylines(frame, [np.array(area, np.int32)], True, color, 2)
            M = cv2.moments(np.array(area, np.int32))
            if M['m00'] != 0:
                cx_area = int(M['m10'] / M['m00'])
                cy_area = int(M['m01'] / M['m00'])
                cv2.putText(frame, str(i + 1), (cx_area - 10, cy_area + 10), cv2.FONT_HERSHEY_COMPLEX, 0.5, (255, 255, 255), 1)

            if not occupied_areas[i]:
                free_spaces += 1

        cv2.putText(frame, f'Free Spaces: {free_spaces}', (20, 50), cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 2)

        out.write(frame) # Write the processed frame to the output video
        frame_idx += 1

    cap.release()
    out.release() # Release the VideoWriter
    print(f"YOLOv8 processing finished. Output video saved to 'output_yolov8_parking.mp4'")

if __name__ == '__main__':
    print("Running YOLOv8 detection from file...")
    run_yolov8_parking_detection('parking1.mp4', 'coco.txt', 'output_yolov8_parking.mp4')
