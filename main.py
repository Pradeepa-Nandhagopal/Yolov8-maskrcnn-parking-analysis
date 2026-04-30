
import os
import argparse
from yolov8_detector import run_yolov8_parking_detection
from maskrcnn_detector import run_maskrcnn_parking_detection

def main():
    parser = argparse.ArgumentParser(description="Run YOLOv8 or Mask R-CNN for parking detection.")
    parser.add_argument('--model', type=str, required=True, choices=['yolov8', 'maskrcnn'],
                        help="Specify which model to run: 'yolov8' or 'maskrcnn'.")
    parser.add_argument('--video_path', type=str, default='parking1.mp4',
                        help="Path to the input video file.")
    parser.add_argument('--class_list_path', type=str, default='coco.txt',
                        help="Path to the COCO class list file (for YOLOv8).")
    parser.add_argument('--output_video_path', type=str, default='output_parking_detection.mp4',
                        help="Path to save the output video.")
    args = parser.parse_args()

    if args.model == 'yolov8':
        run_yolov8_parking_detection(args.video_path, args.class_list_path, args.output_video_path)
    elif args.model == 'maskrcnn':
        mask_rcnn_parking_slots = [
            {"coords": [(100, 200), (150, 200), (150, 250), (100, 250)]},
            {"coords": [(160, 200), (210, 200), (210, 250), (160, 250)]},
            {"coords": [(220, 200), (270, 200), (270, 250), (220, 250)]},
            {"coords": [(280, 200), (330, 200), (330, 250), (280, 250)]}
        ]
        run_maskrcnn_parking_detection(args.video_path, args.output_video_path, mask_rcnn_parking_slots)

if __name__ == '__main__':
    main()
