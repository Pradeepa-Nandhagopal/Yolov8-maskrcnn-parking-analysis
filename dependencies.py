# Install ultralytics for YOLOv8, and torchvision/opencv-python for Mask R-CNN
!pip install ultralytics==8.0.196 opencv-python pandas numpy torch torchvision -q

import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
import time
import torch
import torchvision
import os

print("All necessary libraries installed and imported.")