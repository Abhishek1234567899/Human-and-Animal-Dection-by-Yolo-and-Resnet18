"""
animal_human_detection.py

This script monitors the ./test_videos/ directory for new videos,
processes each video to detect humans and animals using YOLOv11,
classifies each detected object using a trained ResNet classifier,
annotates the video frames with bounding boxes and labels,
and saves the annotated video in ./outputs/.

Required:
- YOLOv11 model weights: models/best.pt
- ResNet classifier weights: models/resnet_classifier.pth

Directory structure:
project/
├── datasets/
├── models/
│   ├── best.pt
│   └── resnet_classifier.pth
├── test_videos/
├── outputs/
└── animal_human_detection.py
"""

import os
import time
import cv2
import torch
from torchvision import transforms
from torchvision.models import resnet18
from ultralytics import YOLO
import numpy as np

# Device configuration (use GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load YOLOv11 detection model
yolo_model = YOLO("models/best.pt")

# Load ResNet classifier model architecture and weights
resnet_model = resnet18(weights=None)  # load without pretrained weights here
num_features = resnet_model.fc.in_features
resnet_model.fc = torch.nn.Linear(num_features, 2)  # 2 classes: animal, human
resnet_model.load_state_dict(torch.load("models/resnet_classifier.pth", map_location=device))
resnet_model = resnet_model.to(device)
resnet_model.eval()

# Classification labels
class_names = ['animal', 'human']

# Image transforms for classification (using fixed ImageNet mean and std)
classify_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

def detect_objects(frame):
    """
    Run YOLO detection on a frame with higher confidence threshold
    and stricter NMS to reduce overlapping.
    Returns a list of bounding boxes [xmin, ymin, xmax, ymax].
    """
    # Increase conf threshold to 0.5 and keep iou for NMS at 0.45
    results = yolo_model(frame, conf=0.5, iou=0.45)
    boxes = []
    for box in results[0].boxes:
        coords = box.xyxy[0].cpu().numpy().astype(int)
        boxes.append(coords)
    return boxes

def classify_crop(crop_img):
    """
    Classify a cropped image using ResNet classifier.
    Input: crop_img - OpenCV BGR image (numpy array)
    Output: predicted label string ("animal" or "human")
    """
    img_rgb = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)
    pil_img = transforms.ToPILImage()(img_rgb)
    input_tensor = classify_transform(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = resnet_model(input_tensor)
        _, pred = torch.max(outputs, 1)
    return class_names[pred.item()]

def annotate_frame(frame, boxes, labels):
    """
    Draw bounding boxes and labels on the frame.
    """
    for box, label in zip(boxes, labels):
        xmin, ymin, xmax, ymax = box
        color = (0, 255, 0) if label == 'human' else (255, 0, 0)
        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
        cv2.putText(frame, label, (xmin, ymin - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

def process_video(video_path, output_path):
    """
    Process a single video:
    - Read frames
    - Detect objects
    - Classify each detection
    - Annotate frames
    - Save annotated video
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video file {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        boxes = detect_objects(frame)

        labels = []
        for box in boxes:
            xmin, ymin, xmax, ymax = box
            crop = frame[max(ymin,0):min(ymax, height), max(xmin,0):min(xmax, width)]
            if crop.size == 0:
                labels.append("unknown")
                continue
            label = classify_crop(crop)
            labels.append(label)

        annotate_frame(frame, boxes, labels)

        out.write(frame)
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"Processed {frame_count} frames...")

    cap.release()
    out.release()
    print(f"Finished processing {video_path}, saved to {output_path}")

def main():
    """
    Main function to monitor './test_videos/' directory and process new videos.
    """
    test_videos_dir = "./test_videos/"
    outputs_dir = "./outputs/"
    os.makedirs(outputs_dir, exist_ok=True)

    processed_files = set()

    print("Monitoring test_videos/ directory for new videos...")

    while True:
        videos = [f for f in os.listdir(test_videos_dir) if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]

        for video_file in videos:
            if video_file in processed_files:
                continue

            video_path = os.path.join(test_videos_dir, video_file)
            output_path = os.path.join(outputs_dir, f"annotated_{video_file}")

            print(f"Processing new video: {video_file}")
            process_video(video_path, output_path)
            processed_files.add(video_file)

        time.sleep(10)  # Check for new videos every 10 seconds

if __name__ == "__main__":
    main()
