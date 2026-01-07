
# 🧠 Human vs Animal Detection & Classification System

This project implements a two-stage system that performs **object detection** and **classification** to identify and label **humans** and **animals** in video files. It is designed as part of the technical assessment for **Maharshi Industries Pvt Ltd**.

---

## 📌 Project Goals

✅ Detect humans and animals in each frame of a video.  
✅ Classify each detected object as either a **human** or **animal** using a custom-trained classifier.  
✅ Automatically process videos placed in `test_videos/` directory.  
✅ Output the annotated video with bounding boxes and labels into the `outputs/` directory.  
✅ All models trained using a **custom dataset** and metrics logged using **Weights & Biases (wandb)**.

---

## 📁 Directory Structure

```
project/
├── datasets/             # Custom dataset (images + labels)
├── models/               # Saved models (YOLOv8 + ResNet18)
│   ├── best.pt           # YOLOv8 trained detection model
│   └── classifier.pth    # ResNet18 classification model
├── outputs/              # Annotated output videos
├── test_videos/          # Input test videos to be processed
├── classifier_dataset/   # Cropped human/animal images for classification training
└── animal_human_detection.py  # Inference script with explanation
```

---

## 📂 Dataset Used

- **Source**: Custom dataset generated from video using YOLO detection.
- **Detection**: YOLOv11 model trained to detect **humans** and **animals** using annotated bounding boxes.
- **Classification**: Cropped images from YOLO output used to train **ResNet18** to classify between human/animal.

✅ We avoided datasets like COCO or ImageNet as per instructions.  
✅ Cropped images saved to `classifier_dataset/` and manually validated before training.

---

## 🧠 Model Choices & Justification

### 🔍 Detection: `YOLOv8` (via Ultralytics)
- Fast and accurate real-time object detector.
- Easy to fine-tune on custom datasets.
- High performance on small and large objects.

### 🧪 Classification: `ResNet18`
- Lightweight and fast.
- Good performance with smaller datasets.
- Easy to integrate with PyTorch and wandb.

---

## 📊 Training Details

- **Detection Model** (`best.pt`): Trained using Ultralytics YOLOv8 CLI on custom human/animal dataset.
- **Classifier Model** (`classifier.pth`): Trained using PyTorch + ResNet18 on cropped images with 2 classes (human, animal).
- **Loss & Accuracy** logged using **wandb** for both models.

---

## 🧪 Inference Pipeline

1. Place your video(s) in the `test_videos/` folder.
2. Run the script:
   ```bash
   python animal_human_detection.py --video test_videos/your_video.mp4 --detector models/best.pt --classifier models/classifier.pth
   ```
3. Annotated video with bounding boxes and classification will be saved in `outputs/`.

🟩 Human → Green box  
🟨 Animal → Yellow box  

Bounding box thickness adjusts dynamically based on object size.

---

## 🛠️ Dependencies

Install required Python packages:
```bash
pip install -r requirements.txt
```

Main dependencies:
- `ultralytics`
- `torch`
- `torchvision`
- `opencv-python`
- `wandb`

---

## ⚠️ Challenges Faced
- During the class imbalance problem, the model was biased towards the majority class (human).
- Manual verification of cropped images to ensure accurate labels.
- Ensuring bounding box consistency across all video frames.
- Dynamic thickness to improve visual clarity in videos.
- Handling multiple video formats and edge cases like small/no detections.

---

## 💡 Future Improvements

- Use more diverse videos to improve generalization.
- Add a GUI or web interface for easy use.
- Integrate with real-time webcam feed.

---

---

## 📽️ Sample Output

A demo video is available in the `outputs/` folder after running the script on the sample video provided.

---

## ✅ Submission Checklist

- [x] `animal_human_detection.py` script with comments and explanations
- [x] Trained YOLO model (`best.pt`) and classifier model (`classifier.pth`)
- [x] Sample annotated video in `outputs/`
- [x] Dataset folder used for classification training (`classifier_dataset/`)
- [x] `README.md` with project explanation ✅
