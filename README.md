## Weapon Detection (v1 Baseline)
- **Model:** YOLOv8s (25 epochs, `imgsz=640`, 2 classes: `firearm`, `knife`)
- **Validation:** `mAP50` 0.799 (firearm: 0.848, knife: 0.751), Precision 0.806, Recall 0.705
- **Inference Config:** `conf=0.25`, `iou=0.50`, `imgsz=640`
- **Weights:** `weapon_yolov8s_best.pt` (backed up in Google Drive)