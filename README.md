# Aerial Human Action Recognition (Hybrid YOLO11 + ActionCLIP)

A two-stage computer vision pipeline for **human detection and fine-grained action recognition from high-resolution drone footage**, combining **tiled YOLO11s person detection** with a **frozen OpenAI CLIP (`ViT-B/32`) visual encoder + trainable MLP adapter**.

> Accompanying research paper included in repository: [`Human Action Recognition from Drone footage Using Hybrid YOLO-CLIP Architecture.pdf`](./Human%20Action%20Recognition%20from%20Drone%20footage%20Using%20Hybrid%20YOLO-CLIP%20Architecture.pdf)

---

## Architecture

1. **Stage 1 — Tiled Data Preparation & Person Detection (`YOLO11s`)**
   - High-resolution drone frames are sliced into overlapping **640×640 tiles** (20% vertical/horizontal overlap) in `scripts/1_prepare_data_tiled.py` so small aerial targets remain detectable.
   - `scripts/2_train_yolo.py` fine-tunes `yolo11s.pt` on a single `person` class (`nc=1`) for 50 epochs with early stopping (`patience=10`) and augmentations.
2. **Stage 2 — Action Classification (`ActionCLIP`)**
   - Cropped person bounding boxes (with 15% context padding during inference) are classified across **13 action classes**:
     `Carrying`, `Drinking`, `Handshaking`, `Hugging`, `Kicking`, `Lying`, `Punching`, `Reading`, `Running`, `Sitting`, `Standing`, `Walking`, `Waving`.
   - `scripts/3_train_action_clip.py` freezes the CLIP `ViT-B/32` backbone (512-dim visual embedding) and trains a linear/ReLU/Dropout adapter (`512 -> 512 -> num_classes`).
3. **Evaluation & High-Res Inference**
   - `scripts/evaluate_model.py` computes overall accuracy, per-class precision/recall/F1 (`classification_report`), confusion matrix, and multi-class ROC/AUC curves.
   - `scripts/inference_image_test.py` runs high-resolution YOLO inference (`imgsz=1536`, `conf=0.15`), pads detected person crops (`15%`), classifies actions via `ActionCLIP`, and renders annotated outputs using `supervision`.

---

## Repository Structure

```text
Aerial_Human_Recognition/
├── Human Action Recognition from Drone footage Using Hybrid YOLO-CLIP Architecture.pdf
├── requirements.txt
├── scripts/
│   ├── 1_prepare_data_tiled.py    # 640x640 tiled YOLO dataset + CLIP crop generation
│   ├── 2_train_yolo.py            # Fine-tune YOLO11s single-class person detector
│   ├── 3_train_action_clip.py     # Train ActionCLIP adapter on cropped person images
│   ├── evaluate_model.py          # Accuracy, classification report, confusion matrix, ROC
│   └── inference_image_test.py    # End-to-end YOLO + ActionCLIP inference pipeline
└── LICENSE
```

---

## Setup & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Pipeline (from `scripts/`)

```bash
cd scripts

# 1. Prepare 640x640 tiled YOLO data and CLIP action crops from ../raw/{atomic,Human_Human,Human_Object}
python 1_prepare_data_tiled.py

# 2. Fine-tune YOLO11s person detector
python 2_train_yolo.py

# 3. Train ActionCLIP adapter on ../datasets/clip_dataset
python 3_train_action_clip.py

# 4. Evaluate validation metrics, confusion matrix, and ROC curves -> ../results/
python evaluate_model.py

# 5. Run end-to-end inference on ../test images
python inference_image_test.py
```

---

## License

Licensed under the [MIT License](./LICENSE).