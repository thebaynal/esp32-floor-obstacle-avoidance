# SegFormer Free-Space Navigation

**Monocular Open-Set Obstacle Detection & Avoidance via Fine-Tuned Semantic Floor Segmentation (`SegFormer-B0`)**

Fine-tunes NVIDIA's hierarchical Vision Transformer (**`nvidia/segformer-b0-finetuned-ade-512-512`**, ~14.5 MB ONNX) with an exact LogSumExp binary head, `SegFormer-B4` teacher-assisted training pseudo-labeling, and an asymmetric safety-weighted BCE + Soft Dice loss. Exported to **ONNX Runtime CUDA**, it runs at **134.8 FPS (7.42 ms/frame)** on an **NVIDIA RTX 3050 (6 GB)** laptop GPU.

## Blind Test Results (Unseen Indoor Rooms, `N = 77` Hand-Verified Frames)

| Metric | Zero-Shot ADE20K | Fine-Tuned `SegFormer-B0` | Improvement |
| :--- | :---: | :---: | :---: |
| **Floor IoU** | 54.85% | **90.94%** | **+36.09%** |
| **Dice / F1** | 70.84% | **95.25%** | **+24.41%** |
| **Pixel Accuracy** | 72.96% | **94.13%** | **+21.17%** |
| **Lower-ROI IoU** | 52.53% | **96.73%** | **+44.19%** |
| **Lower-ROI Precision** | 99.99% | **97.03%** | — |
| **4-Class Steering Accuracy** | 42.86% | **89.61%** | **+46.75%** |

## Why Floor Segmentation Works on Unexpected Obstacles
Instead of detecting only a closed list of known object classes, the model predicts **safe flat floor (`1`)** vs **everything else (`0 = obstacle`)** — automatically avoiding walls, chair legs, shoes, backpacks, boxes, clear plastic bottles, stairs, or any never-seen-before object while smoothly steering left/right and continuing forward.

---

## Quickstart (Run Pre-Trained Model Immediately!)

The trained model is included at `exports/floor_seg_b0.onnx` (`14.50 MB`, exact `0.000000` PyTorch-vs-ONNX parity):

```bash
git clone https://github.com/thebaynal/segformer-freespace-navigation.git
cd segformer-freespace-navigation
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev,notebook]"

# Live webcam test:
python scripts/infer_live.py --model exports/floor_seg_b0.onnx --source webcam

# Live ESP32-CAM HTTP MJPEG stream:
python scripts/infer_live.py --model exports/floor_seg_b0.onnx --source http://<esp32-cam-ip>:81/stream
```

Verify all automated tests pass:
```bash
pytest -v
```

---

## Step-by-Step Workflow

> **Academic Submission Report Notebook:** Open [notebooks/Indoor_Obstacle_Avoidance_Project_Report.ipynb](notebooks/Indoor_Obstacle_Avoidance_Project_Report.ipynb) for the complete technical report (Abstract, LaTeX methodology, dataset audit, Before-vs-After evaluation, RTX 3050 ONNX latency analysis, and embedded figures).
>
> **Step-by-Step Utility Notebooks:** [notebooks/01_dataset_preprocessing.ipynb](notebooks/01_dataset_preprocessing.ipynb) and [notebooks/02_train_and_evaluate.ipynb](notebooks/02_train_and_evaluate.ipynb) (works on both your RTX 3050 laptop and HPC A5000 via VS Code Remote-SSH).

### Step 0 — Test Zero-Shot Right Now (0 Images Needed!)
Export the raw pre-trained ADE20K model directly to ONNX and test it on your webcam or a phone video:
```bash
python scripts/export_onnx.py --zero-shot --output exports/floor_seg_b0_zeroshot.onnx
python scripts/infer_live.py --model exports/floor_seg_b0_zeroshot.onnx --source webcam
```

### Step 1 — Collect Team Videos (You, Renzzo, Sean)
See [TEAM_DATASET_GUIDE.md](TEAM_DATASET_GUIDE.md) for the exact 3-person filming split and rules.
Drop all 6 videos into `data/raw_videos/`:
- `hallway_glare.mp4`, `dim_shadows.mp4` (You)
- `chairs_tables.mp4`, `clutter.mp4` (Renzzo)
- `val_room.mp4`, `test_unseen.mp4` (Sean)

### Step 2 — Extract Clean 640×480 Frames (Blur & Duplicate Filtered)
Process all videos in `data/raw_videos/` in one command:
```bash
python scripts/extract_frames.py --input data/raw_videos --output-dir data/frames --sample-fps 2.0 --max-frames 55
```

### Step 3 — Auto-Generate Draft Floor Masks & Touch Up Mistakes
1. Run the pre-trained model to generate draft masks (~80% accurate automatically):
   ```bash
   python scripts/auto_label.py
   ```
2. Quickly review and touch up masks per session (`Left-drag` = green floor, `Right-drag` = red obstacle, `Space` = save & next):
   ```bash
   python scripts/review_masks.py --session hallway_glare
   python scripts/review_masks.py --session chairs_tables
   python scripts/review_masks.py --session test_unseen
   ```

### Step 4 — Create Leak-Free Session Splits
Keeps entire rooms separated across `train.csv`, `val.csv`, and `test.csv`:
```bash
python scripts/prepare_splits.py
```

### Step 5 — Fine-Tune on Your RTX 3050 OR HPC RTX A5000
- **On your RTX 3050 (6 GB) laptop (~3–5 min):**
  ```bash
  python scripts/train.py --config configs/finetune_pretrained.yaml --batch-size 8
  ```
- **On your HPC RTX A5000 (24 GB) via VS Code Remote-SSH (~2–3 min):**
  ```bash
  python scripts/train.py --config configs/finetune_pretrained.yaml --batch-size 32
  ```

### Step 6 — Evaluate Accuracy (Before vs. After on Sean's Unseen Room)
Generates a **Zero-Shot vs. Fine-Tuned** accuracy table (Floor IoU, Dice/F1, Lower-ROI False-Safe Rate, Steering Decision Accuracy), a **4×4 Steering Confusion Matrix**, and a **Worst Errors Visual Grid**:
```bash
python scripts/evaluate.py --checkpoint runs/segformer_b0_indoor_floor/best.pt
```
Outputs are saved under `runs/segformer_b0_indoor_floor/eval/`.

### Step 7 — Export to ONNX & Run Live on Your RTX 3050
```bash
python scripts/export_onnx.py --checkpoint runs/segformer_b0_indoor_floor/best.pt --output exports/floor_seg_b0.onnx

# Test on webcam:
python scripts/infer_live.py --model exports/floor_seg_b0.onnx --source webcam

# Test on a phone video and record a demo clip for your presentation:
python scripts/infer_live.py --model exports/floor_seg_b0.onnx --source data/raw_videos/test_unseen.mp4 --save-video runs/demo_overlay.mp4

# Test on your future ESP32-CAM stream:
python scripts/infer_live.py --model exports/floor_seg_b0.onnx --source http://<esp32-cam-ip>:81/stream
```

