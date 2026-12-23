# QNS Sugarcane Smart Labeler (SAM + SegFormer-B2 Studio)

Local interactive labeling & fine-tuning studio for raw sugarcane stalk and leaf-trash segmentation, powered by **SAM (`facebook/sam-vit-base`)** for smart positive/negative click masking and **SegFormer-B2 + Strip Pooling** for real-time GPU training & inference.

## Features
- **Smart Click SAM (`S`)**: Left-click to select individual sugarcane stalks/leaves, right-click to exclude background gaps/spills, with selectable granularity (`Nhỏ (Cây)` / `Vừa` / `Lớn` / `Tự động`).
- **Manual Polygon (`P`), Brush (`B`), Eraser (`E`)**, Undo (`Ctrl+Z`), zoom/pan, and mask opacity control.
- **5-Class Sugarcane Schema**:
  1. `stalk_light` — Thân mía sáng
  2. `stalk_dark` — Thân mía sẫm
  3. `dry_leaf` — Lá khô / bẹ lá
  4. `green_leaf` — Lá xanh / ngọn
  5. `background` — Nền / kim loại
- **Media Upload**: Supports images (`.jpg`, `.png`, `.webp`) and videos (`.mp4`, `.avi`, `.mkv`, `.mov` — auto-extracts 6 evenly spaced frames).
- **1-Click Export**: Exports `exports/coco_instances.json`, Ultralytics `exports/yolo_seg/` (`dataset.yaml` + polygon `.txt`), and `exports/semantic_masks/`.
- **1-Click GPU Training & Live Preview**: Trains **SegFormer-B2 + Strip Pooling** directly on hand-labeled masks and previews predictions (`Thử AI B2`) on unseen tiles.

## Quick Start
```bash
pip install -r requirements.txt
python server.py
```
Then open http://127.0.0.1:8765 in your browser.

> Note: Trained `.pt` model checkpoints (>100 MB) are excluded via `.gitignore`; click **Huấn luyện B2** in the UI to train and generate `exports/sugarcane_handlabeled_b2.pt` locally on your GPU.
