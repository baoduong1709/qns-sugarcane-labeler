# QNS Sugarcane Smart Labeler (SAM + 370M Ensemble SegFormer-B4 / DINOv2-Large Studio)

Interactive collaborative labeling & continual fine-tuning studio for raw sugarcane stalk and leaf-trash segmentation, powered by **SAM (`facebook/sam-vit-base`)** for smart positive/negative click masking and a **370M-parameter Ensemble of SegFormer-B4 (64M) + DINOv2-Large (304M, ViT-L/14 with top 4 blocks unfrozen)** + Full-Res Edge Skip for high-precision GPU training & dual Multi-Scale TTA inference.

## Features
- **Smart Click SAM (`S`)**: Left-click to select individual sugarcane stalks/leaves, right-click to exclude background gaps/spills, with selectable granularity (`Nhỏ (Cây)` / `Vừa` / `Lớn` / `Tự động`).
- **Manual Polygon (`P`), Brush (`B`), Eraser (`E`)**, Undo (`Ctrl+Z`), zoom/pan, and mask opacity control.
- **Shared Team Server Mode (`0.0.0.0:8765`)**:
  - **Multi-user presence & soft-locks**: Displays online teammates and a `Đang vẽ: <tên>` badge on any tile currently opened by someone else, with live 10-second sidebar sync.
  - **Continual Shared Training**: When any teammate clicks **Huấn luyện B2** with `Train tiếp từ model hiện tại` enabled, the GPU server fine-tunes from the active shared checkpoint (`exports/sugarcane_handlabeled_b2.pt`) on all **approved** team images, then atomically promotes the new version (`v1` → `v2` → `v3`...) so everyone immediately benefits via **Thử AI B2**.
  - **Version History & 1-Click Rollback**: Automatically backs up the last 5 model checkpoints into `exports/model_versions/` with metadata in `exports/model_history.json` and a `Quay lại bản cũ` button in the UI.
- **3-Class Sugarcane Schema** *(focused for maximum accuracy & live leaf-trash ratio `Lá / (Mía + Lá)`)*:
  1. `sugarcane` — Cây mía
  2. `leaf` — Lá mía (lá khô, bẹ lá, lá xanh, ngọn)
  3. `other` — Vật khác / nền (bê tông, kim loại, khe tối)
- **Built-in Accuracy Boosters**: 1-click `Tô Vật khác (3)` background fill, 1-click `Lưu` button + delete confirmation, automatic **Copy-Paste dense-pile synthesis** (360° rotation, multi-scale `0.3–0.95×`, contact shadows), **Full-Res Edge Skip (`1/2` + `1/1`)**, **Lovász-Softmax + 3.5× Boundary-Weighted Focal Loss**, **50/50 Ensemble B4 + DINOv2-Large (370M) dual Multi-Scale TTA**, **3-Channel RGB Color Guided Filter**, and **Geometric Speckle Filter** during `Thử AI`.
- **Truck Tickets & Label Review** (`tickets.py`, stored in `data/tickets.json`):
  - Each image belongs to one ticket (`Phiếu`: code, plate, tons, staff estimate, weighed sample). The leaf area % of a truck only counts **approved** images.
  - Saving any label change sends the image back to draft. **Training only uses approved images**, so existing labels must be reviewed once (`Duyệt ảnh`).
  - `k` is computed per truck from its weighed sample. Mass % stays hidden until 10 approved trucks have a sample (`CALIB_NEED`), then uses their median `k`.
  - A truck is flagged `Cần kiểm tra lại` when any labeled image is under 90% covered (`MIN_LABELED_PCT`).
  - `Xuất` → per-truck CSV report. Test the rules with `python test_tickets.py`.
- **Media Upload**: Supports images (`.jpg`, `.png`, `.webp`) and videos (`.mp4`, `.avi`, `.mkv`, `.mov` — auto-extracts 6 evenly spaced frames).
- **1-Click Export**: Exports `exports/coco_instances.json`, Ultralytics `exports/yolo_seg/` (`dataset.yaml` + polygon `.txt`), and `exports/semantic_masks/`.

## Quick Start (Host GPU Machine)
```bash
pip install -r requirements.txt
python server.py
```
The server listens on `0.0.0.0:8765`:
- Localhost: `http://127.0.0.1:8765`
- Office LAN: `http://<HOST_LAN_IP>:8765`
- Tailscale VPN: `http://<HOST_TAILSCALE_IP>:8765`

### Windows Firewall (one-time setup for LAN teammates)
Run in an Administrator PowerShell on the host machine:
```powershell
New-NetFirewallRule -DisplayName "QNS Smart Labeler 8765" -Direction Inbound -Protocol TCP -LocalPort 8765 -Action Allow
```

### Share over Public Internet (optional, no router config)
Install `cloudflared` and run:
```bash
cloudflared tunnel --url http://127.0.0.1:8765
```

> Note: Trained `.pt` model checkpoints (>100 MB) and `exports/model_versions/*.pt` backups are excluded via `.gitignore`. Teammates connect directly to the host GPU server URL without needing Python or a local GPU.
