import os
import io
import gc
import json
import time
import uuid
import base64
import threading
import random
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from transformers import SamModel, SamProcessor, SegformerModel

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
IMG_DIR = DATA_DIR / "images"
MASK_DIR = DATA_DIR / "masks"
INST_DIR = DATA_DIR / "instances"
EXPORT_DIR = ROOT / "exports"
STATIC_DIR = ROOT / "static"

for d in [IMG_DIR, MASK_DIR, INST_DIR, EXPORT_DIR, STATIC_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Class palette (0 = unlabeled, 1..5 = 5 foreground/bg classes)
CLASS_INFO = {
    1: {"name": "Thân mía sáng", "key": "stalk_light", "bgr": (248, 189, 56), "hex": "#38bdf8"},
    2: {"name": "Thân mía sẫm", "key": "stalk_dark", "bgr": (246, 130, 59), "hex": "#3b82f6"},
    3: {"name": "Lá khô / bẹ lá", "key": "dry_leaf", "bgr": (11, 158, 245), "hex": "#f59e0b"},
    4: {"name": "Lá xanh / ngọn", "key": "green_leaf", "bgr": (94, 197, 34), "hex": "#22c55e"},
    5: {"name": "Nền / kim loại", "key": "background", "bgr": (139, 116, 100), "hex": "#64748b"},
}

device = "cuda" if torch.cuda.is_available() else "cpu"
gpu_lock = threading.Lock()

# ==================== LAZY MODEL HOLDERS ====================
sam_proc = None
sam_model = None
emb_cache = {}  # image_id -> (image_embeddings, original_sizes, reshaped_input_sizes)

train_state = {
    "running": False,
    "step": 0,
    "total_steps": 0,
    "loss": None,
    "status": "Chưa huấn luyện",
    "elapsed_sec": 0.0,
    "labeled_images_used": 0,
    "checkpoint": None,
    "error": None,
}

def load_sam():
    global sam_proc, sam_model
    if sam_model is None:
        print("[SAM] Loading facebook/sam-vit-base on", device)
        sam_proc = SamProcessor.from_pretrained("facebook/sam-vit-base")
        sam_model = SamModel.from_pretrained(
            "facebook/sam-vit-base",
            dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device)
        sam_model.eval()
        print("[SAM] Ready!")
    return sam_proc, sam_model

def unload_sam_for_training():
    global sam_model, sam_proc, emb_cache
    emb_cache.clear()
    if sam_model is not None:
        del sam_model
        sam_model = None
        sam_proc = None
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

@torch.no_grad()
def get_sam_embedding(image_id: str, pil_img: Image.Image):
    proc, model = load_sam()
    if image_id in emb_cache:
        return emb_cache[image_id]
    # Keep cache small (max 4 embeddings in VRAM)
    if len(emb_cache) >= 4:
        emb_cache.pop(next(iter(emb_cache)))
    inputs = proc(images=pil_img, return_tensors="pt").to(device)
    if device == "cuda":
        inputs["pixel_values"] = inputs["pixel_values"].half()
    emb = model.get_image_embeddings(inputs["pixel_values"])
    val = (emb, inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())
    emb_cache[image_id] = val
    return val

# ==================== SEGFORMER-B2 + STRIP POOLING STUDENT ====================
class StripPoolingDecoderB2(nn.Module):
    def __init__(self, in_channels=(64, 128, 320, 512), embed_dim=192, num_classes=6):
        super().__init__()
        self.projs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, embed_dim, 1, bias=False), nn.BatchNorm2d(embed_dim), nn.ReLU(inplace=True))
            for c in in_channels
        ])
        self.fuse_in = nn.Sequential(
            nn.Conv2d(embed_dim * 4, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.conv_h = nn.Conv2d(256, 256, kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.conv_v = nn.Conv2d(256, 256, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.out_head = nn.Sequential(
            nn.Conv2d(512, 192, 3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(192, num_classes, 1),
        )

    def forward(self, hs):
        thw = hs[0].shape[-2:]
        x = self.fuse_in(torch.cat([
            F.interpolate(p(f), size=thw, mode="bilinear", align_corners=False)
            for p, f in zip(self.projs, hs)
        ], dim=1))
        h, w = thw
        ph = F.interpolate(self.conv_h(F.adaptive_avg_pool2d(x, (h, 1))), size=(h, w), mode="bilinear", align_corners=False)
        pv = F.interpolate(self.conv_v(F.adaptive_avg_pool2d(x, (1, w))), size=(h, w), mode="bilinear", align_corners=False)
        return self.out_head(torch.cat([x, torch.sigmoid(ph + pv) * x], dim=1))

class SugarcaneSegFormerB2(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.encoder = SegformerModel.from_pretrained("nvidia/segformer-b2-finetuned-ade-512-512")
        self.decoder = StripPoolingDecoderB2((64, 128, 320, 512), embed_dim=192, num_classes=num_classes)

    def forward(self, pixel_values):
        H, W = pixel_values.shape[-2:]
        hs = self.encoder(pixel_values=pixel_values, output_hidden_states=True).hidden_states
        return F.interpolate(self.decoder(hs), size=(H, W), mode="bilinear", align_corners=False)

# ==================== SEED STARTER 2K TILES ====================
def seed_starter_tiles():
    if any(IMG_DIR.glob("*.jpg")) or any(IMG_DIR.glob("*.png")):
        return
    brain = Path(r"C:\Users\OS\.gemini\antigravity\brain\7fbc9006-1430-411c-b4d1-f592fcb94fe9")
    img2k_path = brain / "browser_sandbox" / "downloads" / "Surveillance_camera_viewing_suga__a421d22c.jpg"
    kf76_path = brain / "scratch" / "leaf_trash_test" / "keyframes" / "kf_182_t7.6s.jpg"
    kf58_path = brain / "scratch" / "leaf_trash_test" / "keyframes" / "kf_139_t5.8s.jpg"

    if img2k_path.exists():
        im = cv2.imread(str(img2k_path))
        H, W = im.shape[:2]  # 1530 x 2720
        # 6 crisp 640x512 native-resolution tiles covering the pit & truck unloading zone!
        tiles = [
            ("01_2k_vung_loi_tren_phai.jpg", im[900:1380, 1100:1740]),     # Exact zone user highlighted!
            ("02_2k_ho_mia_giua.jpg",        im[1020:1500, 880:1520]),     # Center pit stalks + green leaves
            ("03_2k_ho_mia_trai.jpg",        im[940:1420, 560:1200]),      # Left pit + shiny metal + purple stalk
            ("04_2k_ho_mia_phai.jpg",        im[1020:1500, 1400:2040]),    # Right pit stalks + dry leaves
            ("05_2k_duoi_xe_tren.jpg",       im[120:600, 880:1520]),       # Rear truck bed whole stalks
            ("06_2k_toan_canh_ho_900x600.jpg", im[887:1487, 680:1580]),    # Full 900x600 pit crop
        ]
        for name, crop in tiles:
            cv2.imwrite(str(IMG_DIR / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 94])

    if kf76_path.exists():
        f76 = cv2.imread(str(kf76_path))
        cv2.imwrite(str(IMG_DIR / "07_video_t7_6s_sau_do.jpg"), f76[260:720, 340:1020], [cv2.IMWRITE_JPEG_QUALITY, 94])
    if kf58_path.exists():
        f58 = cv2.imread(str(kf58_path))
        cv2.imwrite(str(IMG_DIR / "08_video_t5_8s_dang_bung.jpg"), f58[260:720, 340:1020], [cv2.IMWRITE_JPEG_QUALITY, 94])

seed_starter_tiles()

# ==================== FASTAPI APP ====================
app = FastAPI(title="QNS Sugarcane Smart Labeler & Trainer")

def list_image_files():
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    return sorted([p for p in IMG_DIR.iterdir() if p.suffix.lower() in exts])

def mask_stats(image_id: str, shape_hw):
    mpath = MASK_DIR / f"{image_id}.png"
    ipath = INST_DIR / f"{image_id}.json"
    n_inst = 0
    if ipath.exists():
        try:
            n_inst = len(json.loads(ipath.read_text(encoding="utf-8")))
        except Exception:
            n_inst = 0
    if not mpath.exists():
        return {"labeled_pct": 0.0, "instances": n_inst, "classes": {}}
    m = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return {"labeled_pct": 0.0, "instances": n_inst, "classes": {}}
    tot = m.size
    labeled = int((m > 0).sum())
    cls_counts = {str(c): round(float((m == c).sum() / max(1, tot) * 100.0), 1) for c in range(1, 6)}
    return {
        "labeled_pct": round(labeled / max(1, tot) * 100.0, 1),
        "instances": n_inst,
        "classes": cls_counts,
    }

@app.get("/")
def root():
    return FileResponse(str(STATIC_DIR / "index.html"))

@app.get("/api/images")
def get_images():
    items = []
    for p in list_image_files():
        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]
        st = mask_stats(p.stem, (h, w))
        items.append({
            "id": p.stem,
            "filename": p.name,
            "width": w,
            "height": h,
            "url": f"/api/image/{p.name}",
            **st,
        })
    return {"images": items, "classes": CLASS_INFO, "device": device}

@app.get("/api/image/{filename}")
def serve_image(filename: str):
    p = IMG_DIR / Path(filename).name
    if not p.exists():
        raise HTTPException(404, "Image not found")
    return FileResponse(str(p))

@app.get("/api/mask/{image_id}")
def get_mask(image_id: str):
    safe_id = Path(image_id).name
    mpath = MASK_DIR / f"{safe_id}.png"
    ipath = INST_DIR / f"{safe_id}.json"
    instances = []
    if ipath.exists():
        instances = json.loads(ipath.read_text(encoding="utf-8"))
    mask_b64 = None
    if mpath.exists():
        mask_b64 = base64.b64encode(mpath.read_bytes()).decode("ascii")
    return {"image_id": safe_id, "mask_png_b64": mask_b64, "instances": instances}

class SamPredictReq(BaseModel):
    image_id: str
    points: List[List[float]]   # [[x, y], ...]
    labels: List[int]           # [1=positive, 0=negative, ...]
    scale_idx: int = 0          # 0=finest (individual stalk), 1=medium, 2=large, -1=auto best IoU

@app.post("/api/sam/predict")
def sam_predict(req: SamPredictReq):
    safe_id = Path(req.image_id).name
    matches = [p for p in list_image_files() if p.stem == safe_id]
    if not matches:
        raise HTTPException(404, "Image not found")
    if not req.points:
        return {"polygons": [], "area_px": 0, "score": 0.0, "ms": 0.0}

    pil_img = Image.open(str(matches[0])).convert("RGB")
    t0 = time.perf_counter()
    with gpu_lock:
        if train_state["running"]:
            raise HTTPException(409, "GPU đang bận huấn luyện mô hình, vui lòng đợi xong.")
        proc, model = load_sam()
        emb, orig_sz, reshaped_sz = get_sam_embedding(safe_id, pil_img)
        in_pts = [[req.points]]
        in_lbl = [[req.labels]]
        pi = proc(images=pil_img, input_points=in_pts, input_labels=in_lbl, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(
                image_embeddings=emb,
                input_points=pi["input_points"].half() if device == "cuda" else pi["input_points"],
                input_labels=pi["input_labels"],
                multimask_output=True,
            )
            masks_up = proc.image_processor.post_process_masks(
                out.pred_masks.float().cpu(), orig_sz, reshaped_sz
            )[0][0]  # (3, H, W)
            scores = out.iou_scores.float().cpu()[0][0].numpy()

    # Sort the 3 SAM candidate masks strictly by area ascending so scale_idx=0 is ALWAYS the finest individual stalk!
    cand_masks = [(masks_up[i].numpy() > 0).astype(np.uint8) for i in range(3)]
    areas = [int(m.sum()) for m in cand_masks]
    order_by_area = np.argsort(areas)
    if req.scale_idx < 0:
        idx = int(np.argmax(scores))
    else:
        idx = int(order_by_area[max(0, min(2, req.scale_idx))])
    mask = cand_masks[idx]
    ms = (time.perf_counter() - t0) * 1000.0

    # Keep only connected components touched by positive clicks (eliminates stray noise blobs!)
    pos_pts = [(int(round(p[0])), int(round(p[1]))) for p, l in zip(req.points, req.labels) if l == 1]
    if pos_pts:
        num_lbl, lbl_map = cv2.connectedComponents(mask)
        keep_ids = set()
        h_m, w_m = mask.shape
        for px, py in pos_pts:
            if 0 <= py < h_m and 0 <= px < w_m:
                lid = int(lbl_map[py, px])
                if lid > 0:
                    keep_ids.add(lid)
        if keep_ids:
            filtered = np.zeros_like(mask)
            for lid in keep_ids:
                filtered[lbl_map == lid] = 1
            mask = filtered

    # Extract crisp, smooth polygons hugging the stalk boundary
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cnts:
        if cv2.contourArea(c) < 25:
            continue
        eps = min(1.5, max(0.5, 0.001 * cv2.arcLength(c, True)))
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(approx) >= 3:
            polys.append(approx.tolist())

    return {
        "polygons": polys,
        "area_px": int(mask.sum()),
        "score": round(float(scores[idx]), 3),
        "all_scores": [round(float(s), 3) for s in scores],
        "ms": round(ms, 1),
    }

class SaveMaskReq(BaseModel):
    image_id: str
    mask_png_b64: str           # grayscale PNG encoding class IDs 0..5
    instances: List[dict]

@app.post("/api/save_mask")
def save_mask(req: SaveMaskReq):
    safe_id = Path(req.image_id).name
    raw = base64.b64decode(req.mask_png_b64.split(",")[-1])
    arr = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise HTTPException(400, "Invalid mask PNG")
    if img.ndim == 3:
        # Take R channel (frontend encodes exact class ID 0..5 into R/G/B)
        mask = img[:, :, 2] if img.shape[2] >= 3 else img[:, :, 0]
    else:
        mask = img
    mask = np.clip(mask, 0, 5).astype(np.uint8)
    cv2.imwrite(str(MASK_DIR / f"{safe_id}.png"), mask)
    (INST_DIR / f"{safe_id}.json").write_text(json.dumps(req.instances, ensure_ascii=False, indent=2), encoding="utf-8")
    st = mask_stats(safe_id, mask.shape)
    return {"ok": True, **st}

@app.post("/api/upload")
async def upload_media(file: UploadFile = File(...)):
    name = Path(file.filename).name
    ext = Path(name).suffix.lower()
    content = await file.read()
    added = []
    if ext in {".jpg", ".jpeg", ".png", ".webp"}:
        stem = f"up_{int(time.time())}_{Path(name).stem[:24]}"
        out_p = IMG_DIR / f"{stem}.jpg"
        arr = np.frombuffer(content, np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is None:
            raise HTTPException(400, "Không đọc được file ảnh")
        # Resize only if gigantic (> 1600px) so labeling stays snappy
        h, w = im.shape[:2]
        if w > 1400:
            im = cv2.resize(im, (1400, int(h * 1400 / w)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_p), im, [cv2.IMWRITE_JPEG_QUALITY, 94])
        added.append(out_p.name)
    elif ext in {".mp4", ".avi", ".mkv", ".mov"}:
        tmp_vid = DATA_DIR / f"_tmp_{uuid.uuid4().hex}{ext}"
        tmp_vid.write_bytes(content)
        cap = cv2.VideoCapture(str(tmp_vid))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        # Extract 6 sharp evenly-spaced frames
        picks = np.linspace(0, max(0, total - 1), min(6, total)).astype(int)
        for k, fidx in enumerate(picks, start=1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
            ok, fr = cap.read()
            if not ok: continue
            h, w = fr.shape[:2]
            if w > 1280:
                fr = cv2.resize(fr, (1280, int(h * 1280 / w)), interpolation=cv2.INTER_AREA)
            out_p = IMG_DIR / f"vid_{int(time.time())}_f{k:02d}.jpg"
            cv2.imwrite(str(out_p), fr, [cv2.IMWRITE_JPEG_QUALITY, 94])
            added.append(out_p.name)
        cap.release()
        tmp_vid.unlink(missing_ok=True)
    else:
        raise HTTPException(400, "Chỉ hỗ trợ ảnh (.jpg/.png) hoặc video (.mp4/.avi/.mkv)")
    return {"ok": True, "added": added}

@app.post("/api/export")
def export_dataset():
    sem_dir = EXPORT_DIR / "semantic_masks"
    yolo_img = EXPORT_DIR / "yolo_seg" / "images"
    yolo_lbl = EXPORT_DIR / "yolo_seg" / "labels"
    for d in [sem_dir, yolo_img, yolo_lbl]:
        d.mkdir(parents=True, exist_ok=True)

    coco = {
        "info": {"description": "QNS An Khe Sugarcane Stalk & Leaf Trash Dataset"},
        "categories": [{"id": cid, "name": info["key"], "vi_name": info["name"]} for cid, info in CLASS_INFO.items()],
        "images": [],
        "annotations": [],
    }
    ann_id = 1
    exported_count = 0

    for img_idx, p in enumerate(list_image_files(), start=1):
        mpath = MASK_DIR / f"{p.stem}.png"
        ipath = INST_DIR / f"{p.stem}.json"
        if not mpath.exists():
            continue
        im = cv2.imread(str(p))
        m = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
        if im is None or m is None or (m > 0).sum() < 500:
            continue

        h, w = im.shape[:2]
        exported_count += 1
        cv2.imwrite(str(sem_dir / f"{p.stem}_mask.png"), m)
        cv2.imwrite(str(yolo_img / p.name), im)

        coco["images"].append({"id": img_idx, "file_name": p.name, "width": w, "height": h})
        yolo_lines = []

        # Prefer saved instances for crisp per-stalk COCO/YOLO-Seg export; fallback to mask contours
        insts = json.loads(ipath.read_text(encoding="utf-8")) if ipath.exists() else []
        if insts:
            for obj in insts:
                cid = int(obj["class_id"])
                for poly in obj.get("polygons", []):
                    if len(poly) < 3: continue
                    pts = np.array(poly, dtype=np.float32)
                    area = float(cv2.contourArea(pts))
                    if area < 20: continue
                    x0, y0, bw, bh = cv2.boundingRect(pts.astype(np.int32))
                    seg_flat = [round(float(v), 1) for pt in poly for v in pt]
                    coco["annotations"].append({
                        "id": ann_id, "image_id": img_idx, "category_id": cid,
                        "segmentation": [seg_flat], "area": round(area, 1),
                        "bbox": [int(x0), int(y0), int(bw), int(bh)], "iscrowd": 0,
                    })
                    ann_id += 1
                    norm = [f"{pt[0]/w:.5f} {pt[1]/h:.5f}" for pt in poly]
                    yolo_lines.append(f"{cid - 1} " + " ".join(norm))
        else:
            for cid in range(1, 6):
                cnts, _ = cv2.findContours((m == cid).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in cnts:
                    area = float(cv2.contourArea(c))
                    if area < 30: continue
                    approx = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2)
                    if len(approx) < 3: continue
                    x0, y0, bw, bh = cv2.boundingRect(approx)
                    seg_flat = [round(float(v), 1) for pt in approx for v in pt]
                    coco["annotations"].append({
                        "id": ann_id, "image_id": img_idx, "category_id": cid,
                        "segmentation": [seg_flat], "area": round(area, 1),
                        "bbox": [int(x0), int(y0), int(bw), int(bh)], "iscrowd": 0,
                    })
                    ann_id += 1
                    norm = [f"{pt[0]/w:.5f} {pt[1]/h:.5f}" for pt in approx]
                    yolo_lines.append(f"{cid - 1} " + " ".join(norm))

        (yolo_lbl / f"{p.stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

    coco_path = EXPORT_DIR / "coco_instances.json"
    coco_path.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    yaml_txt = (
        f"path: {str(EXPORT_DIR / 'yolo_seg')}\n"
        "train: images\nval: images\nnames:\n"
        + "\n".join([f"  {cid-1}: {info['key']}" for cid, info in CLASS_INFO.items()])
        + "\n"
    )
    (EXPORT_DIR / "yolo_seg" / "dataset.yaml").write_text(yaml_txt, encoding="utf-8")
    return {
        "ok": True,
        "exported_images": exported_count,
        "total_annotations": ann_id - 1,
        "export_dir": str(EXPORT_DIR),
        "coco_file": str(coco_path),
    }

class TrainReq(BaseModel):
    steps: int = 160

def _train_worker(total_steps: int):
    global train_state
    t_start = time.perf_counter()
    with gpu_lock:
        try:
            train_state.update({
                "running": True, "step": 0, "total_steps": total_steps,
                "loss": None, "status": "Đang nạp dữ liệu đã vẽ tay...", "error": None,
            })
            # Collect all hand-labeled pairs (at least 5% pixels labeled)
            pairs = []
            for p in list_image_files():
                mp = MASK_DIR / f"{p.stem}.png"
                if not mp.exists(): continue
                m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if m is None or (m > 0).mean() < 0.05: continue
                im = cv2.imread(str(p))
                pairs.append((im, m))

            if len(pairs) == 0:
                raise RuntimeError("Chưa có ảnh nào được vẽ nhãn (cần vẽ ít nhất 1 ảnh trước khi train).")

            train_state["labeled_images_used"] = len(pairs)
            train_state["status"] = f"Đang tải SegFormer-B2 trên {len(pairs)} ảnh vẽ tay..."
            unload_sam_for_training()

            mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
            std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

            model = SugarcaneSegFormerB2(num_classes=6).to(device)
            opt = torch.optim.AdamW([
                {"params": model.encoder.parameters(), "lr": 1.2e-4},
                {"params": model.decoder.parameters(), "lr": 7e-4},
            ], weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
            scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None
            cls_w = torch.tensor([0.0, 1.8, 2.0, 1.0, 1.3, 1.0], device=device)

            model.train()
            train_state["status"] = "Đang huấn luyện SegFormer-B2 + StripPool..."
            for step in range(1, total_steps + 1):
                imgs_b, masks_b = [], []
                crop_sz = 448
                for _ in range(4):
                    im, mk = random.choice(pairs)
                    h, w = im.shape[:2]
                    if h < crop_sz or w < crop_sz:
                        sc = max(crop_sz / h, crop_sz / w) * 1.05
                        im = cv2.resize(im, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_LINEAR)
                        mk = cv2.resize(mk, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_NEAREST)
                        h, w = im.shape[:2]
                    y0 = random.randint(0, h - crop_sz)
                    x0 = random.randint(0, w - crop_sz)
                    ic, mc = im[y0:y0+crop_sz, x0:x0+crop_sz], mk[y0:y0+crop_sz, x0:x0+crop_sz]
                    if random.random() < 0.5: ic, mc = cv2.flip(ic, 1), cv2.flip(mc, 1)
                    if random.random() < 0.3: ic, mc = cv2.flip(ic, 0), cv2.flip(mc, 0)
                    if random.random() < 0.5:
                        ic = np.clip(ic.astype(np.float32) * random.uniform(0.88, 1.12) + random.uniform(-12, 12), 0, 255).astype(np.uint8)
                    imgs_b.append(cv2.cvtColor(ic, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1) / 255.0)
                    masks_b.append(mc.astype(np.int64))

                xb = (torch.from_numpy(np.stack(imgs_b)).to(device) - mean_t) / std_t
                yb = torch.from_numpy(np.stack(masks_b)).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    logits = model(xb)
                    # Ignore class 0 (unlabeled pixels!) so partial masks never corrupt training!
                    ce = F.cross_entropy(logits, yb, weight=cls_w, ignore_index=0)
                    valid = (yb > 0)
                    probs = F.softmax(logits, dim=1)
                    oh = F.one_hot(yb.clamp(0, 5), num_classes=6).permute(0, 3, 1, 2).float()
                    vm = valid.unsqueeze(1).float()
                    inter = (probs[:, 1:] * oh[:, 1:] * vm).sum(dim=(0, 2, 3))
                    denom = (probs[:, 1:] * vm).sum(dim=(0, 2, 3)) + (oh[:, 1:] * vm).sum(dim=(0, 2, 3)) + 1e-5
                    dice = 1.0 - (2.0 * inter / denom).mean()
                    loss = ce + 0.7 * dice

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    opt.step()
                sched.step()
                train_state["step"] = step
                train_state["loss"] = round(float(loss.item()), 4)
                train_state["elapsed_sec"] = round(time.perf_counter() - t_start, 1)

            ckpt = EXPORT_DIR / "sugarcane_handlabeled_b2.pt"
            torch.save(model.state_dict(), str(ckpt))
            del model
            gc.collect()
            if device == "cuda": torch.cuda.empty_cache()

            train_state["checkpoint"] = str(ckpt)
            train_state["status"] = f"Hoàn tất! Đã lưu mô hình ({train_state['elapsed_sec']}s · loss={train_state['loss']})"
        except Exception as e:
            train_state["error"] = str(e)
            train_state["status"] = f"Lỗi: {e}"
        finally:
            train_state["running"] = False

@app.post("/api/train")
def start_train(req: TrainReq):
    if train_state["running"]:
        return {"ok": False, "message": "Đang huấn luyện rồi."}
    th = threading.Thread(target=_train_worker, args=(max(40, min(400, req.steps)),), daemon=True)
    th.start()
    return {"ok": True, "message": "Đã bắt đầu huấn luyện trên GPU."}

@app.get("/api/train/status")
def get_train_status():
    return train_state

class ModelPredictReq(BaseModel):
    image_id: str

@app.post("/api/predict_model")
def predict_with_trained_model(req: ModelPredictReq):
    ckpt = EXPORT_DIR / "sugarcane_handlabeled_b2.pt"
    if not ckpt.exists():
        raise HTTPException(400, "Chưa có mô hình đã huấn luyện. Hãy vẽ ít nhất 1 ảnh rồi bấm Huấn luyện trước.")
    safe_id = Path(req.image_id).name
    matches = [p for p in list_image_files() if p.stem == safe_id]
    if not matches:
        raise HTTPException(404, "Không tìm thấy ảnh")
    im = cv2.imread(str(matches[0]))
    h0, w0 = im.shape[:2]

    with gpu_lock:
        if train_state["running"]:
            raise HTTPException(409, "GPU đang huấn luyện, vui lòng chờ xong.")
        unload_sam_for_training()
        mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        model = SugarcaneSegFormerB2(num_classes=6).to(device)
        model.load_state_dict(torch.load(str(ckpt), map_location=device))
        model.eval()

        nw, nh = int(np.ceil(w0 / 32) * 32), int(np.ceil(h0 / 32) * 32)
        inp = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        x = (torch.from_numpy(rgb).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0 - mean_t) / std_t
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            logits = model(x)
            # Only predict classes 1..5
            pred_s = (torch.argmax(logits[:, 1:], dim=1)[0] + 1).byte().cpu().numpy()
        if device == "cuda": torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        del model
        gc.collect()
        if device == "cuda": torch.cuda.empty_cache()

    pred = cv2.resize(pred_s, (w0, h0), interpolation=cv2.INTER_NEAREST)
    ok, buf = cv2.imencode(".png", pred)
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return {"ok": True, "mask_png_b64": b64, "ms": round(ms, 1)}

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")
