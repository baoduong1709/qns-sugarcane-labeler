import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.6,max_split_size_mb:128")
import io
import gc
import json
import time
import uuid
import shutil
import base64
import re
import threading
import random
import traceback
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, UploadFile, File, Form, Query, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from transformers import SamModel, SamProcessor, SegformerConfig, SegformerModel, Dinov2Model

import tickets

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
IMG_DIR = DATA_DIR / "images"
MASK_DIR = DATA_DIR / "masks"
INST_DIR = DATA_DIR / "instances"
EXPORT_DIR = ROOT / "exports"
VERSIONS_DIR = EXPORT_DIR / "model_versions"
STATIC_DIR = ROOT / "static"
ACTIVE_CKPT = EXPORT_DIR / "sugarcane_handlabeled_b4.pt"
DINO_CKPT = EXPORT_DIR / "sugarcane_handlabeled_dinov2_large.pt"
DINO_MODEL_ID = "facebook/dinov2-large"
DINO_HIDDEN_DIM = 1024
DINO_UNFREEZE_FROM = 20  # Unfreeze top 4 blocks (20..23) + layernorm of 24-layer ViT-L/14
HISTORY_FILE = EXPORT_DIR / "model_history.json"

for d in [IMG_DIR, MASK_DIR, INST_DIR, EXPORT_DIR, VERSIONS_DIR, STATIC_DIR]:
    d.mkdir(parents=True, exist_ok=True)

NUM_CLASSES = 4  # 0 = chưa gán (ignore), 1 = Cây mía, 2 = Lá mía, 3 = Vật khác / nền
CLASS_INFO = {
    1: {"name": "Cây mía", "key": "sugarcane", "bgr": (248, 189, 56), "hex": "#38bdf8"},
    2: {"name": "Lá mía", "key": "leaf", "bgr": (11, 158, 245), "hex": "#f59e0b"},
    3: {"name": "Vật khác / nền", "key": "other", "bgr": (139, 116, 100), "hex": "#64748b"},
}

device = "cuda" if torch.cuda.is_available() else "cpu"
gpu_lock = threading.Lock()
io_lock = threading.Lock()
presence_lock = threading.Lock()

# Multi-user presence: client_id -> {user, image_id, ts}
active_editors = {}

# ==================== MODEL VERSIONING ====================
def load_model_history():
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    # Seed v1 metadata if checkpoint already exists from previous training
    if ACTIVE_CKPT.exists():
        mtime = datetime.fromtimestamp(ACTIVE_CKPT.stat().st_mtime).strftime("%d/%m %H:%M")
        hist = [{
            "version": 1,
            "mode": "initial",
            "trained_by": "Bảo Dương",
            "timestamp": mtime,
            "images_used": len(list(MASK_DIR.glob("*.png"))),
            "loss": None,
            "backup_file": None,
        }]
        HISTORY_FILE.write_text(json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")
        return hist
    return []

def save_model_history(hist):
    HISTORY_FILE.write_text(json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")

def get_model_summary():
    hist = load_model_history()
    has_ckpt = ACTIVE_CKPT.exists()
    latest = hist[-1] if hist else None
    backups = sorted(VERSIONS_DIR.glob("v*.pt"))
    return {
        "has_model": has_ckpt,
        "has_dino": DINO_CKPT.exists(),
        "engine": "B4 + DINOv2-L (370M)" if DINO_CKPT.exists() else "SegFormer-B4",
        "version": latest["version"] if latest else 0,
        "latest": latest,
        "history_count": len(hist),
        "history": hist,
        "can_rollback": len(backups) > 0,
        "size_mb": round(ACTIVE_CKPT.stat().st_size / (1024 * 1024), 1) if has_ckpt else 0.0,
    }

# ==================== LAZY MODEL HOLDERS ====================
sam_proc = None
sam_model = None
emb_cache = {}
b2_model = None
b2_mtime = 0.0
b2_device = None
dino_backbone = None
dino_head = None
dino_mtime = 0.0
dino_device = None

def _build_b4_config():
    return SegformerConfig(
        num_channels=3,
        num_encoder_blocks=4,
        depths=[3, 8, 27, 3],
        sr_ratios=[8, 4, 2, 1],
        hidden_sizes=[64, 128, 320, 512],
        patch_sizes=[7, 3, 3, 3],
        strides=[4, 2, 2, 2],
        num_attention_heads=[1, 2, 5, 8],
        mlp_ratios=[4, 4, 4, 4],
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        classifier_dropout_prob=0.1,
        initializer_range=0.02,
        drop_path_rate=0.1,
        layer_norm_eps=1e-6,
        decoder_hidden_size=768,
        reshape_last_stage=True,
    )

train_state = {
    "running": False,
    "step": 0,
    "total_steps": 0,
    "loss": None,
    "status": "Sẵn sàng huấn luyện",
    "elapsed_sec": 0.0,
    "labeled_images_used": 0,
    "trained_by": "",
    "mode": "continue",
    "checkpoint": str(ACTIVE_CKPT) if ACTIVE_CKPT.exists() else None,
    "error": None,
    "run_id": None,
}

def unload_b2_model():
    global b2_model, b2_mtime, b2_device
    if b2_model is not None:
        del b2_model
        b2_model = None
        b2_mtime = 0.0
        b2_device = None
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

def unload_dino_model():
    global dino_backbone, dino_head, dino_mtime, dino_device
    if dino_head is not None or dino_backbone is not None:
        dino_head = None
        dino_backbone = None
        dino_mtime = 0.0
        dino_device = None
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

def load_sam():
    global sam_proc, sam_model
    if sam_model is None:
        unload_b2_model()
        unload_dino_model()
        print("[SAM] Loading facebook/sam-vit-base on", device)
        try:
            sam_proc = SamProcessor.from_pretrained("facebook/sam-vit-base", local_files_only=True)
            sam_model = SamModel.from_pretrained(
                "facebook/sam-vit-base",
                dtype=torch.float16 if device == "cuda" else torch.float32,
                local_files_only=True,
            ).to(device)
        except Exception:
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
def get_sam_embedding(image_id: str, img_path: Path):
    proc, model = load_sam()
    if image_id in emb_cache:
        return emb_cache[image_id]
    if len(emb_cache) >= 2:
        emb_cache.pop(next(iter(emb_cache)))
    with Image.open(str(img_path)) as pil_raw:
        pil_img = pil_raw.convert("RGB")
    inputs = proc(images=pil_img, return_tensors="pt")
    pv = inputs["pixel_values"].to(device)
    if device == "cuda":
        pv = pv.half()
    emb = model.get_image_embeddings(pv)
    val = (emb, inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())
    del pv, inputs, pil_img
    emb_cache[image_id] = val
    return val

# ==================== SEGFORMER-B2 + STRIP POOLING + FULL-RES EDGE SKIP ====================
class StripPoolingDecoderB2(nn.Module):
    def __init__(self, in_channels=(64, 128, 320, 512), embed_dim=192):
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
        self.feat_head = nn.Sequential(
            nn.Conv2d(512, 160, 3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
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
        return self.feat_head(torch.cat([x, torch.sigmoid(ph + pv) * x], dim=1))

class SugarcaneSegFormerB4(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        super().__init__()
        if pretrained:
            self.encoder = SegformerModel.from_pretrained("nvidia/segformer-b4-finetuned-ade-512-512")
        else:
            self.encoder = SegformerModel(_build_b4_config())
        self.decoder = StripPoolingDecoderB2((64, 128, 320, 512), embed_dim=192)
        # Full-Res Detail Skip branches: capture crisp 1/2-res & 1/1-res stalk/leaf boundaries directly from RGB
        self.stem_full = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.stem_half = nn.Sequential(
            nn.Conv2d(24, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.refine_half = nn.Sequential(
            nn.Conv2d(160 + 32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.refine_full = nn.Sequential(
            nn.Conv2d(64 + 24, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, num_classes, 1),
        )

    def forward(self, pixel_values):
        H, W = pixel_values.shape[-2:]
        hs = self.encoder(pixel_values=pixel_values, output_hidden_states=True).hidden_states
        f_q4 = self.decoder(hs)
        s_full = self.stem_full(pixel_values)
        s_half = self.stem_half(s_full)
        f_half = self.refine_half(torch.cat([
            F.interpolate(f_q4, size=s_half.shape[-2:], mode="bilinear", align_corners=False),
            s_half,
        ], dim=1))
        return self.refine_full(torch.cat([
            F.interpolate(f_half, size=(H, W), mode="bilinear", align_corners=False),
            s_full,
        ], dim=1))

# ==================== DINOV2-LARGE (304M) MULTI-LAYER DPT + FULL-RES EDGE SKIP ====================
class SugarcaneDINOv2Head(nn.Module):
    """Multi-layer DPT + StripPooling + Full-Res RGB Edge Skip decoder paired with
    facebook/dinov2-large (ViT-L/14, 304M params, 24 layers, top 4 blocks unfrozen)."""
    def __init__(self, in_dim=DINO_HIDDEN_DIM, embed_dim=192, num_classes=NUM_CLASSES):
        super().__init__()
        self.projs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(in_dim, embed_dim, 1, bias=False), nn.BatchNorm2d(embed_dim), nn.ReLU(inplace=True))
            for _ in range(4)
        ])
        self.fuse_in = nn.Sequential(
            nn.Conv2d(embed_dim * 4, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.conv_h = nn.Conv2d(256, 256, kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.conv_v = nn.Conv2d(256, 256, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.sem_head = nn.Sequential(
            nn.Conv2d(512, 160, 3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
        )
        self.stem_full = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.stem_half = nn.Sequential(
            nn.Conv2d(24, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.refine_q4 = nn.Sequential(
            nn.Conv2d(160, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )
        self.refine_half = nn.Sequential(
            nn.Conv2d(96 + 32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.refine_full = nn.Sequential(
            nn.Conv2d(64 + 24, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, num_classes, 1),
        )

    def forward(self, feats_4, pixel_values):
        H, W = pixel_values.shape[-2:]
        x = self.fuse_in(torch.cat([p(f) for p, f in zip(self.projs, feats_4)], dim=1))
        h, w = x.shape[-2:]
        ph = F.interpolate(self.conv_h(F.adaptive_avg_pool2d(x, (h, 1))), size=(h, w), mode="bilinear", align_corners=False)
        pv = F.interpolate(self.conv_v(F.adaptive_avg_pool2d(x, (1, w))), size=(h, w), mode="bilinear", align_corners=False)
        f_sem = self.sem_head(torch.cat([x, torch.sigmoid(ph + pv) * x], dim=1))
        f_q4 = self.refine_q4(F.interpolate(f_sem, size=(max(1, H // 4), max(1, W // 4)), mode="bilinear", align_corners=False))
        s_full = self.stem_full(pixel_values)
        s_half = self.stem_half(s_full)
        f_half = self.refine_half(torch.cat([
            F.interpolate(f_q4, size=s_half.shape[-2:], mode="bilinear", align_corners=False),
            s_half,
        ], dim=1))
        return self.refine_full(torch.cat([
            F.interpolate(f_half, size=(H, W), mode="bilinear", align_corners=False),
            s_full,
        ], dim=1))

def _extract_dinov2_4layers(backbone, pixel_values, train_top4: bool = False):
    """Extract 4 multi-depth feature maps (layers 6, 12, 18, 24) from DINOv2-Large (ViT-L/14).
    During training, layers 0..19 run frozen under no_grad (low VRAM) while layers 20..23 + layernorm
    propagate gradients to adapt high-level 3D sugarcane/leaf geometry."""
    B, _, H, W = pixel_values.shape
    gh, gw = H // 14, W // 14
    saved = {}
    if train_top4:
        with torch.no_grad():
            x = backbone.embeddings(pixel_values.half() if pixel_values.is_cuda else pixel_values)
            for idx in range(DINO_UNFREEZE_FROM):
                out = backbone.encoder.layer[idx](x)
                x = out[0] if isinstance(out, tuple) else out
                if idx in (5, 11, 17):
                    saved[idx] = x.detach()
        x = x.float()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=pixel_values.is_cuda):
            for idx in range(DINO_UNFREEZE_FROM, len(backbone.encoder.layer)):
                out = backbone.encoder.layer[idx](x)
                x = out[0] if isinstance(out, tuple) else out
            x = backbone.layernorm(x)
            saved[23] = x
    else:
        out = backbone(pixel_values=pixel_values, output_hidden_states=True)
        hs = out.hidden_states
        saved = {5: hs[6], 11: hs[12], 17: hs[18], 23: hs[24]}
    feats = []
    for key in (5, 11, 17, 23):
        t = saved[key][:, 1:, :].transpose(1, 2).reshape(B, DINO_HIDDEN_DIM, gh, gw)
        feats.append(t)
    return feats

# ==================== FASTAPI APP ====================
app = FastAPI(title="QNS Sugarcane Smart Labeler — Team Shared Server")

def list_image_files():
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    return sorted([p for p in IMG_DIR.iterdir() if p.suffix.lower() in exts])

def get_editors_by_image():
    now = time.time()
    by_img = {}
    with presence_lock:
        stale = [cid for cid, info in active_editors.items() if now - info["ts"] > 22.0]
        for cid in stale:
            active_editors.pop(cid, None)
        for cid, info in active_editors.items():
            img_id = info.get("image_id")
            if img_id:
                by_img.setdefault(img_id, []).append({"client_id": cid, "user": info["user"]})
        online_users = sorted({info["user"] for info in active_editors.values()})
    return by_img, online_users

_img_dim_cache = {}
_mask_stat_cache = {}

def _get_image_dims(p: Path):
    mt = p.stat().st_mtime
    key = str(p)
    cached = _img_dim_cache.get(key)
    if cached and cached[0] == mt:
        return cached[1], cached[2]
    with Image.open(key) as pil_im:
        w, h = pil_im.size
    _img_dim_cache[key] = (mt, w, h)
    return w, h

def mask_stats(image_id: str):
    mpath = MASK_DIR / f"{image_id}.png"
    ipath = INST_DIR / f"{image_id}.json"
    m_mt = mpath.stat().st_mtime if mpath.exists() else 0.0
    i_mt = ipath.stat().st_mtime if ipath.exists() else 0.0
    cached = _mask_stat_cache.get(image_id)
    if cached and cached[0] == (m_mt, i_mt):
        return cached[1]
    n_inst = 0
    if i_mt > 0.0:
        try:
            n_inst = len(json.loads(ipath.read_text(encoding="utf-8")))
        except Exception:
            n_inst = 0
    if m_mt == 0.0:
        res = {"labeled_pct": 0.0, "instances": n_inst, "classes": {}, "cane_px": 0, "leaf_px": 0}
        _mask_stat_cache[image_id] = ((m_mt, i_mt), res)
        return res
    m = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return {"labeled_pct": 0.0, "instances": n_inst, "classes": {}, "cane_px": 0, "leaf_px": 0}
    tot = m.size
    labeled = int((m > 0).sum())
    cls_counts = {str(c): round(float((m == c).sum() / max(1, tot) * 100.0), 1) for c in range(1, NUM_CLASSES)}
    res = {
        "labeled_pct": round(labeled / max(1, tot) * 100.0, 1),
        "instances": n_inst,
        "classes": cls_counts,
        "cane_px": int((m == 1).sum()),
        "leaf_px": int((m == 2).sum()),
    }
    _mask_stat_cache[image_id] = ((m_mt, i_mt), res)
    return res

def ticket_summary():
    return tickets.summarize({p.stem: mask_stats(p.stem) for p in list_image_files()})

@app.get("/")
def root():
    return FileResponse(str(STATIC_DIR / "index.html"))

class PresenceReq(BaseModel):
    client_id: str
    user: str
    image_id: Optional[str] = None

@app.post("/api/presence")
def update_presence(req: PresenceReq):
    user_clean = (req.user or "Thành viên").strip()[:28]
    with presence_lock:
        active_editors[req.client_id] = {
            "user": user_clean,
            "image_id": req.image_id,
            "ts": time.time(),
        }
    by_img, online_users = get_editors_by_image()
    return {"ok": True, "online_users": online_users, "editors_by_image": by_img}

@app.get("/api/images")
def get_images():
    by_img, online_users = get_editors_by_image()
    approved = tickets.load()["approved"]
    items = []
    for p in list_image_files():
        try:
            w, h = _get_image_dims(p)
        except Exception:
            continue
        st = mask_stats(p.stem)
        items.append({
            "id": p.stem,
            "filename": p.name,
            "width": w,
            "height": h,
            "url": f"/api/image/{p.name}",
            "editors": by_img.get(p.stem, []),
            "approved": approved.get(p.stem),
            **st,
        })
    return {
        "images": items,
        "classes": CLASS_INFO,
        "device": device,
        "online_users": online_users,
        "model": get_model_summary(),
        **ticket_summary(),
    }

def _require_image(image_id: str):
    if not any(p.stem == image_id for p in list_image_files()):
        raise HTTPException(404, "Không tìm thấy ảnh")

@app.get("/api/runs")
def list_runs():
    return {"runs": ticket_summary()["runs"]}

@app.post("/api/runs")
def create_run(req: tickets.RunReq = tickets.RunReq()):
    return {"id": tickets.create_run(req.name), **ticket_summary()}

@app.put("/api/runs/{run_id}")
def rename_run(run_id: str, req: tickets.RunReq):
    tickets.rename_run(run_id, req.name)
    return {"id": run_id, **ticket_summary()}

@app.post("/api/tickets")
def create_ticket(req: tickets.TicketReq):
    return {"id": tickets.save_ticket(req), **ticket_summary()}

@app.put("/api/tickets/{ticket_id}")
def update_ticket(ticket_id: str, req: tickets.TicketReq):
    return {"id": tickets.save_ticket(req, ticket_id), **ticket_summary()}

@app.delete("/api/tickets/{ticket_id}")
def remove_ticket(ticket_id: str):
    tickets.delete_ticket(ticket_id)
    return ticket_summary()

class AssignReq(BaseModel):
    image_id: str
    ticket_id: Optional[str] = None

@app.post("/api/assign")
def assign_image(req: AssignReq):
    _require_image(req.image_id)
    tickets.assign(req.image_id, req.ticket_id)
    return ticket_summary()

class ApproveReq(BaseModel):
    image_id: str
    approved: bool
    user: str = "Thành viên"

@app.post("/api/approve")
def approve_image(req: ApproveReq):
    _require_image(req.image_id)
    if req.approved:
        if mask_stats(req.image_id)["labeled_pct"] <= 0:
            raise HTTPException(400, "Ảnh chưa có nhãn để duyệt.")
        tickets.approve(req.image_id, req.user.strip()[:28] or "Thành viên", datetime.now().strftime("%d/%m %H:%M"))
    else:
        tickets.unapprove(req.image_id)
    return {"approved": tickets.load()["approved"].get(req.image_id), **ticket_summary()}

@app.get("/api/report.csv")
def ticket_report():
    return Response(
        tickets.report_csv(ticket_summary()), media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="tap-chat-theo-xe-{datetime.now():%Y%m%d-%H%M}.csv"'},
    )

@app.get("/api/model/info")
def get_model_info():
    return get_model_summary()

@app.post("/api/model/rollback")
def rollback_model():
    with gpu_lock:
        if train_state["running"]:
            raise HTTPException(409, "Đang huấn luyện, không thể quay lại bản cũ lúc này.")
        backups = sorted(VERSIONS_DIR.glob("v*.pt"))
        if not backups:
            raise HTTPException(400, "Chưa có bản sao lưu trước đó để khôi phục.")
        prev_ckpt = backups[-1]
        shutil.copy2(str(prev_ckpt), str(ACTIVE_CKPT))
        prev_ckpt.unlink(missing_ok=True)
        hist = load_model_history()
        if len(hist) > 1:
            hist.pop()
            save_model_history(hist)
    return {"ok": True, "model": get_model_summary()}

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
    with io_lock:
        instances = json.loads(ipath.read_text(encoding="utf-8")) if ipath.exists() else []
        mask_b64 = base64.b64encode(mpath.read_bytes()).decode("ascii") if mpath.exists() else None
    return {"image_id": safe_id, "mask_png_b64": mask_b64, "instances": instances}

class SamPredictReq(BaseModel):
    image_id: str
    points: List[List[float]]
    labels: List[int]
    scale_idx: int = 0

_sam_call_count = 0

@app.post("/api/sam/predict")
def sam_predict(req: SamPredictReq):
    global _sam_call_count
    safe_id = Path(req.image_id).name
    matches = [p for p in list_image_files() if p.stem == safe_id]
    if not matches:
        raise HTTPException(404, "Image not found")
    if not req.points:
        return {"polygons": [], "area_px": 0, "score": 0.0, "ms": 0.0}

    t0 = time.perf_counter()
    with gpu_lock:
        if train_state["running"]:
            raise HTTPException(409, "GPU đang huấn luyện model chung cho nhóm, vui lòng đợi vài giây.")
        proc, model = load_sam()
        emb, orig_sz, reshaped_sz = get_sam_embedding(safe_id, matches[0])
        # Scale points directly without re-decoding or resizing the full image (zero memory churn!)
        sy = float(reshaped_sz[0, 0]) / float(orig_sz[0, 0])
        sx = float(reshaped_sz[0, 1]) / float(orig_sz[0, 1])
        pts_scaled = [[float(p[0]) * sx, float(p[1]) * sy] for p in req.points]
        pts_t = torch.tensor([[pts_scaled]], dtype=torch.float16 if device == "cuda" else torch.float32, device=device)
        lbl_t = torch.tensor([[[int(l) for l in req.labels]]], dtype=torch.int64, device=device)
        with torch.no_grad():
            out = model(
                image_embeddings=emb,
                input_points=pts_t,
                input_labels=lbl_t,
                multimask_output=True,
            )
            masks_up = proc.image_processor.post_process_masks(
                out.pred_masks.float().cpu(), orig_sz, reshaped_sz
            )[0][0]
            scores = out.iou_scores.float().cpu()[0][0].numpy().copy()
        cand_masks = [(masks_up[i].numpy() > 0).astype(np.uint8) for i in range(3)]
        del out, masks_up, pts_t, lbl_t
        _sam_call_count += 1
        if _sam_call_count % 25 == 0:
            gc.collect()

    order_by_area = np.argsort([int(m.sum()) for m in cand_masks])
    idx = int(np.argmax(scores)) if req.scale_idx < 0 else int(order_by_area[max(0, min(2, req.scale_idx))])
    mask = cand_masks[idx]
    ms = (time.perf_counter() - t0) * 1000.0

    pos_pts = [(int(round(p[0])), int(round(p[1]))) for p, l in zip(req.points, req.labels) if l == 1]
    if pos_pts:
        _, lbl_map = cv2.connectedComponents(mask)
        h_m, w_m = mask.shape
        keep_ids = {int(lbl_map[py, px]) for px, py in pos_pts if 0 <= py < h_m and 0 <= px < w_m and int(lbl_map[py, px]) > 0}
        if keep_ids:
            filtered = np.zeros_like(mask)
            for lid in keep_ids:
                filtered[lbl_map == lid] = 1
            mask = filtered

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
    mask_png_b64: str
    instances: List[dict]

@app.post("/api/save_mask")
def save_mask(req: SaveMaskReq):
    safe_id = Path(req.image_id).name
    raw = base64.b64decode(req.mask_png_b64.split(",")[-1])
    arr = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise HTTPException(400, "Invalid mask PNG")
    mask = (img[:, :, 2] if (img.ndim == 3 and img.shape[2] >= 3) else (img[:, :, 0] if img.ndim == 3 else img))
    mask = np.clip(mask, 0, NUM_CLASSES - 1).astype(np.uint8)

    with io_lock:
        tickets.unapprove(safe_id)  # nhãn đổi thì phải duyệt lại, trước khi ghi để huấn luyện không lấy nhầm
        tmp_m = MASK_DIR / f"._tmp_{safe_id}.png"
        cv2.imwrite(str(tmp_m), mask)
        os.replace(str(tmp_m), str(MASK_DIR / f"{safe_id}.png"))
        tmp_i = INST_DIR / f"._tmp_{safe_id}.json"
        tmp_i.write_text(json.dumps(req.instances, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp_i), str(INST_DIR / f"{safe_id}.json"))
    return {"ok": True, **mask_stats(safe_id), **ticket_summary()}

def _media_stem(prefix: str):
    # Mã ngẫu nhiên đi kèm giây, để hai file tải cùng giây không ghi đè nhau
    return f"{prefix}_{int(time.time())}_{uuid.uuid4().hex[:6]}"

@app.post("/api/upload")
async def upload_media(file: UploadFile = File(...), run_id: Optional[str] = Form(None), run_id_q: Optional[str] = Query(None, alias="run_id")):
    run_id = run_id or run_id_q
    if run_id:
        tickets.require_run(run_id)  # sai id thì dừng trước khi ghi file
    name = Path(file.filename or "").name
    ext = Path(name).suffix.lower()
    content = await file.read()
    added = []
    if ext in {".jpg", ".jpeg", ".png", ".webp"}:
        safe = re.sub(r"[^\w-]+", "_", Path(name).stem)[:24]
        stem = f"{_media_stem('up')}_{safe}"
        out_p = IMG_DIR / f"{stem}.jpg"
        im = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            raise HTTPException(400, "Không đọc được file ảnh")
        h, w = im.shape[:2]
        if w > 1400:
            im = cv2.resize(im, (1400, int(h * 1400 / w)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_p), im, [cv2.IMWRITE_JPEG_QUALITY, 94])
        added.append(out_p.name)
    elif ext in {".mp4", ".avi", ".mkv", ".mov"}:
        tmp_vid = DATA_DIR / f"_tmp_{uuid.uuid4().hex}{ext}"
        tmp_vid.write_bytes(content)
        vid = _media_stem("vid")
        cap = cv2.VideoCapture(str(tmp_vid))
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))  # file hỏng báo -1
        picks = np.linspace(0, max(0, total - 1), min(6, total)).astype(int)
        for k, fidx in enumerate(picks, start=1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
            ok, fr = cap.read()
            if not ok: continue
            h, w = fr.shape[:2]
            if w > 1280:
                fr = cv2.resize(fr, (1280, int(h * 1280 / w)), interpolation=cv2.INTER_AREA)
            out_p = IMG_DIR / f"{vid}_f{k:02d}.jpg"
            cv2.imwrite(str(out_p), fr, [cv2.IMWRITE_JPEG_QUALITY, 94])
            added.append(out_p.name)
        cap.release()
        tmp_vid.unlink(missing_ok=True)
        if not added:
            raise HTTPException(400, "Không đọc được video")
    else:
        raise HTTPException(400, "Chỉ hỗ trợ ảnh (.jpg/.png) hoặc video (.mp4/.avi/.mkv)")
    if run_id:
        tickets.add_run_images(run_id, [Path(n).stem for n in added])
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
                    coco["annotations"].append({
                        "id": ann_id, "image_id": img_idx, "category_id": cid,
                        "segmentation": [[round(float(v), 1) for pt in poly for v in pt]],
                        "area": round(area, 1), "bbox": [int(x0), int(y0), int(bw), int(bh)], "iscrowd": 0,
                    })
                    ann_id += 1
                    yolo_lines.append(f"{cid - 1} " + " ".join(f"{pt[0]/w:.5f} {pt[1]/h:.5f}" for pt in poly))
        else:
            for cid in range(1, NUM_CLASSES):
                cnts, _ = cv2.findContours((m == cid).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in cnts:
                    area = float(cv2.contourArea(c))
                    if area < 30: continue
                    approx = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2)
                    if len(approx) < 3: continue
                    x0, y0, bw, bh = cv2.boundingRect(approx)
                    coco["annotations"].append({
                        "id": ann_id, "image_id": img_idx, "category_id": cid,
                        "segmentation": [[round(float(v), 1) for pt in approx for v in pt]],
                        "area": round(area, 1), "bbox": [int(x0), int(y0), int(bw), int(bh)], "iscrowd": 0,
                    })
                    ann_id += 1
                    yolo_lines.append(f"{cid - 1} " + " ".join(f"{pt[0]/w:.5f} {pt[1]/h:.5f}" for pt in approx))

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
    }

class TrainReq(BaseModel):
    steps: int = 300
    continue_from_existing: bool = True
    trained_by: str = "Thành viên"
    run_id: Optional[str] = None

def _extract_cutouts_and_bgs(pairs):
    """Extract clean isolated foreground cutouts (1=Cây mía, 2=Lá mía) and background patches (3=Vật khác / nền)
    strictly from isolated specimen sheets (where background class 3 > 40%) so dense tangled piles are never
    chopped into broken giant blobs."""
    cutouts = {1: [], 2: []}
    bg_patches = []
    for im, mk in pairs:
        h, w = im.shape[:2]
        bg_ratio = float((mk == 3).mean())
        if bg_ratio < 0.40:
            continue
        bg_mask = (mk == 3).astype(np.uint8)
        for _ in range(16):
            ps = min(256, h, w)
            y0 = random.randint(0, h - ps)
            x0 = random.randint(0, w - ps)
            if bg_mask[y0:y0+ps, x0:x0+ps].mean() > 0.85:
                bg_patches.append(im[y0:y0+ps, x0:x0+ps].copy())
                if len(bg_patches) >= 12:
                    break
        max_comp_area = int(0.15 * h * w)
        for cid in (1, 2):
            bin_m = (mk == cid).astype(np.uint8)
            if bin_m.sum() < 250:
                continue
            n_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(bin_m)
            for lid in range(1, n_lbl):
                area = int(stats[lid, cv2.CC_STAT_AREA])
                if area < 300 or area > max_comp_area:
                    continue
                x = int(stats[lid, cv2.CC_STAT_LEFT])
                y = int(stats[lid, cv2.CC_STAT_TOP])
                bw = int(stats[lid, cv2.CC_STAT_WIDTH])
                bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
                # Preserve full crisp sugarcane stalk rind (no erosion on class 1); gentle 1px trim on thick leaves only
                sub_m = (lbl_map[y:y+bh, x:x+bw] == lid).astype(np.uint8)
                if cid == 2 and min(bw, bh) >= 16:
                    sub_m = cv2.erode(sub_m, np.ones((3, 3), np.uint8), iterations=1)
                if sub_m.sum() < 150:
                    continue
                cutouts[cid].append((im[y:y+bh, x:x+bw].copy(), sub_m, cid))
    return cutouts, bg_patches

def _rotate_scale_cutout(patch_bgr, patch_m, scale: float, angle_deg: float):
    h, w = patch_bgr.shape[:2]
    nh = max(6, int(round(h * scale)))
    nw = max(6, int(round(w * scale)))
    p_img = cv2.resize(patch_bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    p_msk = cv2.resize(patch_m, (nw, nh), interpolation=cv2.INTER_NEAREST)
    rad = np.deg2rad(angle_deg)
    ca, sa = abs(np.cos(rad)), abs(np.sin(rad))
    out_w = max(8, int(round(nw * ca + nh * sa)))
    out_h = max(8, int(round(nw * sa + nh * ca)))
    M = cv2.getRotationMatrix2D((nw / 2.0, nh / 2.0), angle_deg, 1.0)
    M[0, 2] += (out_w - nw) / 2.0
    M[1, 2] += (out_h - nh) / 2.0
    r_img = cv2.warpAffine(p_img, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    r_msk = cv2.warpAffine(p_msk, M, (out_w, out_h), flags=cv2.INTER_NEAREST, borderValue=0)
    return r_img, r_msk

def _make_dense_copypaste_crop(crop_sz: int, cutouts: dict, bg_patches: list):
    """Synthesize a realistic tangled sugarcane + leaf trash pile with 100% pixel-accurate mask."""
    if bg_patches:
        bg = cv2.resize(random.choice(bg_patches), (crop_sz, crop_sz), interpolation=cv2.INTER_LINEAR)
        # Darken base to mimic deep shadows/crevices inside a real cane pile
        shade = random.uniform(0.22, 0.92)
        canvas = np.clip(bg.astype(np.float32) * shade, 0, 255).astype(np.uint8)
    else:
        val = random.randint(25, 95)
        canvas = np.full((crop_sz, crop_sz, 3), val, dtype=np.uint8)
    mask = np.full((crop_sz, crop_sz), 3, dtype=np.uint8)

    avail = [cid for cid in (1, 2) if cutouts[cid]]
    if not avail:
        return canvas, mask

    # Realistic pile composition: balanced leaves & crisscrossing sugarcane stalks
    n_items = random.randint(16, 36)
    base_weights = {1: 0.50, 2: 0.50}
    c_weights = [base_weights[c] for c in avail]

    # Put leaves slightly earlier so stalks naturally lie both over & under leaves without being swallowed
    chosen = random.choices(avail, weights=c_weights, k=n_items)
    chosen.sort(key=lambda c: (0 if c == 2 else 0.75) + random.uniform(0, 1.0))

    for cid in chosen:
        p_bgr, p_m, _ = random.choice(cutouts[cid])
        # Scale down macro cutouts (0.30x..0.95x) so stalks/leaves match medium-close & wide pile camera distances
        sc = random.uniform(0.30, 0.95)
        ang = random.uniform(0.0, 360.0)
        r_img, r_msk = _rotate_scale_cutout(p_bgr, p_m, sc, ang)
        rh, rw = r_msk.shape[:2]

        # Random placement (allow partial overhang past edges for natural framing)
        cx = random.randint(-rw // 3, crop_sz - rw // 3)
        cy = random.randint(-rh // 3, crop_sz - rh // 3)
        x0, y0 = max(0, cx), max(0, cy)
        x1, y1 = min(crop_sz, cx + rw), min(crop_sz, cy + rh)
        if x1 <= x0 or y1 <= y0:
            continue
        sx0, sy0 = x0 - cx, y0 - cy
        sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)

        m_sl = r_msk[sy0:sy1, sx0:sx1]
        if m_sl.sum() < 25:
            continue
        img_sl = r_img[sy0:sy1, sx0:sx1].astype(np.float32)
        # Per-object illumination variation (shaded lower cane vs bright top cane)
        gain = random.uniform(0.72, 1.20)
        bias = random.uniform(-10.0, 10.0)
        img_sl = np.clip(img_sl * gain + bias, 0, 255).astype(np.uint8)

        # Subtle contact shadow directly around pasted object for natural 3D depth
        dil = cv2.dilate(m_sl, np.ones((5, 5), np.uint8), iterations=1)
        shadow_ring = (dil > 0) & (m_sl == 0)
        roi = canvas[y0:y1, x0:x1]
        if shadow_ring.any():
            roi[shadow_ring] = (roi[shadow_ring].astype(np.float32) * 0.68).astype(np.uint8)
        fg = m_sl > 0
        roi[fg] = img_sl[fg]
        mask[y0:y1, x0:x1][fg] = cid

    return canvas, mask

def _sample_train_crop(crop_sz: int, pairs, dense_pairs, cutouts, bg_patches, use_copypaste: bool, cp_prob: float):
    r_pick = random.random()
    if use_copypaste and r_pick < cp_prob:
        ic, mc = _make_dense_copypaste_crop(crop_sz, cutouts, bg_patches)
    else:
        im, mk = random.choice(dense_pairs) if (dense_pairs and random.random() < 0.70) else random.choice(pairs)
        sc = random.uniform(0.55, 1.30)
        h0, w0 = im.shape[:2]
        nh = max(crop_sz + 4, int(round(h0 * sc)))
        nw = max(crop_sz + 4, int(round(w0 * sc)))
        im_s = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
        mk_s = cv2.resize(mk, (nw, nh), interpolation=cv2.INTER_NEAREST)
        y0 = random.randint(0, nh - crop_sz)
        x0 = random.randint(0, nw - crop_sz)
        ic = im_s[y0:y0+crop_sz, x0:x0+crop_sz]
        mc = mk_s[y0:y0+crop_sz, x0:x0+crop_sz]
        k_rot = random.randint(0, 3)
        if k_rot > 0:
            ic = np.rot90(ic, k_rot)
            mc = np.rot90(mc, k_rot)
        if random.random() < 0.5: ic, mc = cv2.flip(ic, 1), cv2.flip(mc, 1)
        if random.random() < 0.3: ic, mc = cv2.flip(ic, 0), cv2.flip(mc, 0)
    rgb_c = cv2.cvtColor(ic, cv2.COLOR_BGR2RGB).astype(np.float32)
    if random.random() < 0.15:
        rgb_c = cv2.GaussianBlur(rgb_c, (3, 3), 0)
    if random.random() < 0.6:
        rgb_c *= random.uniform(0.84, 1.16)
        rgb_c += random.uniform(-14.0, 14.0)
        np.clip(rgb_c, 0.0, 255.0, out=rgb_c)
    rgb_c *= (1.0 / 255.0)
    return rgb_c.transpose(2, 0, 1), mc

def _lovasz_grad(gt_sorted):
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1.0 - gt_sorted.float()).cumsum(0)
    jaccard = 1.0 - intersection / union.clamp_min(1e-6)
    if gt_sorted.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard

def _lovasz_softmax_loss(probs_fg, labels):
    """Direct differentiable Jaccard/mIoU surrogate (Lovász-Softmax, Berman et al.) over valid pixels."""
    valid = (labels > 0)
    if not valid.any():
        return probs_fg.sum() * 0.0
    lbl_v = labels[valid]
    probs_v = probs_fg.permute(0, 2, 3, 1)[valid]  # (N, C_fg)
    losses = []
    for c_idx in range(probs_v.shape[1]):
        fg = (lbl_v == (c_idx + 1)).float()
        if fg.sum() == 0:
            continue
        errors = (fg - probs_v[:, c_idx]).abs()
        err_sorted, perm = torch.sort(errors, dim=0, descending=True)
        fg_sorted = fg[perm]
        losses.append(torch.dot(err_sorted, _lovasz_grad(fg_sorted)))
    if not losses:
        return probs_fg.sum() * 0.0
    return sum(losses) / len(losses)

def _compute_boundary_focal_dice_loss(logits, yb, cls_w):
    yb_f = yb.unsqueeze(1).float()
    b_max = F.max_pool2d(yb_f, kernel_size=5, stride=1, padding=2)
    b_min = -F.max_pool2d(-yb_f, kernel_size=5, stride=1, padding=2)
    valid_f = (yb > 0).float()
    is_edge = ((b_max != b_min).squeeze(1).float()) * valid_f
    edge_w = (1.0 + 2.5 * is_edge) * valid_f
    ce_raw = F.cross_entropy(logits, yb, weight=cls_w, ignore_index=0, reduction="none")
    pt = torch.exp(-ce_raw)
    focal = (((1.0 - pt) ** 1.5) * ce_raw * edge_w).sum() / edge_w.sum().clamp_min(1.0)
    probs = F.softmax(logits.float(), dim=1)
    oh = F.one_hot(yb.clamp(0, NUM_CLASSES - 1), num_classes=NUM_CLASSES).permute(0, 3, 1, 2).float()
    vm = valid_f.unsqueeze(1)
    inter = (probs[:, 1:] * oh[:, 1:] * vm).sum(dim=(0, 2, 3))
    denom = (probs[:, 1:] * vm).sum(dim=(0, 2, 3)) + (oh[:, 1:] * vm).sum(dim=(0, 2, 3)) + 1e-5
    dice = 1.0 - (2.0 * inter / denom).mean()
    lovasz = _lovasz_softmax_loss(probs[:, 1:], yb)
    return focal + 0.55 * lovasz + 0.35 * dice

def _train_worker(total_steps: int, continue_from_existing: bool, trained_by: str, run_id: Optional[str] = None):
    global train_state
    t_start = time.perf_counter()
    dino_steps = 180
    grand_total = total_steps + dino_steps
    model = opt = sched = scaler = pairs = cutouts = bg_patches = None
    d_backbone = d_head = d_opt = d_sched = d_scaler = None
    with gpu_lock:
        try:
            train_state.update({
                "running": True, "step": 0, "total_steps": grand_total,
                "loss": None, "trained_by": trained_by, "run_id": run_id,
                "mode": "continue" if (continue_from_existing and ACTIVE_CKPT.exists()) else "scratch",
                "status": "Đang gom toàn bộ nhãn & trích mẫu Copy-Paste...", "error": None,
            })
            pairs = []
            with io_lock:
                approved = tickets.load()["approved"]
                for p in list_image_files():
                    if p.stem not in approved: continue
                    mp = MASK_DIR / f"{p.stem}.png"
                    if not mp.exists(): continue
                    m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                    if m is None or (m > 0).mean() < 0.05: continue
                    im = cv2.imread(str(p))
                    if im is None: continue
                    pairs.append((im, m))

            if len(pairs) == 0:
                raise RuntimeError("Chưa có ảnh nào đã duyệt với nhãn từ 5% diện tích trở lên.")

            cutouts, bg_patches = _extract_cutouts_and_bgs(pairs)
            n_fg_classes = sum(1 for cid in (1, 2) if cutouts[cid])
            n_cutouts = sum(len(v) for v in cutouts.values())
            use_copypaste = (n_fg_classes >= 2 and n_cutouts >= 4)
            dense_pairs = [(im, mk) for (im, mk) in pairs if float((mk == 3).mean()) < 0.40]
            cp_prob = 0.45 if dense_pairs else 0.65
            print(f"[Train Ensemble] Pairs={len(pairs)}, dense={len(dense_pairs)}, cutouts={n_cutouts}", flush=True)

            train_state["labeled_images_used"] = len(pairs)
            unload_sam_for_training()
            unload_b2_model()
            unload_dino_model()
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
            std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
            cls_w = torch.tensor([0.0, 1.38, 1.22, 0.90], device=device)

            # ==================== PHASE 1: SEGFORMER-B4 ====================
            resuming = bool(continue_from_existing and ACTIVE_CKPT.exists())
            model = SugarcaneSegFormerB4(num_classes=NUM_CLASSES, pretrained=(not resuming))
            if resuming:
                train_state["status"] = f"[1/2] Nạp SegFormer-B4 train tiếp ({len(pairs)} ảnh)..."
                sd = torch.load(str(ACTIVE_CKPT), map_location="cpu", weights_only=True)
                model.load_state_dict(sd)
                del sd
                gc.collect()
                lr_enc, lr_dec = 4.5e-5, 2.5e-4
            else:
                train_state["status"] = f"[1/2] Train mới SegFormer-B4 ({len(pairs)} ảnh)..."
                lr_enc, lr_dec = 9e-5, 6e-4
            model = model.to(device)

            head_params = (
                list(model.decoder.parameters())
                + list(model.stem_full.parameters())
                + list(model.stem_half.parameters())
                + list(model.refine_half.parameters())
                + list(model.refine_full.parameters())
            )
            opt = torch.optim.AdamW([
                {"params": model.encoder.parameters(), "lr": lr_enc},
                {"params": head_params, "lr": lr_dec},
            ], weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=8e-6)
            scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

            crop_sz = 384
            micro_bs = 2
            accum_steps = 2
            xb_np = np.empty((micro_bs, 3, crop_sz, crop_sz), dtype=np.float32)
            yb_np = np.empty((micro_bs, crop_sz, crop_sz), dtype=np.int64)

            model.train()
            train_state["status"] = f"[1/2] SegFormer-B4 ({len(pairs)} ảnh · {len(dense_pairs)} đống mía · {n_cutouts} mẫu)..."
            for step in range(1, total_steps + 1):
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                for _ac in range(accum_steps):
                    for bi in range(micro_bs):
                        xb_np[bi], yb_np[bi] = _sample_train_crop(crop_sz, pairs, dense_pairs, cutouts, bg_patches, use_copypaste, cp_prob)
                    xb = (torch.from_numpy(xb_np).to(device, non_blocking=True) - mean_t) / std_t
                    yb = torch.from_numpy(yb_np).to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                        logits = model(xb)
                        loss = _compute_boundary_focal_dice_loss(logits, yb, cls_w) / accum_steps
                    if scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    step_loss += float(loss.item())

                if scaler is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    old_scale = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    if scaler.get_scale() >= old_scale:
                        sched.step()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()

                train_state["step"] = step
                train_state["loss"] = round(step_loss, 4)
                train_state["elapsed_sec"] = round(time.perf_counter() - t_start, 1)

            # Save B4 checkpoint & free VRAM cleanly before Phase 2 (DINOv2-Base)
            hist = load_model_history()
            prev_ver = hist[-1]["version"] if hist else 0
            backup_name = None
            if ACTIVE_CKPT.exists():
                backup_name = f"v{prev_ver:03d}_{int(time.time())}.pt"
                shutil.copy2(str(ACTIVE_CKPT), str(VERSIONS_DIR / backup_name))
                old_bks = sorted(VERSIONS_DIR.glob("v*.pt"))
                for ob in old_bks[:-5]:
                    ob.unlink(missing_ok=True)

            tmp_ckpt = EXPORT_DIR / "._tmp_model.pt"
            torch.save(model.state_dict(), str(tmp_ckpt))
            os.replace(str(tmp_ckpt), str(ACTIVE_CKPT))
            b4_loss = train_state["loss"]
            model = opt = sched = scaler = None
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            # ==================== PHASE 2: DINOV2-LARGE (304M, TOP 4 BLOCKS UNFROZEN) ====================
            train_state["status"] = f"[2/2] Nạp DINOv2-Large (304M) mở khóa 4 tầng cuối..."
            try:
                d_backbone = Dinov2Model.from_pretrained(DINO_MODEL_ID, local_files_only=True)
            except Exception:
                d_backbone = Dinov2Model.from_pretrained(DINO_MODEL_ID)
            for p in d_backbone.parameters():
                p.requires_grad_(False)
            # Freeze embeddings + blocks 0..19 in FP16 for tiny VRAM; unfreeze top 4 blocks (20..23) + layernorm in FP32
            if device == "cuda":
                d_backbone.embeddings = d_backbone.embeddings.half().to("cuda")
                for i in range(DINO_UNFREEZE_FROM):
                    d_backbone.encoder.layer[i] = d_backbone.encoder.layer[i].half().to("cuda")
                for i in range(DINO_UNFREEZE_FROM, len(d_backbone.encoder.layer)):
                    d_backbone.encoder.layer[i] = d_backbone.encoder.layer[i].float().to("cuda")
                    for p in d_backbone.encoder.layer[i].parameters():
                        p.requires_grad_(True)
                d_backbone.layernorm = d_backbone.layernorm.float().to("cuda")
                for p in d_backbone.layernorm.parameters():
                    p.requires_grad_(True)
            else:
                d_backbone = d_backbone.float().to(device)
                for i in range(DINO_UNFREEZE_FROM, len(d_backbone.encoder.layer)):
                    for p in d_backbone.encoder.layer[i].parameters():
                        p.requires_grad_(True)
                for p in d_backbone.layernorm.parameters():
                    p.requires_grad_(True)
            d_backbone.eval()
            for i in range(DINO_UNFREEZE_FROM, len(d_backbone.encoder.layer)):
                d_backbone.encoder.layer[i].train()

            d_head = SugarcaneDINOv2Head(in_dim=DINO_HIDDEN_DIM, embed_dim=192, num_classes=NUM_CLASSES)
            dino_resuming = bool(continue_from_existing and DINO_CKPT.exists())
            if dino_resuming:
                ck_d = torch.load(str(DINO_CKPT), map_location="cpu", weights_only=True)
                d_head.load_state_dict(ck_d["head"])
                for idx_str, l_sd in ck_d.get("top_layers", {}).items():
                    d_backbone.encoder.layer[int(idx_str)].load_state_dict(l_sd)
                if "layernorm" in ck_d:
                    d_backbone.layernorm.load_state_dict(ck_d["layernorm"])
                del ck_d
                d_lr_head, d_lr_top = 3e-4, 1.5e-5
            else:
                d_lr_head, d_lr_top = 7e-4, 2.5e-5
            d_head = d_head.to(device)
            d_head.train()

            top_params = list(d_backbone.layernorm.parameters())
            for i in range(DINO_UNFREEZE_FROM, len(d_backbone.encoder.layer)):
                top_params.extend(d_backbone.encoder.layer[i].parameters())

            d_opt = torch.optim.AdamW([
                {"params": d_head.parameters(), "lr": d_lr_head},
                {"params": top_params, "lr": d_lr_top},
            ], weight_decay=1e-2)
            d_sched = torch.optim.lr_scheduler.CosineAnnealingLR(d_opt, T_max=dino_steps, eta_min=5e-6)
            d_scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

            # 392 = 28 * 14 (exact ViT-L/14 grid), micro_bs=2 x accum=2 for low VRAM with 4 unfrozen blocks
            d_crop = 392
            d_micro_bs = 2
            d_accum = 2
            xb_d = np.empty((d_micro_bs, 3, d_crop, d_crop), dtype=np.float32)
            yb_d = np.empty((d_micro_bs, d_crop, d_crop), dtype=np.int64)

            train_state["status"] = f"[2/2] DINOv2-Large 304M ({len(pairs)} ảnh · {n_cutouts} mẫu)..."
            for dstep in range(1, dino_steps + 1):
                d_opt.zero_grad(set_to_none=True)
                d_step_loss = 0.0
                for _ac in range(d_accum):
                    for bi in range(d_micro_bs):
                        xb_d[bi], yb_d[bi] = _sample_train_crop(d_crop, pairs, dense_pairs, cutouts, bg_patches, use_copypaste, cp_prob)
                    xb = (torch.from_numpy(xb_d).to(device, non_blocking=True) - mean_t) / std_t
                    yb = torch.from_numpy(yb_d).to(device, non_blocking=True)

                    feats_4 = _extract_dinov2_4layers(d_backbone, xb, train_top4=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                        logits_d = d_head(feats_4, xb)
                        loss_d = _compute_boundary_focal_dice_loss(logits_d, yb, cls_w) / d_accum

                    if d_scaler is not None:
                        d_scaler.scale(loss_d).backward()
                    else:
                        loss_d.backward()
                    d_step_loss += float(loss_d.item())

                if d_scaler is not None:
                    d_scaler.unscale_(d_opt)
                    torch.nn.utils.clip_grad_norm_(list(d_head.parameters()) + top_params, 1.0)
                    old_s = d_scaler.get_scale()
                    d_scaler.step(d_opt)
                    d_scaler.update()
                    if d_scaler.get_scale() >= old_s:
                        d_sched.step()
                else:
                    torch.nn.utils.clip_grad_norm_(list(d_head.parameters()) + top_params, 1.0)
                    d_opt.step()
                    d_sched.step()

                train_state["step"] = total_steps + dstep
                train_state["loss"] = round(d_step_loss, 4)
                train_state["elapsed_sec"] = round(time.perf_counter() - t_start, 1)

            tmp_dino = EXPORT_DIR / "._tmp_dino_large.pt"
            dino_payload = {
                "head": {k: v.cpu() for k, v in d_head.state_dict().items()},
                "top_layers": {
                    str(i): {k: v.cpu() for k, v in d_backbone.encoder.layer[i].state_dict().items()}
                    for i in range(DINO_UNFREEZE_FROM, len(d_backbone.encoder.layer))
                },
                "layernorm": {k: v.cpu() for k, v in d_backbone.layernorm.state_dict().items()},
            }
            torch.save(dino_payload, str(tmp_dino))
            os.replace(str(tmp_dino), str(DINO_CKPT))
            dino_loss = train_state["loss"]

            new_ver = prev_ver + 1
            hist.append({
                "version": new_ver,
                "mode": "continue" if resuming else "scratch",
                "engine": "B4 + DINOv2-L (370M)",
                "trained_by": trained_by,
                "timestamp": datetime.now().strftime("%d/%m %H:%M"),
                "images_used": len(pairs),
                "loss": b4_loss,
                "dino_loss": dino_loss,
                "elapsed_sec": train_state["elapsed_sec"],
                "backup_file": backup_name,
            })
            save_model_history(hist)
            if run_id:
                tickets.set_run_version(run_id, new_ver)
            train_state["checkpoint"] = str(ACTIVE_CKPT)
            train_state["status"] = f"Đã cập nhật Ensemble B4+DINOv2-Large v{new_ver} ({len(pairs)} ảnh · B4={b4_loss} · DINO-L={dino_loss} · {train_state['elapsed_sec']}s)"
        except Exception as e:
            traceback.print_exc()
            train_state["error"] = str(e)
            train_state["status"] = f"Lỗi: {e}"
        finally:
            model = opt = sched = scaler = pairs = cutouts = bg_patches = None
            d_backbone = d_head = d_opt = d_sched = d_scaler = None
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            train_state["running"] = False

@app.post("/api/train")
def start_train(req: TrainReq):
    if req.run_id:
        tickets.require_run(req.run_id)
    if train_state["running"]:
        return {"ok": False, "message": "Hệ thống đang huấn luyện model chung, vui lòng đợi xong."}
    if not tickets.load()["approved"]:
        return {"ok": False, "message": "Chưa có ảnh nào được duyệt. Duyệt ít nhất 1 ảnh rồi huấn luyện."}
    th = threading.Thread(
        target=_train_worker,
        args=(max(40, min(600, req.steps)), req.continue_from_existing, (req.trained_by or "Thành viên")[:28], req.run_id),
        daemon=True,
    )
    th.start()
    return {"ok": True, "message": "Đã bắt đầu huấn luyện model chung trên GPU."}

@app.get("/api/train/status")
def get_train_status():
    return {**train_state, "model": get_model_summary()}

class ModelPredictReq(BaseModel):
    image_id: str

def _get_b2_model(target_dev: str):
    global b2_model, b2_mtime, b2_device
    mt = ACTIVE_CKPT.stat().st_mtime
    if b2_model is None or b2_mtime != mt or b2_device != target_dev:
        unload_b2_model()
        print(f"[B4] Loading SegFormer-B4 checkpoint on {target_dev}...", flush=True)
        sd = torch.load(str(ACTIVE_CKPT), map_location="cpu", weights_only=True)
        m = SugarcaneSegFormerB4(num_classes=NUM_CLASSES, pretrained=False)
        m.load_state_dict(sd)
        del sd
        if target_dev == "cuda":
            m = m.half().to("cuda")
        else:
            m = m.float().to("cpu")
        m.eval()
        b2_model = m
        b2_mtime = mt
        b2_device = target_dev
        print(f"[B4] Ready on {target_dev}!", flush=True)
    return b2_model

def _guided_filter_rgb_precompute(rgb_f: np.ndarray, r: int = 4, eps: float = 1e-3):
    """Precompute 3x3 inverse color covariance per pixel for exact 3-channel Color Guided Filter (He et al.)."""
    k = (2 * r + 1, 2 * r + 1)
    Ir, Ig, Ib = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
    mr = cv2.boxFilter(Ir, cv2.CV_32F, k)
    mg = cv2.boxFilter(Ig, cv2.CV_32F, k)
    mb = cv2.boxFilter(Ib, cv2.CV_32F, k)
    vrr = cv2.boxFilter(Ir * Ir, cv2.CV_32F, k) - mr * mr + eps
    vrg = cv2.boxFilter(Ir * Ig, cv2.CV_32F, k) - mr * mg
    vrb = cv2.boxFilter(Ir * Ib, cv2.CV_32F, k) - mr * mb
    vgg = cv2.boxFilter(Ig * Ig, cv2.CV_32F, k) - mg * mg + eps
    vgb = cv2.boxFilter(Ig * Ib, cv2.CV_32F, k) - mg * mb
    vbb = cv2.boxFilter(Ib * Ib, cv2.CV_32F, k) - mb * mb + eps
    # Symmetric 3x3 inverse via cofactors
    c00 = vgg * vbb - vgb * vgb
    c01 = vrb * vgb - vrg * vbb
    c02 = vrg * vgb - vrb * vgg
    c11 = vrr * vbb - vrb * vrb
    c12 = vrg * vrb - vrr * vgb
    c22 = vrr * vgg - vrg * vrg
    det = vrr * c00 + vrg * c01 + vrb * c02 + 1e-12
    inv = (c00 / det, c01 / det, c02 / det, c11 / det, c12 / det, c22 / det)
    return k, (Ir, Ig, Ib), (mr, mg, mb), inv

def _snap_probs_to_rgb_edges(probs_chw: np.ndarray, rgb_full: np.ndarray):
    """Refine soft class probabilities using 3-channel RGB Color Guided Filter so borders snap to both
    color transitions (pale-green stalk vs tan dry leaf) AND luminance edges."""
    rgb_f = rgb_full.astype(np.float32) * (1.0 / 255.0)
    k, (Ir, Ig, Ib), (mr, mg, mb), (i00, i01, i02, i11, i12, i22) = _guided_filter_rgb_precompute(rgb_f, r=4, eps=1.2e-3)
    refined = np.empty_like(probs_chw, dtype=np.float32)
    for c in range(probs_chw.shape[0]):
        p = probs_chw[c].astype(np.float32)
        mp = cv2.boxFilter(p, cv2.CV_32F, k)
        cr = cv2.boxFilter(Ir * p, cv2.CV_32F, k) - mr * mp
        cg = cv2.boxFilter(Ig * p, cv2.CV_32F, k) - mg * mp
        cb = cv2.boxFilter(Ib * p, cv2.CV_32F, k) - mb * mp
        ar = i00 * cr + i01 * cg + i02 * cb
        ag = i01 * cr + i11 * cg + i12 * cb
        ab = i02 * cr + i12 * cg + i22 * cb
        b = mp - ar * mr - ag * mg - ab * mb
        refined[c] = (
            cv2.boxFilter(ar, cv2.CV_32F, k) * Ir
            + cv2.boxFilter(ag, cv2.CV_32F, k) * Ig
            + cv2.boxFilter(ab, cv2.CV_32F, k) * Ib
            + cv2.boxFilter(b, cv2.CV_32F, k)
        )
    return (np.argmax(refined, axis=0) + 1).astype(np.uint8)

def _tiled_cuda_scale_logits(model, rgb_in: np.ndarray, mean_t, std_t, dtype, three_way: bool = False):
    hs, ws = rgb_in.shape[:2]
    tile_sz = 448
    stride = 384
    acc = torch.zeros((NUM_CLASSES - 1, hs, ws), dtype=torch.float32, device="cuda")
    cnt = torch.zeros((1, hs, ws), dtype=torch.float32, device="cuda")
    ys = _tile_starts(hs, min(tile_sz, hs), stride)
    xs = _tile_starts(ws, min(tile_sz, ws), stride)
    for y0 in ys:
        y1 = min(hs, y0 + tile_sz)
        th = y1 - y0
        nh = int(np.ceil(th / 32) * 32)
        for x0 in xs:
            x1 = min(ws, x0 + tile_sz)
            tw = x1 - x0
            nw = int(np.ceil(tw / 32) * 32)
            crop = rgb_in[y0:y1, x0:x1]
            crop_in = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh != th or nw != tw) else crop
            xt = (torch.from_numpy(crop_in).to("cuda", non_blocking=True).permute(2, 0, 1).unsqueeze(0).to(dtype) / 255.0 - mean_t) / std_t
            if three_way:
                xb_tta = torch.cat([xt, torch.flip(xt, dims=[3]), torch.flip(xt, dims=[2])], dim=0)
                out_tta = model(xb_tta)[:, 1:].float()
                out_lg = (out_tta[0:1] + torch.flip(out_tta[1:2], dims=[3]) + torch.flip(out_tta[2:3], dims=[2])) / 3.0
            else:
                xb_tta = torch.cat([xt, torch.flip(xt, dims=[3])], dim=0)
                out_tta = model(xb_tta)[:, 1:].float()
                out_lg = (out_tta[0:1] + torch.flip(out_tta[1:2], dims=[3])) * 0.5
            if nh != th or nw != tw:
                out_lg = F.interpolate(out_lg, size=(th, tw), mode="bilinear", align_corners=False)
            acc[:, y0:y1, x0:x1] += out_lg[0]
            cnt[:, y0:y1, x0:x1] += 1.0
    out = acc / cnt.clamp_min(1.0)
    del acc, cnt
    return out

def _get_dino_models(target_dev: str):
    global dino_backbone, dino_head, dino_mtime, dino_device
    mt = DINO_CKPT.stat().st_mtime
    if dino_head is None or dino_backbone is None or dino_mtime != mt or dino_device != target_dev:
        unload_dino_model()
        print(f"[DINOv2-Large] Loading 304M backbone + fine-tuned top 4 blocks + head on {target_dev}...", flush=True)
        try:
            bb = Dinov2Model.from_pretrained(DINO_MODEL_ID, local_files_only=True)
        except Exception:
            bb = Dinov2Model.from_pretrained(DINO_MODEL_ID)
        hd = SugarcaneDINOv2Head(in_dim=DINO_HIDDEN_DIM, embed_dim=192, num_classes=NUM_CLASSES)
        ck = torch.load(str(DINO_CKPT), map_location="cpu", weights_only=True)
        hd.load_state_dict(ck["head"])
        for idx_str, l_sd in ck.get("top_layers", {}).items():
            bb.encoder.layer[int(idx_str)].load_state_dict(l_sd)
        if "layernorm" in ck:
            bb.layernorm.load_state_dict(ck["layernorm"])
        del ck
        bb = (bb.half() if target_dev == "cuda" else bb.float()).to(target_dev)
        bb.eval()
        hd = (hd.half() if target_dev == "cuda" else hd.float()).to(target_dev)
        hd.eval()
        dino_backbone = bb
        dino_head = hd
        dino_mtime = mt
        dino_device = target_dev
        print(f"[DINOv2-Large] Ready on {target_dev}!", flush=True)
    return dino_backbone, dino_head

def _tiled_cuda_dino_scale_logits(bb, hd, rgb_in: np.ndarray, mean_t, std_t, dtype):
    hs, ws = rgb_in.shape[:2]
    tile_sz = 448
    stride = 392
    acc = torch.zeros((NUM_CLASSES - 1, hs, ws), dtype=torch.float32, device="cuda")
    cnt = torch.zeros((1, hs, ws), dtype=torch.float32, device="cuda")
    ys = _tile_starts(hs, min(tile_sz, hs), stride)
    xs = _tile_starts(ws, min(tile_sz, ws), stride)
    for y0 in ys:
        y1 = min(hs, y0 + tile_sz)
        th = y1 - y0
        nh = max(14, int(np.ceil(th / 14) * 14))
        for x0 in xs:
            x1 = min(ws, x0 + tile_sz)
            tw = x1 - x0
            nw = max(14, int(np.ceil(tw / 14) * 14))
            crop = rgb_in[y0:y1, x0:x1]
            crop_in = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh != th or nw != tw) else crop
            xt = (torch.from_numpy(crop_in).to("cuda", non_blocking=True).permute(2, 0, 1).unsqueeze(0).to(dtype) / 255.0 - mean_t) / std_t
            xb_tta = torch.cat([xt, torch.flip(xt, dims=[3])], dim=0)
            feats_4 = _extract_dinov2_4layers(bb, xb_tta, train_top4=False)
            out_tta = hd(feats_4, xb_tta)[:, 1:].float()
            out_lg = (out_tta[0:1] + torch.flip(out_tta[1:2], dims=[3])) * 0.5
            if nh != th or nw != tw:
                out_lg = F.interpolate(out_lg, size=(th, tw), mode="bilinear", align_corners=False)
            acc[:, y0:y1, x0:x1] += out_lg[0]
            cnt[:, y0:y1, x0:x1] += 1.0
    out = acc / cnt.clamp_min(1.0)
    del acc, cnt
    return out

def _tiled_cuda_dino_probs(rgb_full: np.ndarray, mean_t, std_t, dtype):
    bb, hd = _get_dino_models("cuda")
    h0, w0 = rgb_full.shape[:2]
    # Multi-Scale TTA for DINOv2-Large (0.85x context + 1.0x detail, 2-way H-flip each)
    fused = torch.zeros((NUM_CLASSES - 1, h0, w0), dtype=torch.float32, device="cuda")
    with torch.no_grad():
        for sc, weight in ((0.85, 0.35), (1.0, 0.65)):
            if abs(sc - 1.0) < 1e-3:
                rgb_sc = rgb_full
            else:
                nw = max(64, int(round(w0 * sc)))
                nh = max(64, int(round(h0 * sc)))
                rgb_sc = cv2.resize(rgb_full, (nw, nh), interpolation=cv2.INTER_AREA)
            lg_sc = _tiled_cuda_dino_scale_logits(bb, hd, rgb_sc, mean_t, std_t, dtype)
            if lg_sc.shape[-2:] != (h0, w0):
                lg_sc = F.interpolate(lg_sc.unsqueeze(0), size=(h0, w0), mode="bilinear", align_corners=False)[0]
            fused += weight * lg_sc
            del lg_sc
    probs_dino = F.softmax(fused, dim=0).cpu().numpy()
    del fused
    return probs_dino

def _clean_tiny_speckles(pred: np.ndarray, min_stalk_px: int = 200, min_other_px: int = 80):
    """Geometric speckle filter: removes tiny isolated stalk dots (<200px) lost in dry leaf mats
    and tiny noise islands (<80px), replacing each with its immediate surrounding majority class."""
    out = pred.copy()
    h, w = out.shape
    for cid, min_area in ((1, min_stalk_px), (2, min_other_px), (3, min_other_px)):
        bin_m = (out == cid).astype(np.uint8)
        n_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(bin_m)
        for lid in range(1, n_lbl):
            area = int(stats[lid, cv2.CC_STAT_AREA])
            if area >= min_area:
                continue
            x = max(0, int(stats[lid, cv2.CC_STAT_LEFT]) - 2)
            y = max(0, int(stats[lid, cv2.CC_STAT_TOP]) - 2)
            x2 = min(w, int(stats[lid, cv2.CC_STAT_LEFT] + stats[lid, cv2.CC_STAT_WIDTH]) + 2)
            y2 = min(h, int(stats[lid, cv2.CC_STAT_TOP] + stats[lid, cv2.CC_STAT_HEIGHT]) + 2)
            patch_lbl = lbl_map[y:y2, x:x2]
            patch_out = out[y:y2, x:x2]
            nbrs = patch_out[(patch_lbl != lid) & (patch_out != cid)]
            if nbrs.size > 0:
                vals, cnts = np.unique(nbrs, return_counts=True)
                fill_cid = int(vals[int(np.argmax(cnts))])
                patch_out[patch_lbl == lid] = fill_cid
    return out

def _run_b2_inference(rgb_full: np.ndarray, target_dev: str):
    h0, w0 = rgb_full.shape[:2]
    model = _get_b2_model(target_dev)
    dtype = torch.float16 if target_dev == "cuda" else torch.float32
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=target_dev, dtype=dtype).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=target_dev, dtype=dtype).view(1, 3, 1, 1)

    t0 = time.perf_counter()
    used_ensemble = False
    if target_dev == "cpu":
        sc = min(1.0, 512.0 / max(h0, w0))
        nw = max(32, int(round(w0 * sc / 32) * 32))
        nh = max(32, int(round(h0 * sc / 32) * 32))
        inp = cv2.resize(rgb_full, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = (torch.from_numpy(inp).permute(2, 0, 1).unsqueeze(0).float() / 255.0 - mean_t) / std_t
        with torch.no_grad():
            logits = model(x)
            probs_s = F.softmax(logits[:, 1:], dim=1)[0].numpy()
        probs_up = np.stack([cv2.resize(probs_s[c], (w0, h0), interpolation=cv2.INTER_LINEAR) for c in range(probs_s.shape[0])])
        pred = _clean_tiny_speckles(_snap_probs_to_rgb_edges(probs_up, rgb_full))
    else:
        # 1) SegFormer-B4 Multi-Scale TTA (0.85x context + 1.0x 3-way flip + 1.25x fine detail)
        scales = [(0.85, 0.25, False), (1.0, 0.45, True), (1.25, 0.30, False)]
        fused = torch.zeros((NUM_CLASSES - 1, h0, w0), dtype=torch.float32, device="cuda")
        with torch.no_grad():
            for sc, weight, three_way in scales:
                if abs(sc - 1.0) < 1e-3:
                    rgb_sc = rgb_full
                else:
                    nw = max(64, int(round(w0 * sc)))
                    nh = max(64, int(round(h0 * sc)))
                    rgb_sc = cv2.resize(rgb_full, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
                lg_sc = _tiled_cuda_scale_logits(model, rgb_sc, mean_t, std_t, dtype, three_way=three_way)
                if lg_sc.shape[-2:] != (h0, w0):
                    lg_sc = F.interpolate(lg_sc.unsqueeze(0), size=(h0, w0), mode="bilinear", align_corners=False)[0]
                fused += weight * lg_sc
                del lg_sc
        probs_b4 = F.softmax(fused, dim=0).cpu().numpy()
        del fused

        # 2) DINOv2-Large (304M) Multi-Scale 3D Geometry Ensemble Fusion (50/50 balanced blend)
        if DINO_CKPT.exists():
            probs_dino = _tiled_cuda_dino_probs(rgb_full, mean_t, std_t, dtype)
            probs_ens = 0.50 * probs_b4 + 0.50 * probs_dino
            used_ensemble = True
        else:
            probs_ens = probs_b4

        torch.cuda.synchronize()
        # 3) 3-channel RGB Color Guided Filter + Geometric Speckle Cleanup
        pred = _clean_tiny_speckles(_snap_probs_to_rgb_edges(probs_ens, rgb_full))
    ms = (time.perf_counter() - t0) * 1000.0
    return pred, ms, used_ensemble

def _tile_starts(total_len: int, tile_sz: int, stride: int):
    if total_len <= tile_sz:
        return [0]
    starts = list(range(0, total_len - tile_sz + 1, stride))
    if starts[-1] != total_len - tile_sz:
        starts.append(total_len - tile_sz)
    return starts

@app.post("/api/predict_model")
def predict_with_trained_model(req: ModelPredictReq):
    if not ACTIVE_CKPT.exists():
        raise HTTPException(400, "Chưa có model nào được huấn luyện. Hãy vẽ nhãn rồi bấm Huấn luyện trước.")
    safe_id = Path(req.image_id).name
    matches = [p for p in list_image_files() if p.stem == safe_id]
    if not matches:
        raise HTTPException(404, "Không tìm thấy ảnh")
    im = cv2.imread(str(matches[0]))
    if im is None:
        raise HTTPException(400, "Không đọc được file ảnh")
    rgb_full = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    with gpu_lock:
        if train_state["running"]:
            raise HTTPException(409, "GPU đang huấn luyện model mới, vui lòng đợi vài giây.")
        unload_sam_for_training()
        used_dev = device
        used_ens = False
        try:
            pred, ms, used_ens = _run_b2_inference(rgb_full, device)
        except Exception as e_gpu:
            print(f"[B4/DINO] Error on {device}: {e_gpu}", flush=True)
            traceback.print_exc()
            unload_b2_model()
            unload_dino_model()
            if device == "cuda":
                print("[B4/DINO] Falling back to CPU...", flush=True)
                try:
                    used_dev = "cpu"
                    pred, ms, used_ens = _run_b2_inference(rgb_full, "cpu")
                except Exception as e_cpu:
                    traceback.print_exc()
                    unload_b2_model()
                    raise HTTPException(500, f"Lỗi chạy AI Ensemble: {e_cpu}")
            else:
                raise HTTPException(500, f"Lỗi chạy AI Ensemble: {e_gpu}")

    ok, buf = cv2.imencode(".png", pred)
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    m_info = get_model_summary()
    return {
        "ok": True,
        "mask_png_b64": b64,
        "ms": round(ms, 1),
        "model_version": m_info["version"],
        "engine": "Ensemble B4+DINOv2-L" if used_ens else "SegFormer-B4",
        "device": used_dev,
    }

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

if __name__ == "__main__":
    import uvicorn
    # Bind 0.0.0.0 so teammates on office LAN / Tailscale / tunnel can collaborate on this shared GPU server!
    uvicorn.run(app, host="0.0.0.0", port=8765, log_level="info")
