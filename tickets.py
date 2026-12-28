"""Phiếu theo xe và trạng thái duyệt nhãn. Không import torch, để test chạy được trên máy không có GPU."""
import csv
import io
import json
import os
import threading
import uuid
from datetime import datetime
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from typing import Optional

from fastapi import HTTPException
from pydantic import BaseModel, Field

STORE = Path(__file__).resolve().parent / "data" / "tickets.json"
CALIB_NEED = 10       # số xe đã duyệt có mẫu cân, đủ mới đưa ra % khối lượng
MIN_LABELED_PCT = 90  # ảnh có nhãn dưới mức này thì xe cần kiểm tra lại
STATUS_NAMES = {"empty": "Chưa có ảnh", "todo": "Chưa chấm", "review": "Cần kiểm tra lại", "draft": "Nháp", "approved": "Đã duyệt"}
_lock = threading.Lock()


class TicketReq(BaseModel):
    code: str = Field(min_length=1, max_length=30)
    plate: str = Field("", max_length=20)
    tons: float = Field(gt=0, le=500)
    eye_pct: Optional[float] = Field(None, ge=0, le=100)
    sample_kg: Optional[float] = Field(None, gt=0, le=10000)
    sample_trash_kg: Optional[float] = Field(None, ge=0)


class RunReq(BaseModel):
    name: str = Field("", max_length=60)


def load():
    # File hỏng thì báo lỗi, không coi như rỗng: lần ghi sau sẽ xóa mất phiếu
    state = json.loads(STORE.read_text(encoding="utf-8")) if STORE.exists() else {"tickets": [], "approved": {}}
    state.setdefault("runs", [])  # file cũ chưa có các lần huấn luyện
    return state


@contextmanager
def edit():
    with _lock:
        state = load()
        yield state
        tmp = STORE.with_name("._tmp_tickets.json")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, STORE)


def _find(state, ticket_id):
    t = next((t for t in state["tickets"] if t["id"] == ticket_id), None)
    if t is None:
        raise HTTPException(404, "Không tìm thấy phiếu, có thể đồng đội đã xóa.")
    return t


def save_ticket(req: TicketReq, ticket_id: Optional[str] = None):
    data = req.model_dump()
    data["code"], data["plate"] = req.code.strip(), req.plate.strip()
    if not data["code"]:
        raise HTTPException(400, "Nhập mã phiếu.")
    if (req.sample_kg is None) != (req.sample_trash_kg is None):
        raise HTTPException(400, "Nhập đủ cả tổng mẫu và lá rác, hoặc để trống cả hai.")
    if req.sample_kg is not None and req.sample_trash_kg >= req.sample_kg:
        raise HTTPException(400, "Lá rác phải nhẹ hơn tổng mẫu.")
    with edit() as state:
        if any(t["code"].lower() == data["code"].lower() and t["id"] != ticket_id for t in state["tickets"]):
            raise HTTPException(409, f"Mã phiếu {data['code']} đã có.")
        if ticket_id:
            _find(state, ticket_id).update(data)
        else:
            ticket_id = uuid.uuid4().hex[:8]
            state["tickets"].append({"id": ticket_id, **data, "images": []})
    return ticket_id


def delete_ticket(ticket_id: str):
    with edit() as state:
        state["tickets"].remove(_find(state, ticket_id))


def assign(image_id: str, ticket_id: Optional[str]):
    with edit() as state:
        target = _find(state, ticket_id) if ticket_id else None
        for t in state["tickets"]:
            t["images"] = [i for i in t["images"] if i != image_id]
        if target:
            target["images"].append(image_id)


def approve(image_id: str, user: str, at: str):
    with edit() as state:
        state["approved"][image_id] = {"by": user, "at": at}


def unapprove(image_id: str):
    if image_id in load()["approved"]:
        with edit() as state:
            state["approved"].pop(image_id, None)


def _run(state, run_id):
    r = next((r for r in state["runs"] if r["id"] == run_id), None)
    if r is None:
        raise HTTPException(404, "Không tìm thấy lần huấn luyện.")
    return r


def require_run(run_id: str):
    _run(load(), run_id)


def create_run(name: str = "") -> str:
    name = name.strip()
    with edit() as state:
        if not name:
            used, n = {r["name"] for r in state["runs"]}, len(state["runs"]) + 1
            while f"Lần {n}" in used:
                n += 1
            name = f"Lần {n}"
        run_id = uuid.uuid4().hex[:8]
        # images là nguồn duy nhất cho ảnh của lần: không lưu thêm số đếm hay cờ nào khác
        state["runs"].append({"id": run_id, "name": name, "created_at": datetime.now().isoformat(timespec="seconds"), "images": [], "version": None})
    return run_id


def rename_run(run_id: str, name: str):
    name = name.strip()
    if not name:
        raise HTTPException(400, "Nhập tên lần huấn luyện.")
    with edit() as state:
        _run(state, run_id)["name"] = name


def add_run_images(run_id: str, image_ids: list):
    with edit() as state:
        r = _run(state, run_id)
        r["images"] += [i for i in dict.fromkeys(image_ids) if i not in r["images"]]


def set_run_version(run_id: str, version: int):
    with edit() as state:
        _run(state, run_id)["version"] = version


def summarize(stats: dict):
    """stats: {image_id: kết quả mask_stats}. Diện tích chỉ tính trên ảnh đã duyệt."""
    state = load()
    rows, ks = [], []
    for t in state["tickets"]:
        images = [i for i in t["images"] if i in stats]
        ok = [i for i in images if i in state["approved"]]
        cane = sum(stats[i]["cane_px"] for i in ok)
        leaf = sum(stats[i]["leaf_px"] for i in ok)
        labeled = [stats[i]["labeled_pct"] for i in images if stats[i]["labeled_pct"] > 0]
        if not images:
            status = "empty"
        elif not labeled:
            status = "todo"
        elif min(labeled) < MIN_LABELED_PCT:
            status = "review"
        else:
            status = "approved" if len(ok) == len(images) else "draft"
        s = t["sample_trash_kg"] / t["sample_kg"] if t["sample_kg"] else None
        k = s / (1 - s) * cane / leaf if s and cane and leaf else None
        if k and status == "approved":
            ks.append(k)
        rows.append({
            **t, "images": images, "approved_count": len(ok), "status": status, "status_name": STATUS_NAMES[status],
            "area_pct": round(leaf / (cane + leaf) * 100, 1) if cane + leaf else None,
            "sample_pct": round(s * 100, 1) if s is not None else None,
            "k": round(k, 3) if k else None, "mass_pct": None, "_px": (cane, leaf),
        })
    k_all = median(ks) if len(ks) >= CALIB_NEED else None
    for r in rows:
        cane, leaf = r.pop("_px")
        if k_all and cane + leaf:
            r["mass_pct"] = round(k_all * leaf / (cane + k_all * leaf) * 100, 1)
    runs = [{**r, "images": [i for i in r["images"] if i in stats]} for r in state["runs"]]
    return {"runs": runs, "tickets": rows, "calib": {"have": len(ks), "need": CALIB_NEED, "k": round(k_all, 3) if k_all else None}}


def report_csv(summary: dict) -> str:
    def cell(v):
        if isinstance(v, float):
            return str(v).replace(".", ",")
        v = "" if v is None else str(v)
        return "'" + v if v[:1] in ("=", "+", "-", "@", "\t", "\r") else v  # chặn Excel chạy công thức

    out = io.StringIO()
    w = csv.writer(out, delimiter=";")  # Excel tiếng Việt tách cột bằng dấu chấm phẩy
    w.writerow(["Mã phiếu", "Biển số", "Tấn", "Số ảnh", "Ảnh đã duyệt", "Lá trên diện tích (%)", "Nhân viên đánh giá (%)",
                "Mẫu (kg)", "Lá rác trong mẫu (kg)", "Mẫu cân (%)", "k của xe", "Khối lượng ước tính (%)", "Trạng thái"])
    for t in summary["tickets"]:
        w.writerow([cell(v) for v in (t["code"], t["plate"], t["tons"], len(t["images"]), t["approved_count"], t["area_pct"],
                    t["eye_pct"], t["sample_kg"], t["sample_trash_kg"], t["sample_pct"], t["k"], t["mass_pct"], t["status_name"])])
    return "\ufeff" + out.getvalue()
