"""Chạy: python test_tickets.py"""
import tempfile
from pathlib import Path

from fastapi import HTTPException

import tickets as T

T.STORE = Path(tempfile.mkdtemp()) / "tickets.json"
px = lambda cane, leaf, pct=100.0: {"cane_px": cane, "leaf_px": leaf, "labeled_pct": pct}
req = lambda code, **kw: T.TicketReq(**{"code": code, "tons": 20, **kw})


def fails(status, fn, *a):
    try:
        fn(*a)
    except HTTPException as e:
        assert e.status_code == status, e.detail
    else:
        raise AssertionError("phải báo lỗi")


stats = {"a": px(100, 100), "b": px(300, 100), "c": px(0, 0, 0.0)}
a = T.save_ticket(req("P1", sample_kg=10, sample_trash_kg=1))
one = lambda: T.summarize(stats)["tickets"][0]
assert one()["status"] == "empty"
T.assign("c", a)
assert one()["status"] == "todo"
T.assign("c", None); T.assign("a", a); T.assign("b", a)
assert one()["status"] == "draft" and one()["area_pct"] is None  # ảnh nháp không vào số liệu
T.approve("a", "Hiếu", "")
assert one()["area_pct"] == 50.0 and one()["status"] == "draft"
T.approve("b", "Hiếu", "")
r = one()
assert r["status"] == "approved" and r["area_pct"] == 33.3 and r["k"] == 0.222 and r["mass_pct"] is None
stats["b"] = px(300, 100, 89.9)
assert one()["status"] == "review" and T.summarize(stats)["calib"]["have"] == 0
stats["b"] = px(300, 100)
T.unapprove("b")
assert one()["status"] == "draft"

# Một ảnh chỉ thuộc một phiếu; xóa phiếu không xóa trạng thái duyệt của ảnh
b = T.save_ticket(req("P2"))
T.assign("a", b)
assert [t["images"] for t in T.summarize(stats)["tickets"]] == [["b"], ["a"]]
T.delete_ticket(b)
assert "a" in T.load()["approved"]

# Dữ liệu nhập sai, và lỗi thì không ghi file
before = T.STORE.read_text(encoding="utf-8")
fails(409, T.save_ticket, req("p1"))
fails(400, T.save_ticket, req("P3", sample_kg=10))
fails(400, T.save_ticket, req("P3", sample_kg=10, sample_trash_kg=10))
fails(400, T.save_ticket, req("  "))
fails(404, T.assign, "a", "khong-co")
assert T.STORE.read_text(encoding="utf-8") == before

# Đủ 10 xe đã duyệt có mẫu mới hiện % khối lượng; k tính ngược phải ra lại đúng tỷ lệ mẫu
T.STORE.unlink()
for i in range(10):
    assert T.summarize(stats)["calib"]["k"] is None
    stats[f"x{i}"] = px(100, 100)
    T.assign(f"x{i}", T.save_ticket(req(f"X{i}", sample_kg=10, sample_trash_kg=1)))
    T.approve(f"x{i}", "Hiếu", "")
assert all(t["mass_pct"] == 10.0 for t in T.summarize(stats)["tickets"])

T.save_ticket(req("=1+1", plate="81C;1"))
last = T.report_csv(T.summarize(stats)).splitlines()[-1]
assert last.startswith("'=1+1;\"81C;1\";20,0;0;0;")
# Các lần huấn luyện: file cũ thiếu `runs` vẫn đọc được, ghi lại không mất phiếu
T.STORE.write_text('{"tickets": [], "approved": {"a": {"by": "x", "at": ""}}}', encoding="utf-8")
assert T.load()["runs"] == [] and T.summarize(stats)["runs"] == []
r1, r2 = T.create_run(), T.create_run()
st = T.load()
assert [r["name"] for r in st["runs"]] == ["Lần 1", "Lần 2"] and st["approved"] == {"a": {"by": "x", "at": ""}}
assert st["runs"][0]["images"] == [] and st["runs"][0]["version"] is None and st["runs"][0]["created_at"]
T.rename_run(r1, "  Mía đợt 1 ")
T.add_run_images(r1, ["a", "b", "a"]); T.add_run_images(r1, ["b", "zz"])
T.set_run_version(r2, 3)
runs = {r["id"]: r for r in T.summarize(stats)["runs"]}  # ảnh không còn trên đĩa ("zz") không tính
assert runs[r1]["name"] == "Mía đợt 1" and runs[r1]["images"] == ["a", "b"] and runs[r2]["version"] == 3
before = T.STORE.read_text(encoding="utf-8")
fails(404, T.add_run_images, "khong-co", ["a"]); fails(404, T.rename_run, "khong-co", "X"); fails(404, T.require_run, "khong-co")
fails(400, T.rename_run, r1, "  ")
assert T.STORE.read_text(encoding="utf-8") == before

# Tải lên: sai run_id thì 404 trước khi ghi file; hai video cùng giây ra 12 ảnh khác tên và vào đúng lần
import asyncio, io, time
import cv2, numpy as np
from starlette.datastructures import UploadFile
import server as S

S.IMG_DIR = Path(tempfile.mkdtemp()); S.DATA_DIR = Path(tempfile.mkdtemp())
vid = S.DATA_DIR / "v.mp4"
vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
for i in range(12):
    vw.write(np.full((48, 64, 3), i * 20, np.uint8))
vw.release()
up = lambda name, data, **kw: asyncio.run(S.upload_media(UploadFile(io.BytesIO(data), filename=name), **kw))
raw = vid.read_bytes()
try:
    up("v.mp4", raw, run_id="khong-co", run_id_q=None)
except HTTPException as e:
    assert e.status_code == 404 and not list(S.IMG_DIR.iterdir())
else:
    raise AssertionError("phải báo 404")
_t = time.time; time.time = lambda: 1_700_000_000.0  # cùng một giây
try:
    added = up("v.mp4", raw, run_id=r1, run_id_q=None)["added"] + up("v.mp4", raw, run_id=r1, run_id_q=None)["added"]
    ok, buf = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))
    img = [up("a.png", buf.tobytes(), run_id=None, run_id_q=r2)["added"][0] for _ in range(2)]
finally:
    time.time = _t
assert len(added) == 12 and len(set(added)) == 12 and len({p.name for p in S.IMG_DIR.iterdir()}) == 14 and len(set(img)) == 2
runs = {r["id"]: r for r in T.load()["runs"]}
assert runs[r1]["images"][-12:] == [n[:-4] for n in added] and runs[r2]["images"] == [n[:-4] for n in img]
try:
    up("x.mp4", b"khong phai video", run_id=r1, run_id_q=None)
except HTTPException as e:
    assert e.status_code == 400
else:
    raise AssertionError("video hỏng phải báo 400")
print("ok")
