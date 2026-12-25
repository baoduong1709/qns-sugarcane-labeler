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
print("ok")
