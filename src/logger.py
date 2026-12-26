import csv
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np

AUDITS_PATH = Path("logs/shelf_audits.csv")
REVIEWS_PATH = Path("logs/gap_reviews.csv")
SNAPSHOT_DIR = Path("data/snapshots")

AUDIT_FIELDS = [
    "audit_id",
    "timestamp",
    "image_name",
    "aisle",
    "item_count",
    "gap_count",
    "row_count",
    "estimated_gap_pct",
    "snapshot_path",
]

REVIEW_FIELDS = [
    "audit_id",
    "gap_id",
    "row_index",
    "width_px",
    "status",
    "updated_at",
]


def init_storage():
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    AUDITS_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not AUDITS_PATH.exists():
        with open(AUDITS_PATH, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=AUDIT_FIELDS).writeheader()

    if not REVIEWS_PATH.exists():
        with open(REVIEWS_PATH, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=REVIEW_FIELDS).writeheader()


def _save_snapshot(snapshot_path: Path, annotated_bgr) -> str:
    if (
        annotated_bgr is None
        or not isinstance(annotated_bgr, np.ndarray)
        or annotated_bgr.size == 0
        or annotated_bgr.ndim not in (2, 3)
    ):
        return ""

    img = np.ascontiguousarray(annotated_bgr, dtype=np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    try:
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".jpg", img)
        if ok:
            snapshot_path.write_bytes(buf.tobytes())
            return str(snapshot_path)
    except Exception:
        pass
    return ""


def log_audit(image_name, annotated_bgr, gaps, summary, aisle="General"):
    init_storage()
    now = datetime.now()
    audit_id = now.strftime("aud_%Y%m%d_%H%M%S_%f")
    timestamp = now.strftime("%Y-%m-%d %H:%M:%S")

    snapshot_path = SNAPSHOT_DIR / f"{audit_id}.jpg"
    saved_snapshot = _save_snapshot(snapshot_path, annotated_bgr)

    audit_row = {
        "audit_id": audit_id,
        "timestamp": timestamp,
        "image_name": image_name,
        "aisle": aisle,
        "item_count": int(summary["item_count"]),
        "gap_count": int(summary["gap_count"]),
        "row_count": int(summary["row_count"]),
        "estimated_gap_pct": float(summary["estimated_gap_pct"]),
        "snapshot_path": saved_snapshot,
    }

    with open(AUDITS_PATH, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=AUDIT_FIELDS).writerow(audit_row)

    if gaps:
        with open(REVIEWS_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
            for gap in gaps:
                writer.writerow(
                    {
                        "audit_id": audit_id,
                        "gap_id": gap["id"],
                        "row_index": int(gap["row_index"]),
                        "width_px": int(gap["width_px"]),
                        "status": gap.get("status", "Pending Review"),
                        "updated_at": timestamp,
                    }
                )

    return audit_row


def update_gap_status(audit_id, gap_id, new_status):
    init_storage()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    updated = False

    with open(REVIEWS_PATH, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["audit_id"] == audit_id and row["gap_id"] == gap_id:
                row["status"] = new_status
                row["updated_at"] = now_str
                updated = True
            rows.append(row)

    with open(REVIEWS_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    return updated