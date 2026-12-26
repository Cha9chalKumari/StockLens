from pathlib import Path
import urllib.request
import cv2
import numpy as np
from ultralytics import YOLO

BEST_PT_URL = (
    "https://github.com/Cha9chalKumari/StockLens/releases/download/"
    "v1.0-weights/best.pt"
)


class ShelfDetector:
    def __init__(
        self,
        weights="yolov8n.pt",
        conf_threshold=0.25,
        models_dir="models",
        mode="auto",
    ):
        models_path = Path(models_dir)
        weights_path = Path(weights)

        if not weights_path.is_absolute() and weights_path.parent == Path("."):
            local_candidate = models_path / weights
            if weights == "best.pt" and not local_candidate.exists():
                self._download_best_weights(local_candidate)
            weights_to_load = (
                str(local_candidate) if local_candidate.exists() else "yolov8n.pt"
            )
        else:
            weights_to_load = str(weights_path)

        self.model = YOLO(weights_to_load)
        self.weights_loaded = weights_to_load
        self.conf_threshold = conf_threshold
        self.mode = mode

    @staticmethod
    def _download_best_weights(target_path: Path):
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(".pt.part")
        try:
            urllib.request.urlretrieve(BEST_PT_URL, tmp_path)
            if tmp_path.exists() and tmp_path.stat().st_size > 0:
                tmp_path.replace(target_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()

    def _is_void_mode(self):
        if self.mode == "void":
            return True
        if self.mode == "coco":
            return False
        names = [str(v).lower() for v in self.model.names.values()]
        return "void" in names

    def detect_and_find_gaps(self, image_bgr, gap_multiplier=1.5, min_gap_px=35):
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty.")

        height, width = image_bgr.shape[:2]
        results = self.model.predict(image_bgr, conf=self.conf_threshold, verbose=False)

        detections = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            names = self.model.names
            for i in range(len(boxes)):
                x1, y1, x2, y2 = [int(v) for v in boxes.xyxy[i].tolist()]
                conf = float(boxes.conf[i].item())
                cls_id = int(boxes.cls[i].item())
                label = str(names.get(cls_id, cls_id))
                detections.append(
                    {
                        "id": f"item_{i + 1}",
                        "label": label,
                        "confidence": round(conf, 3),
                        "bbox": [x1, y1, x2, y2],
                    }
                )

        if self._is_void_mode():
            gaps = []
            void_area = 0.0
            for idx, det in enumerate(detections, start=1):
                x1, y1, x2, y2 = det["bbox"]
                w = max(0, x2 - x1)
                h = max(0, y2 - y1)
                void_area += w * h
                gaps.append(
                    {
                        "id": f"gap_{idx}",
                        "row_index": 1,
                        "bbox": [x1, y1, x2, y2],
                        "width_px": int(w),
                        "status": "Pending Review",
                    }
                )
            annotated = self._draw_overlays(image_bgr, [], gaps, width)
            gap_pct = round((void_area / float(width * height)) * 100.0, 2)
            summary = {
                "item_count": len(detections),
                "gap_count": len(gaps),
                "row_count": 1 if gaps else 0,
                "estimated_gap_pct": gap_pct,
            }
            return annotated, detections, gaps, summary

        rows = self._group_into_rows(detections, height)
        gaps = self._find_row_gaps(rows, gap_multiplier=gap_multiplier, min_gap_px=min_gap_px)
        annotated = self._draw_overlays(image_bgr, detections, gaps, width)

        summary = {
            "item_count": len(detections),
            "gap_count": len(gaps),
            "row_count": len(rows),
            "estimated_gap_pct": self._compute_gap_pct(rows, gaps),
        }
        return annotated, detections, gaps, summary

    def _group_into_rows(self, detections, image_height):
        if not detections:
            return []

        sorted_items = sorted(
            detections,
            key=lambda d: (d["bbox"][1] + d["bbox"][3]) / 2.0,
        )
        row_tolerance = max(24, int(image_height * 0.06))
        rows = []

        for item in sorted_items:
            x1, y1, x2, y2 = item["bbox"]
            cy = (y1 + y2) / 2.0

            if not rows:
                rows.append({"cy": cy, "items": [item]})
                continue

            last_row = rows[-1]
            if abs(cy - last_row["cy"]) <= row_tolerance:
                last_row["items"].append(item)
                centers = [(it["bbox"][1] + it["bbox"][3]) / 2.0 for it in last_row["items"]]
                last_row["cy"] = float(np.mean(centers))
            else:
                rows.append({"cy": cy, "items": [item]})

        for idx, row in enumerate(rows):
            row["row_index"] = idx + 1
            row["items"] = sorted(row["