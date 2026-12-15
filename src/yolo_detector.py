from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

class YOLODetector:
    def __init__(
        self,
        weights_path: str | Path,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ):
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Bobot YOLO tidak ditemukan di {self.weights_path}")
        self.model = YOLO(str(self.weights_path))
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    # annotate=False: lewati penggambaran bbox, dipakai evaluate_all.py agar waktu yang diukur setara dengan metode klasik
    def predict(self, image_bgr: np.ndarray, draw_all: bool = False, annotate: bool = True) -> dict:
        results = self.model.predict(
            source=image_bgr,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
        )
        res = results[0]
        boxes = res.boxes
        names = res.names

        detections = []
        if boxes is not None and len(boxes) > 0:
            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)

            for box, conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                detections.append({
                    "label": str(names[int(cls_id)]),
                    "confidence": float(conf),
                    "bbox": tuple(int(round(v)) for v in box),
                })

        # urutkan dari confidence lvl tertinggi ke terendah
        detections.sort(key=lambda d: d["confidence"], reverse=True)

        annotated = image_bgr.copy() if annotate else None
        to_draw = (detections if draw_all else detections[:1]) if annotate else []
        for det in to_draw:
            x1, y1, x2, y2 = det["bbox"]
            text = f"{det['label']} {det['confidence']:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 2)
            (tw,th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            y_text = max(y1-6, th+6)
            cv2.rectangle(annotated, (x1, y_text-th-6), (x1+tw+6, y_text+2), (0, 200, 0), -1)
            cv2.putText(annotated, text, (x1+3, y_text-2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if detections:
            top = detections[0]
            return {
                "detected": True,
                "label": top["label"],
                "confidence": top["confidence"],
                "bbox": top["bbox"],
                "detections": detections,
                "annotated_image": annotated,
            }

        return {
            "detected": False,
            "label": "NO_DETECTION",
            "confidence": 0.0,
            "bbox": None,
            "detections": [],
            "annotated_image": annotated,
        }