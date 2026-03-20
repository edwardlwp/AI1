from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .config import PATHS
from .types import DetectedDamage


_DAMAGE_SEVERITY_MAP: dict[str, int] = {
    "scratch": 2,
    "scratches": 2,
    "dent": 3,
    "dents": 3,
    "broken glass": 4,
    "broken_glass": 4,
    "brokenglass": 4,
}


def _approx_part_from_bbox(x1: float, y1: float, x2: float, y2: float, w: float, h: float) -> str:
    """Very rough spatial prior to map detected damage to car region."""
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    xn = cx / max(w, 1)
    yn = cy / max(h, 1)

    # y: top->bottom (vision heuristics; phone camera varies, but good enough for prototype)
    if yn > 0.72:
        return "Rear Bumper" if xn < 0.6 else "Rear Bumper (Right)"
    if yn > 0.58:
        return "Front/Rear Door Area" if 0.35 <= xn <= 0.7 else "Side Panel"
    if yn > 0.4:
        return "Hood/Trunk Area" if xn < 0.5 else "Quarter Panel"
    return "Windshield/Front Glass Area"


@dataclass
class DamageDetectorConfig:
    model_path: Path = PATHS.models_dir / "damage_detector.pt"
    confidence_threshold: float = 0.25


class DamageDetector:
    def __init__(self, cfg: DamageDetectorConfig | None = None):
        self.cfg = cfg or DamageDetectorConfig()
        self._yolo_model: Optional[object] = None
        self._parts_model: Optional[object] = None

        # Load YOLO if available, otherwise operate in heuristic mode.
        if self.cfg.model_path.exists():
            try:
                from ultralytics import YOLO  # type: ignore

                self._yolo_model = YOLO(str(self.cfg.model_path))
            except Exception:
                self._yolo_model = None

        # Optional parts+damage model trained from DrBimmer.
        if PATHS.parts_damage_detector_pt.exists():
            try:
                from ultralytics import YOLO  # type: ignore

                self._parts_model = YOLO(str(PATHS.parts_damage_detector_pt))
            except Exception:
                self._parts_model = None

    @property
    def yolo_available(self) -> bool:
        return self._yolo_model is not None

    @property
    def parts_yolo_available(self) -> bool:
        return self._parts_model is not None

    def detect_heuristic(self, image_bgr: np.ndarray) -> list[DetectedDamage]:
        import cv2  # local import so prototype can run without full deps

        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        diff = cv2.absdiff(gray, blur)
        diff = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)

        # Edge/texture proxy: strong local variation indicates potential damage.
        edges = cv2.Canny(diff, 60, 140)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []

        # Take top-k contours by area to create candidate regions.
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:3]
        results: list[DetectedDamage] = []

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < (w * h * 0.002):  # ignore tiny regions
                continue
            x, y, cw, ch = cv2.boundingRect(cnt)
            x1, y1, x2, y2 = float(x), float(y), float(x + cw), float(y + ch)
            approx_part = _approx_part_from_bbox(x1, y1, x2, y2, w, h)

            # Classify damage type crudely from brightness/contrast of region.
            region = gray[y1:y2, x1:x2]
            mean = float(np.mean(region)) if region.size else 0.0
            std = float(np.std(region)) if region.size else 0.0

            # Heuristic mapping
            if std > 45:
                damage_type = "scratch"
            elif mean < 90:
                damage_type = "dent"
            else:
                damage_type = "scratch"

            severity = _DAMAGE_SEVERITY_MAP.get(damage_type, 2)
            results.append(
                DetectedDamage(
                    damage_type=damage_type,
                    severity=severity,
                    bbox=(x1, y1, x2, y2),
                    approx_part=approx_part,
                )
            )

        return results

    def detect_yolo(self, image_bgr: np.ndarray) -> list[DetectedDamage]:
        """
        YOLO inference path for trained models.
        Returns an empty list if the model is unavailable or inference fails.
        """
        if self._yolo_model is None:
            return []

        try:
            # ultralytics returns a list of Results; we use the first item
            results = self._yolo_model.predict(image_bgr, conf=self.cfg.confidence_threshold, verbose=False)
            if not results:
                return []

            res0 = results[0]
            boxes = getattr(res0, "boxes", None)
            if boxes is None:
                # Some segmentation outputs might not expose `boxes`; fall back to empty.
                return []

            names = getattr(self._yolo_model, "names", {}) or {}
            h, w = image_bgr.shape[:2]

            def _damage_type_from_cls(cls_name: str) -> Optional[str]:
                if "scratch" in cls_name:
                    return "scratch"
                if "dent" in cls_name:
                    return "dent"
                if "glass" in cls_name:
                    return "broken glass"
                return None

            damage_detections: list[tuple[tuple[float, float, float, float], str, int]] = []
            for b in boxes:
                conf = float(getattr(b, "conf", 0.0))
                if conf < self.cfg.confidence_threshold:
                    continue

                cls_id = int(getattr(b, "cls", 0))
                x1, y1, x2, y2 = map(float, b.xyxy[0].tolist())
                cls_name = str(names.get(cls_id, str(cls_id))).lower().strip()
                damage_type = _damage_type_from_cls(cls_name)
                if damage_type is None:
                    continue  # keep this model focused on damage-type classes

                severity = _DAMAGE_SEVERITY_MAP.get(damage_type, 2)
                damage_detections.append(((x1, y1, x2, y2), damage_type, severity))

            if not damage_detections:
                return []

            # Optional: map each damage bbox to a predicted part bbox from the parts model.
            part_detections: list[tuple[tuple[float, float, float, float], str]] = []
            if self._parts_model is not None:
                try:
                    parts_res = self._parts_model.predict(image_bgr, conf=self.cfg.confidence_threshold, verbose=False)
                    if parts_res:
                        pr0 = parts_res[0]
                        pboxes = getattr(pr0, "boxes", None)
                        if pboxes is not None:
                            pnames = getattr(self._parts_model, "names", {}) or {}

                            for b in pboxes:
                                pconf = float(getattr(b, "conf", 0.0))
                                if pconf < self.cfg.confidence_threshold:
                                    continue
                                cls_id = int(getattr(b, "cls", 0))
                                x1, y1, x2, y2 = map(float, b.xyxy[0].tolist())
                                cls_name = str(pnames.get(cls_id, str(cls_id))).strip()
                                cls_l = cls_name.lower()
                                # Filter out damage-type classes so we only keep parts for association.
                                if "scratch" in cls_l or "dent" in cls_l or "glass" in cls_l:
                                    continue
                                part_detections.append(((x1, y1, x2, y2), cls_name))
                except Exception:
                    part_detections = []

            def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
                ax1, ay1, ax2, ay2 = a
                bx1, by1, bx2, by2 = b
                inter_x1 = max(ax1, bx1)
                inter_y1 = max(ay1, by1)
                inter_x2 = min(ax2, bx2)
                inter_y2 = min(ay2, by2)
                iw = max(0.0, inter_x2 - inter_x1)
                ih = max(0.0, inter_y2 - inter_y1)
                inter = iw * ih
                area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
                area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
                union = max(1e-6, area_a + area_b - inter)
                return inter / union

            out: list[DetectedDamage] = []
            for (x1, y1, x2, y2), damage_type, severity in damage_detections:
                approx_part: Optional[str] = None
                best_iou = 0.0
                if part_detections:
                    for pbox, plabel in part_detections:
                        i = _iou((x1, y1, x2, y2), pbox)
                        if i > best_iou:
                            best_iou = i
                            approx_part = plabel
                if approx_part is None:
                    approx_part = _approx_part_from_bbox(x1, y1, x2, y2, w, h)
                out.append(
                    DetectedDamage(
                        damage_type=damage_type,
                        severity=severity,
                        bbox=(x1, y1, x2, y2),
                        approx_part=approx_part,
                    )
                )

            return out
        except Exception:
            return []

    def detect(self, image_bgr: np.ndarray) -> list[DetectedDamage]:
        """
        Returns:
          - list of DetectedDamage with bbox and an approximate region/part.
        """
        if self._yolo_model is None:
            return self.detect_heuristic(image_bgr)

        # Prefer YOLO output, but always fall back to heuristic if YOLO returns nothing.
        yolo_damages = self.detect_yolo(image_bgr)
        if yolo_damages:
            return yolo_damages
        return self.detect_heuristic(image_bgr)

