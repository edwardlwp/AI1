from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .types import DetectedDamage


@dataclass(frozen=True)
class PlateOCRConfig:
    languages: tuple[str, ...] = ("en",)
    min_confidence: float = 0.4
    max_candidates: int = 10


# Malaysian plates are usually alphanumeric, often 6-8 characters without spaces.
# Examples (varies by era/format): ABC1234D, WXX1234, WA1234A, etc.
# For the prototype, we accept: 1-3 letters + 1-5 digits + 0-2 trailing letters.
_PLATE_RE = re.compile(r"^([A-Z]{1,3})([0-9]{1,5})([A-Z]{0,2})$", re.IGNORECASE)


class PlateOCR:
    def __init__(self, cfg: PlateOCRConfig | None = None):
        self.cfg = cfg or PlateOCRConfig()
        self._reader: Optional[object] = None

    def _lazy_init(self) -> None:
        if self._reader is not None:
            return
        try:
            import easyocr  # type: ignore

            self._reader = easyocr.Reader(list(self.cfg.languages), gpu=False)
        except Exception:
            self._reader = None

    def read_plate(self, image_bgr: np.ndarray) -> tuple[Optional[str], Optional[float]]:
        """
        Returns (plate_text, confidence) or (None, None) if OCR fails.
        """
        self._lazy_init()
        if self._reader is None:
            return None, None

        try:
            import cv2  # local import

            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            ocr_results = self._reader.readtext(image_rgb, detail=1, paragraph=False)
            if not ocr_results:
                return None, None

            candidates: list[tuple[str, float]] = []
            for _bbox, text, conf in ocr_results:
                if conf < self.cfg.min_confidence:
                    continue
                cleaned = "".join(ch for ch in text.upper() if ch.isalnum())
                if not cleaned:
                    continue
                # Fullmatch helps reduce false positives like random words.
                match = _PLATE_RE.fullmatch(cleaned)
                if match:
                    candidates.append((cleaned, float(conf)))

            if not candidates:
                return None, None

            # Choose best confidence.
            candidates = sorted(candidates, key=lambda x: x[1], reverse=True)[: self.cfg.max_candidates]
            return candidates[0][0], candidates[0][1]
        except Exception:
            return None, None

