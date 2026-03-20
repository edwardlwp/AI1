from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .car_brand import CarBrandInfer
from .damage_detector import DamageDetector
from .obd_reader import OBDReader
from .plate_ocr import PlateOCR
from .priority_engine import PriorityEngine
from .shop_recommender import ShopRecommender
from .types import ScanResult


@dataclass(frozen=True)
class PipelineConfig:
    pass


class ScanPipeline:
    def __init__(self):
        self.damage = DamageDetector()
        self.plate_ocr = PlateOCR()
        self.brand_infer = CarBrandInfer()
        self.priority_engine = PriorityEngine()
        self.shops = ShopRecommender()
        self._shops_loaded = False

    def _ensure_shops_loaded(self) -> None:
        if self._shops_loaded:
            return
        self.shops.load_offline_data()
        self._shops_loaded = True

    def scan(self, image_bgr: np.ndarray, user_city: str) -> ScanResult:
        self._ensure_shops_loaded()

        car_brand, car_model, brand_conf = self.brand_infer.predict(image_bgr)
        plate_text, plate_conf = self.plate_ocr.read_plate(image_bgr)
        damages = self.damage.detect(image_bgr)

        repairs = self.priority_engine.infer_repairs(damages=damages, plate_text=plate_text, plate_confidence=plate_conf)

        recommended_shops = self.shops.recommend_nearby(user_city=user_city, repairs=repairs, limit=5)
        official_dealers = self.shops.official_dealers_for_make(car_brand, limit=3)

        return ScanResult(
            car_brand=car_brand,
            car_model=car_model,
            plate_text=plate_text,
            plate_confidence=plate_conf,
            damages=damages,
            repairs=repairs,
            recommended_shops=recommended_shops,
            official_dealers=official_dealers,
        )

