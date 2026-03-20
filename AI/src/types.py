from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional


PriorityLevel = Literal["Low", "Medium", "High"]


@dataclass(frozen=True)
class DetectedDamage:
    damage_type: str
    severity: int  # 1..5
    bbox: Optional[tuple[float, float, float, float]] = None  # x1,y1,x2,y2 (pixels)
    approx_part: Optional[str] = None


@dataclass(frozen=True)
class RepairItem:
    part: str
    damage_type: str
    priority: PriorityLevel
    estimated_cost_range: tuple[float, float]  # min,max (MYR or generic currency)
    confidence: float  # 0..1


@dataclass(frozen=True)
class Shop:
    id: str
    name: str
    rating: float
    address: str
    lat: float
    lon: float
    services: list[str]
    tags: list[str]


@dataclass(frozen=True)
class ScanResult:
    car_brand: str
    car_model: Optional[str]
    plate_text: Optional[str]
    plate_confidence: Optional[float]
    damages: list[DetectedDamage]
    repairs: list[RepairItem]
    recommended_shops: list[Shop]
    official_dealers: list[Shop]

