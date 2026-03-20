from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from .types import DetectedDamage, PriorityLevel, RepairItem


@dataclass(frozen=True)
class RepairCostRules:
    # Currency unit for the prototype (Malaysia): MYR.
    low: tuple[float, float] = (100, 800)
    medium: tuple[float, float] = (800, 2500)
    high: tuple[float, float] = (2500, 8000)


class PriorityEngine:
    def __init__(self, rules: RepairCostRules | None = None):
        self.rules = rules or RepairCostRules()

    @staticmethod
    def _priority_level(severity: int, part: str, plate_suspected: bool) -> PriorityLevel:
        part_l = part.lower()
        if "license plate" in part_l or "plate" in part_l:
            return "High" if plate_suspected else ("Medium" if severity >= 3 else "Low")
        if severity >= 5:
            return "High"
        if severity >= 4:
            return "Medium" if "bumper" in part_l else "High"
        if severity >= 3:
            return "Medium" if "bumper" in part_l else "Medium"
        return "Low"

    def _estimated_cost_range(self, damage_type: str, part: str, severity: int) -> tuple[float, float]:
        dt = damage_type.lower()
        p = part.lower()

        # Part multipliers
        part_factor_low, part_factor_high = 1.0, 1.4
        if "bumper" in p:
            part_factor_low, part_factor_high = 1.1, 2.0
        elif "window" in p or "glass" in p:
            part_factor_low, part_factor_high = 1.2, 2.5
        elif "headlight" in p or "taillight" in p:
            part_factor_low, part_factor_high = 1.2, 2.8
        elif "wheel" in p:
            part_factor_low, part_factor_high = 1.1, 2.2
        elif "door" in p or "panel" in p:
            part_factor_low, part_factor_high = 1.0, 1.7

        # Damage base severity band
        if "broken" in dt or "missing" in dt or severity >= 5:
            base = self.rules.high
        elif "crack" in dt or severity >= 4:
            base = (1800, 5200)
        elif "dent" in dt or severity >= 3:
            base = (700, 3000)
        else:
            base = (200, 1200)

        return (base[0] * part_factor_low, base[1] * part_factor_high)

    def infer_repairs(
        self,
        damages: Iterable[DetectedDamage],
        plate_text: Optional[str],
        plate_confidence: Optional[float],
    ) -> list[RepairItem]:
        damages = list(damages)
        repairs: list[RepairItem] = []

        # License plate handling: if OCR fails, treat as "possible plate damage" (prototype logic).
        plate_suspected = plate_text is None or (plate_confidence is not None and plate_confidence < 0.2)
        if plate_suspected:
            part = "License Plate"
            damage_type = "Potential Plate Damage"
            severity = 4
            priority = self._priority_level(severity, part, plate_suspected=True)
            repairs.append(
                RepairItem(
                    part=part,
                    damage_type=damage_type,
                    priority=priority,
                    estimated_cost_range=self._estimated_cost_range("missing part", part, severity),
                    confidence=0.35,
                )
            )

        for d in damages:
            part = d.approx_part or "Unknown Car Part"
            dt = d.damage_type
            priority = self._priority_level(d.severity, part, plate_suspected=plate_suspected)
            repairs.append(
                RepairItem(
                    part=part,
                    damage_type=dt.title(),
                    priority=priority,
                    estimated_cost_range=self._estimated_cost_range(d.damage_type, part, d.severity),
                    confidence=0.5,
                )
            )

        # Sort by priority then cost range midpoint (higher first)
        pri_rank = {"High": 0, "Medium": 1, "Low": 2}
        repairs = sorted(
            repairs,
            key=lambda r: (
                pri_rank.get(r.priority, 9),
                -((r.estimated_cost_range[0] + r.estimated_cost_range[1]) / 2),
            ),
        )
        return repairs

