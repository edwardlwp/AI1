from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    root: Path = Path(__file__).resolve().parents[1]
    data_dir: Path = root / "data"
    models_dir: Path = root / "models"
    cache_dir: Path = root / ".cache"

    obd_codes_json: Path = data_dir / "obd_codes.json"
    shops_json: Path = data_dir / "shops.json"
    cities_json: Path = data_dir / "cities.json"
    official_dealers_json: Path = data_dir / "official_dealers.json"
    knowledge_base_json: Path = data_dir / "knowledge_base.json"

    # Damage-only model weights (e.g., cvtechniques best.pt) are expected at `damage_detector.pt`.
    # Parts model weights trained from DrBimmer (parts+damage) are optional at `parts_damage_detector.pt`.
    parts_damage_detector_pt: Path = models_dir / "parts_damage_detector.pt"


PATHS = Paths()

