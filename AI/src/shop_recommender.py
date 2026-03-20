from __future__ import annotations

import math
from typing import Iterable, Optional

from .config import PATHS
from .data_loader import load_json
from .types import RepairItem, Shop


def _to_shop(d: dict) -> Shop:
    return Shop(
        id=str(d["id"]),
        name=str(d["name"]),
        rating=float(d["rating"]),
        address=str(d["address"]),
        lat=float(d["lat"]),
        lon=float(d["lon"]),
        services=list(d.get("services", [])),
        tags=list(d.get("tags", [])),
    )


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


class ShopRecommender:
    def __init__(self):
        self._shops: list[Shop] = []
        self._official_dealers: dict[str, list[Shop]] = {}
        self._cities: dict[str, dict] = {}

    def load_offline_data(self) -> None:
        shops = load_json(PATHS.shops_json)
        self._shops = [_to_shop(s) for s in shops]

        dealers = load_json(PATHS.official_dealers_json)
        self._official_dealers = {make: [_to_shop(s) for s in lst] for make, lst in dealers.items()}

        self._cities = load_json(PATHS.cities_json)

    def _user_coords(self, city: str) -> tuple[float, float]:
        city_key = city.strip()
        if city_key in self._cities:
            return float(self._cities[city_key]["lat"]), float(self._cities[city_key]["lon"])
        # If city not found, default to first known city.
        if self._cities:
            k0 = next(iter(self._cities.keys()))
            return float(self._cities[k0]["lat"]), float(self._cities[k0]["lon"])
        return 0.0, 0.0

    @staticmethod
    def _service_keywords_for_repair(repair: RepairItem) -> set[str]:
        p = repair.part.lower()
        dt = repair.damage_type.lower()
        return {p, dt, "repair", repair.priority.lower()}

    @staticmethod
    def _shop_supports_repair(shop: Shop, repair: RepairItem) -> bool:
        # Offline matching: services/tags should contain relevant keywords.
        key_words = ShopRecommender._service_keywords_for_repair(repair)
        hay = " ".join(shop.services + shop.tags).lower()
        return any(k in hay for k in key_words if k and k not in {"repair"})

    def recommend_nearby(self, user_city: str, repairs: Iterable[RepairItem], limit: int = 5) -> list[Shop]:
        repairs = list(repairs)
        user_lat, user_lon = self._user_coords(user_city)

        candidate_scores: list[tuple[float, Shop]] = []
        for shop in self._shops:
            # Support score: count how many top repairs match.
            support = 0
            for r in repairs[:3]:
                if self._shop_supports_repair(shop, r):
                    support += 1

            dist_km = _haversine_km(user_lat, user_lon, shop.lat, shop.lon)
            distance_score = max(0.0, 1.0 - (dist_km / 25.0))  # 0 beyond 25km
            score = (support * 1.3) + (shop.rating / 5.0) * 1.2 + distance_score * 0.8
            if support > 0:
                candidate_scores.append((score, shop))

        candidate_scores.sort(key=lambda x: x[0], reverse=True)
        return [s for _score, s in candidate_scores[:limit]]

    def estimate_shop_cost(self, shop: Shop, repairs: Iterable[RepairItem]) -> tuple[float, float]:
        """
        Offline mocked cost estimator:
        - Sum the cost ranges of repair items supported by the given shop.
        - If none match, fall back to the top 1 repair item.
        """
        repairs = list(repairs)
        if not repairs:
            return (0.0, 0.0)

        supported = [r for r in repairs[:5] if self._shop_supports_repair(shop, r)]
        if not supported:
            supported = repairs[:1]

        lo = sum(float(r.estimated_cost_range[0]) for r in supported)
        hi = sum(float(r.estimated_cost_range[1]) for r in supported)
        return lo, hi

    def official_dealers_for_make(self, make: str, limit: int = 3) -> list[Shop]:
        make = make.strip()
        if not make:
            return []
        lst = self._official_dealers.get(make, [])
        # Sort by rating
        lst = sorted(lst, key=lambda s: s.rating, reverse=True)
        return lst[:limit]

    def distance_km_from_city(self, user_city: str, shop: Shop) -> float:
        user_lat, user_lon = self._user_coords(user_city)
        return _haversine_km(user_lat, user_lon, shop.lat, shop.lon)

