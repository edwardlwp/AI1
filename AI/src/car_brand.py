from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class CarBrandConfig:
    model_name: str = "openai/clip-vit-base-patch32"
    top_k: int = 3


COMMON_MAKE_MODELS: list[str] = [
    # Toyota
    "Toyota Camry",
    "Toyota Corolla",
    "Toyota RAV4",
    # Honda
    "Honda Civic",
    "Honda Accord",
    "Honda CR-V",
    # Nissan
    "Nissan Altima",
    "Nissan Sentra",
    "Nissan X-Trail",
    # BMW / Mercedes / Audi
    "BMW 3 Series",
    "BMW X5",
    "Mercedes-Benz C-Class",
    "Mercedes-Benz E-Class",
    "Audi A4",
    "Audi Q5",
    # Ford
    "Ford Focus",
    "Ford Escape",
    "Ford Ranger",
    # Volkswagen / Hyundai / Kia
    "Volkswagen Golf",
    "Hyundai Elantra",
    "Hyundai Sonata",
    "Kia Sportage",
    "Kia Sorento",
    # Mazda / Subaru
    "Mazda 3",
    "Mazda CX-5",
    "Subaru Outback",
    "Subaru Forester",
    # Others
    "Lexus ES",
    "Lexus RX",
    "Tesla Model 3",
    "Tesla Model Y",
    # Malaysia (common local brands)
    "Proton Saga",
    "Proton X50",
    "Proton X70",
    "Perodua Myvi",
    "Perodua Bezza",
    "Perodua Ativa",
]


def _split_make_model(label: str) -> tuple[str, Optional[str]]:
    label = label.strip()
    # Simple parsing: make is first token(s) until numeric model or known pattern.
    parts = label.split(" ")
    if not parts:
        return "Unknown", None
    if label.lower().startswith("mercedes-benz "):
        return "Mercedes-Benz", label[len("Mercedes-Benz ") :]
    if label.lower().startswith("land rover "):
        return "Land Rover", label[len("Land Rover ") :]
    if parts[0] in {
        "Toyota",
        "Honda",
        "Nissan",
        "BMW",
        "Audi",
        "Ford",
        "Volkswagen",
        "Hyundai",
        "Kia",
        "Mazda",
        "Subaru",
        "Lexus",
        "Tesla",
        "Proton",
        "Perodua",
    }:
        return parts[0], " ".join(parts[1:]) if len(parts) > 1 else None
    return parts[0], " ".join(parts[1:]) if len(parts) > 1 else None


class CarBrandInfer:
    def __init__(self, cfg: CarBrandConfig | None = None):
        self.cfg = cfg or CarBrandConfig()
        self._model = None
        self._processor = None
        self._labels = COMMON_MAKE_MODELS

    def _lazy_init(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        try:
            from transformers import CLIPModel, CLIPProcessor  # type: ignore
            # Offline-friendly: if the checkpoint isn't cached locally, we fall back to Unknown.
            self._processor = CLIPProcessor.from_pretrained(self.cfg.model_name, local_files_only=True)
            self._model = CLIPModel.from_pretrained(self.cfg.model_name, local_files_only=True)
        except Exception:
            self._model = None
            self._processor = None

    def predict(self, image_bgr: np.ndarray) -> tuple[str, Optional[str], float]:
        """
        Returns (car_brand, car_model, confidence[0..1]).
        """
        self._lazy_init()
        if self._model is None or self._processor is None:
            return "Unknown", None, 0.0

        try:
            import cv2  # local import

            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(image_rgb)

            texts = [f"a photo of {lab}" for lab in self._labels]
            inputs = self._processor(text=texts, images=pil, return_tensors="pt", padding=True)
            with np.errstate(all="ignore"):
                import torch  # local import

                outputs = self._model(**inputs)
                logits_per_image = outputs.logits_per_image  # shape (1, n_text)
                probs = torch.softmax(logits_per_image, dim=1).squeeze(0)
                top_idx = int(torch.argmax(probs).item())
                conf = float(probs[top_idx].item())

            best_label = self._labels[top_idx]
            brand, model = _split_make_model(best_label)
            return brand, model, conf
        except Exception:
            return "Unknown", None, 0.0

