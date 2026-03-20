from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import requests


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def download_obd_dtc(out_path: Path) -> None:
    url = "https://raw.githubusercontent.com/rns4731/OBDIIPCTroubleCodes/master/obdcodes.json"
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    # File is a single huge JSON mapping.
    obj = resp.json()
    out_path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def download_damage_detector_weights(out_path: Path) -> None:
    """
    Downloads a pre-trained YOLO/segmentation checkpoint from Hugging Face.
    The prototype can be fine-tuned later if you provide your own dataset.
    """
    url = "https://huggingface.co/datasets/cvtechniques/vehicle-damage-segmentation/resolve/main/best.pt"
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    out_path.write_bytes(resp.content)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-obd-dtc", action="store_true", help="Download a large offline OBD-II DTC mapping JSON.")
    parser.add_argument(
        "--download-damage-weights",
        action="store_true",
        help="Download a pre-trained damage detector checkpoint (YOLO/segmentation) for inference.",
    )
    args = parser.parse_args()

    ensure_dirs()

    if args.download_obd_dtc:
        out_path = DATA_DIR / "obd_codes.json"
        print(f"Downloading OBD-II DTC mapping -> {out_path}")
        download_obd_dtc(out_path)
        print("Done.")

    if args.download_damage_weights:
        out_path = MODELS_DIR / "damage_detector.pt"
        print(f"Downloading damage detector weights -> {out_path}")
        download_damage_detector_weights(out_path)
        print("Done.")


if __name__ == "__main__":
    sys.exit(main())

