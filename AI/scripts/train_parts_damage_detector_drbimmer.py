from __future__ import annotations

import argparse
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class ClassSpec:
    id_to_name: list[str]

    def name_to_id(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.id_to_name)}


DRBIMMER_DAMAGE_ANN_DIRNAME = "Car parts dataset"
DRBIMMER_DAMAGE_FILE_DIRNAME = "File1"
DRBIMMER_DAMAGE_ANN_SUBDIR = "ann"
DRBIMMER_DAMAGE_IMG_SUBDIR = "img"

DRBIMMER_PART_ANN_DIRNAME = "Car damages dataset"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _polygon_to_yolo_seg_line(class_id: int, polygon: list[list[float]], width: int, height: int) -> str:
    # polygon is a list of [x,y] points (pixel coords). YOLOv8-seg expects normalized polygon coords.
    if len(polygon) < 3:
        raise ValueError("Polygon must have >= 3 points")
    coords: list[str] = [str(class_id)]
    for x, y in polygon:
        xn = max(0.0, min(1.0, float(x) / max(1, width)))
        yn = max(0.0, min(1.0, float(y) / max(1, height)))
        coords.append(f"{xn:.6f}")
        coords.append(f"{yn:.6f}")
    return " ".join(coords)


def _damage_class_title_to_unified(class_title: str) -> Optional[str]:
    t = class_title.strip().lower()
    # Map DrBimmer damage labels into the 3 damage-type classes used by the prototype.
    if t in {"dent"}:
        return "dent"
    if t in {"scratch", "paint chip", "cracked", "flaking", "corrosion"}:
        return "scratch"
    if t in {"broken part", "missing part"}:
        # Prototype expects "broken glass" for priority logic.
        return "broken glass"
    return None


def _discover_files(ann_dir: Path) -> list[Path]:
    if not ann_dir.exists():
        raise FileNotFoundError(f"Missing annotation dir: {ann_dir}")
    return sorted([p for p in ann_dir.iterdir() if p.suffix.lower() == ".json"])


def build_yolo_seg_dataset(
    drbimmer_root: Path,
    out_dataset_dir: Path,
    seed: int,
    val_ratio: float,
) -> ClassSpec:
    """
    Converts DrBimmer's local annotation JSON structure into YOLOv8 segmentation labels.

    Expected local structure (after downloading/unzipping from Hugging Face):
      drbimmer_root/
        Car parts dataset/File1/ann/*.json
        Car parts dataset/File1/img/*
        Car damages dataset/File1/ann/*.json
        Car damages dataset/File1/img/*
    """
    damage_ann_dir = drbimmer_root / DRBIMMER_DAMAGE_ANN_DIRNAME / DRBIMMER_DAMAGE_FILE_DIRNAME / DRBIMMER_DAMAGE_ANN_SUBDIR
    damage_img_dir = drbimmer_root / DRBIMMER_DAMAGE_ANN_DIRNAME / DRBIMMER_DAMAGE_FILE_DIRNAME / DRBIMMER_DAMAGE_IMG_SUBDIR

    part_ann_dir = drbimmer_root / DRBIMMER_PART_ANN_DIRNAME / DRBIMMER_DAMAGE_FILE_DIRNAME / DRBIMMER_DAMAGE_ANN_SUBDIR
    part_img_dir = drbimmer_root / DRBIMMER_PART_ANN_DIRNAME / DRBIMMER_DAMAGE_FILE_DIRNAME / DRBIMMER_DAMAGE_IMG_SUBDIR

    damage_files = _discover_files(damage_ann_dir)
    part_files = _discover_files(part_ann_dir)

    # Part class titles come from the "Car damages dataset/meta.json" file (contains part titles).
    part_meta = _load_json(drbimmer_root / DRBIMMER_PART_ANN_DIRNAME / "meta.json")
    part_class_titles = sorted({c["title"] for c in part_meta.get("classes", [])})

    # Unified damage class titles (fixed mapping).
    unified_damage_titles = ["scratch", "dent", "broken glass"]

    # Full class list: parts first, then damage classes.
    id_to_name = part_class_titles + unified_damage_titles
    spec = ClassSpec(id_to_name=id_to_name)
    name_to_id = spec.name_to_id()

    # Prepare output directories
    (out_dataset_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (out_dataset_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (out_dataset_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (out_dataset_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)

    # Create a combined list of (source, ann_path) items to split deterministically.
    items: list[tuple[str, Path]] = []
    for p in damage_files:
        items.append(("damage", p))
    for p in part_files:
        items.append(("part", p))

    random.Random(seed).shuffle(items)
    val_count = int(len(items) * val_ratio)
    val_set = set(items[:val_count])

    def _write_item(source_kind: str, ann_path: Path) -> None:
        json_obj = _load_json(ann_path)
        size = json_obj.get("size", {})
        width = int(size.get("width", 0))
        height = int(size.get("height", 0))
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image size in {ann_path}")

        # Image filename is annotation filename without the trailing '.json'
        img_basename = ann_path.name[: -len(".json")]  # e.g., "Car damages 101.png"
        img_stem = Path(img_basename).stem  # e.g., "Car damages 101"
        if source_kind == "damage":
            img_path = damage_img_dir / img_basename
        else:
            img_path = part_img_dir / img_basename

        if not img_path.exists():
            raise FileNotFoundError(f"Missing image for {ann_path}: {img_path}")

        # output names (stem must match label stem rules: image name without extension)
        stem = f"{source_kind}_{img_stem}"  # unique stem per source kind
        out_img_path = (out_dataset_dir / "images" / ("val" if (source_kind, ann_path) in val_set else "train")) / (
            stem + img_path.suffix
        )
        out_label_path = (out_dataset_dir / "labels" / ("val" if (source_kind, ann_path) in val_set else "train")) / (
            stem + ".txt"
        )

        shutil.copy2(img_path, out_img_path)

        lines: list[str] = []
        for obj in json_obj.get("objects", []):
            class_title = str(obj.get("classTitle", "")).strip()
            if not class_title:
                continue

            if source_kind == "damage":
                unified = _damage_class_title_to_unified(class_title)
                if unified is None:
                    continue
                class_id = name_to_id[unified]
            else:
                # parts dataset -> keep part class titles as-is
                if class_title not in name_to_id:
                    # In case the meta differs from our extracted class set.
                    continue
                class_id = name_to_id[class_title]

            points = obj.get("points", {})
            exterior = points.get("exterior", [])
            if not exterior:
                continue
            # json stores polygon points as list of [x,y] pairs
            lines.append(_polygon_to_yolo_seg_line(class_id=class_id, polygon=exterior, width=width, height=height))

        out_label_path.write_text("\n".join(lines), encoding="utf-8")

    for kind, p in items:
        _write_item(kind, p)

    return spec


def write_dataset_yaml(out_dataset_dir: Path, spec: ClassSpec) -> Path:
    yaml_path = out_dataset_dir / "dataset.yaml"
    train_dir = str(out_dataset_dir / "images" / "train")
    val_dir = str(out_dataset_dir / "images" / "val")
    names_list = ", ".join([f"'{n}'" for n in spec.id_to_name])
    yaml_text = (
        f"train: {train_dir}\n"
        f"val: {val_dir}\n"
        f"nc: {len(spec.id_to_name)}\n"
        f"names: [{names_list}]\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--drbimmer-root",
        type=str,
        default="data/datasets/drbimmer_car_parts_damage/",
        help="Path to extracted DrBimmer dataset root folder.",
    )
    parser.add_argument("--out-dataset-dir", type=str, default="data/drbimmer_yolo_seg_merged/")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--yolo-base", type=str, default="yolov8n-seg.pt")
    parser.add_argument("--save-best-to", type=str, default="models/parts_damage_detector.pt")
    args = parser.parse_args()

    drbimmer_root = Path(args.drbimmer_root).resolve()
    out_dataset_dir = Path(args.out_dataset_dir).resolve()

    # Convert to YOLOv8 segmentation dataset
    spec = build_yolo_seg_dataset(
        drbimmer_root=drbimmer_root,
        out_dataset_dir=out_dataset_dir,
        seed=args.seed,
        val_ratio=args.val_ratio,
    )

    # Write dataset yaml
    # Note: Ultralytics expects YAML, but we write JSON-ish dict as a placeholder to avoid non-ASCII YAML complexities.
    # If training fails due to format, change write_dataset_yaml to real YAML.
    yaml_path = write_dataset_yaml(out_dataset_dir, spec)

    print(f"Dataset conversion complete. Class count: {len(spec.id_to_name)}")
    print(f"Dataset dir: {out_dataset_dir}")
    print(f"Dataset spec file: {yaml_path}")

    # Train
    try:
        from ultralytics import YOLO  # type: ignore

        model = YOLO(args.yolo_base)
        results = model.train(
            data=str(yaml_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
        )

        # Ultralytics saves best.pt under runs. We copy it if found.
        best_path: Optional[Path] = None
        runs_dir = Path("runs")
        if runs_dir.exists():
            # Best effort: pick the newest best.pt.
            candidates = sorted(list(runs_dir.rglob("best.pt")), key=lambda p: p.stat().st_mtime, reverse=True)
            if candidates:
                best_path = candidates[0]

        if best_path is None:
            print("Training finished but could not locate best.pt automatically.")
            return

        save_best_to = Path(args.save_best_to).resolve()
        save_best_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_path, save_best_to)
        print(f"Saved best model to: {save_best_to}")
    except Exception as e:
        raise RuntimeError(
            f"Training step failed: {e}\n"
            "If you're missing dependencies, run: pip install -r requirements.txt\n"
            "Also verify that the dataset YAML format is compatible with your Ultralytics version."
        )


if __name__ == "__main__":
    main()

