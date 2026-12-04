#!/usr/bin/env python3
"""Rebuild the curated website examples from local BLPR data (Python + Pillow).

This is an optional authoring utility, never a website runtime dependency.
It only writes web/assets/datasets, dataset-data.js, and dataset-sources.json.
Run from BLPR-repository/: python3 web/scripts/prepare_samples.py
"""

import ast
from collections import Counter
import csv
import json
from pathlib import Path

from PIL import Image

from prepare_b_samples import build_b_samples

WEB = Path(__file__).resolve().parents[1]
WORKSPACE = WEB.parents[1]
DATA = WORKSPACE / "BLPR-datasets"
Image.MAX_IMAGE_PIXELS = 150_000_000  # Known 12000 × 9000 camera originals.

def relative(path):
    return str(path.relative_to(WORKSPACE))

def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))

def classes(path):
    for line in path.read_text().splitlines():
        if line.startswith("names:"):
            return ast.literal_eval(line.split(":", 1)[1].strip())
    raise ValueError(f"No class mapping in {path}")

def yolo_boxes(path, names, dataset):
    boxes = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        cid, cx, cy, width, height = map(float, line.split())
        label = names[int(cid)]
        left, top = max(0, cx - width / 2), max(0, cy - height / 2)
        right, bottom = min(1, cx + width / 2), min(1, cy + height / 2)
        assert 0 <= left < right <= 1 and 0 <= top < bottom <= 1, str(path)
        kind = ("vehicle" if label == "car" else "plate") if dataset == "A" else "character"
        boxes.append({"x": round(left, 7), "y": round(top, 7),
                      "width": round(right - left, 7), "height": round(bottom - top, 7),
                      "label": label, "kind": kind})
    return boxes

def export_image(path, dataset, key):
    destination = WEB / "assets" / "datasets" / dataset.lower() / f"{key}.jpg"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(path) as image:
        original = list(image.size)
        # Keep raw pixel orientation: dataset annotations refer to these pixels.
        # Saving a fresh RGB image strips EXIF and avoids browser auto-rotation.
        image.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        image = image.convert("RGB")
        image.save(destination, "JPEG", quality=85, optimize=True)
        width, height = image.size
    return {"src": str(destination.relative_to(WEB)), "width": width, "height": height}, original

def image_files(base):
    return sorted(p for p in base.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))

provenance = {
    "readme_source": "BLPR-repository/README.md",
    "method": {
        "images": "A, C, D: curated local samples resized to fit 1200×1200 without cropping or upscaling. B: native-resolution rectangular crops from the paper figures; see B extraction provenance. All exports use JPEG quality 85 with metadata stripped and raw orientation preserved.",
        "annotations": "YOLO class centers converted to normalized top-left x/y/width/height. Minor boundary rounding is clipped to image bounds. Class IDs come from each dataset's data.yaml. No inference boxes are presented as ground truth.",
        "statistics": "A: sums from the public manifest checked against dataset_summary.json. C: count images and every nonempty YOLO annotation line by split/variant. D: source audit totals and nonempty evaluation CSV records; angle/lux data from that CSV.",
        "selection": "A: manually selected day/night, street and close-view scenes. C: visually selected recovered rectangular balanced-release crops for character, lighting, and plate-appearance variety. D: first eight of the angle-grouped illumination-quantile selection, retaining the Normal and Tilted examples in two desktop rows; images come from FINAL/BLPR-D-reviewed while capture metadata comes from the matching public-fast CSV records. Contact sheets visually inspected.",
    },
    "datasets": {},
}
datasets = {}

# A: complete, face-anonymized and reviewed release, with unchanged YOLO labels.
base = DATA / "BLPR-A-public-gpt-reviewed"
manifest = rows(base / "manifest.csv")
summary = json.loads((base / "dataset_summary.json").read_text())
a_ids = [1847, 308, 462, 770, 924, 1078, 1232, 2155]
samples, sources = [], []
for number in a_ids:
    key = f"img{number:04d}"
    entry = next(row for row in manifest if Path(row["image"]).stem == key)
    image_path, label_path = base / entry["image"], base / entry["label"]
    exported, original = export_image(image_path, "A", key)
    boxes = yolo_boxes(label_path, ["car", "plate"], "A")
    samples.append({"id": f"A-{key}", **exported,
                    "alt": f"La Paz street scene {key}, annotated with {entry['car_boxes']} car and {entry['plate_boxes']} license plate boxes.",
                    "caption": f"{key} · {entry['car_boxes']} {'car' if entry['car_boxes'] == '1' else 'cars'} · {entry['plate_boxes']} {'plate' if entry['plate_boxes'] == '1' else 'plates'}",
                    "boxes": boxes, "metadata": [{"label": "Subset", "value": entry["split"]},
                    {"label": "Annotations", "value": "Ground truth"}]})
    sources.append({"id": f"A-{key}", "image": relative(image_path), "labels": relative(label_path), "original_dimensions": original})
cars = sum(int(r["car_boxes"]) for r in manifest)
plates = sum(int(r["plate_boxes"]) for r in manifest)
assert (len(manifest), cars, plates) == (3541, 7308, 5236)
datasets["A"] = {
    "description": "Real street scenes from La Paz for vehicle and license plate detection, spanning traffic, changing viewpoints, and day and night conditions.",
    "samples": samples,
    "stats": [{"value": "12,544", "label": "Ground-truth boxes"}, {"value": "7,308", "label": "Car annotations"}, {"value": "5,236", "label": "Plate annotations"}],
    "legend": [{"kind": "vehicle", "label": "Car"}, {"kind": "plate", "label": "License plate"}],
}
provenance["datasets"]["A"] = {
    "sources": [relative(base / "README.txt"), relative(base / "manifest.csv"), relative(base / "dataset_summary.json")],
    "statistics": {"images": len(manifest), "car_boxes": cars, "plate_boxes": plates,
        "splits": summary["splits"], "dimension_pairs": len({(r["width"], r["height"]) for r in manifest})},
    "notes": ["Counts agree with the project README. Samples use the public face-anonymized reviewed release; original labels and dimensions are preserved before website resizing."],
    "samples": sources,
}

# B: native-resolution crops from the paper figures; no spatial annotations.
datasets["B"], provenance["datasets"]["B"] = build_b_samples()

# C: recovered rectangular balanced-release crops with matching native-dimension labels.
base = DATA / "FINAL" / "BLPR-C" / "BLPR-C-Balanced"
names = classes(base / "data.yaml")
c_paths = ['train/images/img00002.jpg', 'train/images/img00065.jpg', 'train/images/img00127.png', 'train/images/img00153.png', 'train/images/img00205.png', 'train/images/img00232.png', 'train/images/img00284.png', 'train/images/img00311.png']
samples, sources = [], []
for value in c_paths:
    image_path = base / value
    label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
    exported, original = export_image(image_path, "C", image_path.stem)
    boxes = yolo_boxes(label_path, names, "C")
    assert original[0] > original[1], "Gallery samples must retain rectangular source dimensions"
    samples.append({"id": f"C-{image_path.stem}", **exported,
                    "alt": f"Rectangular Bolivian plate crop {image_path.stem} with {len(boxes)} ground-truth character and plate-marking annotations.",
                    "caption": f"{image_path.stem} · {len(boxes)} annotations", "boxes": boxes,
                    "metadata": [{"label": "Variant", "value": "Balanced (recovered dimensions)"}, {"label": "Subset", "value": image_path.parents[1].name}]})
    sources.append({"id": f"C-{image_path.stem}", "image": relative(image_path), "labels": relative(label_path), "original_dimensions": original})
variants = {}
for variant in ["BLPR-C", "BLPR-C-Balanced", "BLPR-C-Balanced-and-Augmented"]:
    folder = DATA / "BLPR-C" / variant
    variant_names = classes(folder / "data.yaml")
    counts, all_classes = {}, Counter()
    for split in ["train", "valid", "test"]:
        label_files = sorted((folder / split / "labels").glob("*.txt"))
        class_counts = Counter()
        for path in label_files:
            class_counts.update(variant_names[int(line.split()[0])] for line in path.read_text().splitlines() if line.strip())
        counts[split] = {"images": len(image_files(folder / split / "images")), "annotation_files": len(label_files), "boxes": sum(class_counts.values())}
        all_classes.update(class_counts)
    variants[variant] = {"splits": counts, "images": sum(s["images"] for s in counts.values()), "boxes": sum(all_classes.values()), "classes": dict(sorted(all_classes.items())), "declared_classes": variant_names}
assert [variants[name]["images"] for name in variants] == [520, 1374, 9615]
datasets["C"] = {
    "description": "Plate crops for character-level recognition. The original collection is extended through class balancing and geometric/noise augmentation; the three variants are reported separately.",
    "samples": samples, "stats": [{"value": "4,534", "label": "Original annotation boxes"}, {"value": "33", "label": "Original label classes"}, {"value": "12,096", "label": "Balanced annotation boxes"}],
    "legend": [{"kind": "character", "label": "Character / plate marking"}],
}
provenance["datasets"]["C"] = {"sources": [relative(DATA / "BLPR-C" / name / "data.yaml") for name in variants] + [relative(base / "data.yaml"), relative(base / "manifest.csv"), relative(base / "README.txt")], "statistics": variants,
    "notes": ["All three image counts agree with the project README; variants overlap and must not be summed as independent images.", "The original class mapping has 33 classes, including one lowercase 'o' annotation; the balanced and augmented mappings have 32. Classes also include Bolivia and the '_' separator. The 4,534 original boxes include these markings, not only alphanumeric characters.", "Gallery uses eight rectangular samples from FINAL/BLPR-C/BLPR-C-Balanced, recovered from Roboflow with matching native-dimension YOLO labels. The original-variant statistics above remain separate from this balanced gallery selection. No square export labels are reused on recovered pixels."], "samples": sources}

# D: use anonymized evaluation images. Text labels are not spatial box annotations.
base = DATA / "BLPR-D-public-fast"
reviewed = DATA / "FINAL" / "BLPR-D-reviewed"
d_rows = rows(base / "labels.csv")
angles = {"Normal": "Normal", "Inclinado": "Tilted", "Pronunciado": "Steep"}
distance_labels = {"Cerca": "Near", "Medio": "Medium", "Lejos": "Far"}
selected = []
for angle in angles:
    group = sorted((r for r in d_rows if r["angle"] == angle), key=lambda r: float(r["light"]))
    selected.extend(group[int(q * (len(group) - 1))] for q in (0, .3, .6, .9))
selected = selected[:8]  # Retain the first two desktop rows.
samples, sources = [], []
for entry in selected:
    path = reviewed / entry["imagen"]
    exported, original = export_image(path, "D", path.stem)
    plate_texts = [entry[f"plate{i}"] for i in range(1, 6) if entry[f"plate{i}"]]
    plate_distances = [f"{entry[f'plate{i}']}: {distance_labels.get(entry[f'distance{i}'], entry[f'distance{i}'])}" for i in range(1, 6) if entry[f"plate{i}"]]
    lux = f"{float(entry['light']):,.0f}"
    samples.append({"id": f"D-{path.stem}", **exported,
                    "alt": f"Anonymized BLPR-D street scene {path.stem}, recorded {angles[entry['angle']].lower()} viewpoint, {lux} lux.",
                    "caption": f"{path.stem} · Viewpoint: {angles[entry['angle']]} · Illumination: {lux} lux", "boxes": [],
                    "metadata": [{"label": "Plate text", "value": ", ".join(plate_texts)},
                        {"label": "Distance categories", "value": "; ".join(plate_distances)},
                        {"label": "Viewpoint", "value": angles[entry["angle"]]}, {"label": "Illumination", "value": f"{lux} lux"}]})
    sources.append({"id": f"D-{path.stem}", "image": relative(path), "labels": relative(base / "labels.csv"), "csv_key": entry["imagen"], "original_dimensions": original})
datasets["D"] = {
    "description": "Independent real-world calibration and evaluation images with plate transcriptions. Evaluation records also include measured illumination, distance categories, and viewpoint labels.",
    "samples": samples, "stats": [{"value": "224", "label": "Calibration images"}, {"value": "503", "label": "Evaluation images"}, {"value": "3", "label": "Recorded angle categories"}], "legend": [],
}
all_d_images = image_files(base)
provenance["datasets"]["D"] = {
    "sources": [relative(reviewed / "SHA256SUMS"), relative(base / "labels.csv"), "BLPR-datasets/BLPR-D-public-fast-audit/summary.json", "BLPR-datasets/BLPR-D-public-final-audit/summary.json"],
    "statistics": {"published_suite_images": 727, "calibration_images_from_audit": 224, "evaluation_images_present": len(all_d_images),
        "evaluation_csv_rows": len(d_rows), "evaluation_angle_counts": dict(Counter(r["angle"] for r in d_rows)),
        "evaluation_lux_min": min(float(r["light"]) for r in d_rows), "evaluation_lux_max": max(float(r["light"]) for r in d_rows),
        "evaluation_plate_text_instances": sum(bool(r[f"plate{i}"]) for r in d_rows for i in range(1, 6)),
        "evaluation_images_without_csv_row": sorted({p.name for p in all_d_images} - {r["imagen"] for r in d_rows})},
    "notes": ["The 727-image published suite is 503 evaluation + 224 calibration images per the final audit. The available anonymized fast-release directory contains the 503 evaluation images; its CSV contains 499 labeled records. Four images have no CSV row. This is a label-coverage gap, not a contradiction of the published suite size.",
        "Gallery image pixels come from FINAL/BLPR-D-reviewed and were resized for web delivery with metadata removed; CSV plate text and capture metadata are joined by image filename from BLPR-D-public-fast/labels.csv. No ground-truth bounding boxes are supplied for these scenes. Predicted plate boxes in anonymization audit reports are intentionally excluded; gallery displays CSV text and capture metadata without positional overlays.",
        "Spanish metadata translated for display only: Inclinado→Tilted, Pronunciado→Steep, Cerca→Near, Medio→Medium, Lejos→Far. Distance categories are categorical, with no invented metric distances.",
        "The README reports 470 held-out evaluation instances after exclusions. That evaluation unit must not be equated with 503 source images or 499 CSV rows."], "samples": sources,
}

(WEB / "scripts" / "dataset-data.js").write_text("// Generated by scripts/prepare_samples.py; edit sources and regenerate.\nwindow.BLPR_DATASETS = " + json.dumps(datasets, indent=2, ensure_ascii=False) + ";\n")
(WEB / "dataset-sources.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({"samples": {key: len(value["samples"]) for key, value in datasets.items()},
                  "copied_bytes": sum(p.stat().st_size for p in (WEB / "assets" / "datasets").rglob("*.jpg"))}, indent=2))
