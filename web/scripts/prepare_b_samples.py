#!/usr/bin/env python3
"""Prepare BLPR-B website samples from paper figures and supplied original renders.

Run from BLPR-repository/: python3 web/scripts/prepare_b_samples.py
This updates only B in the existing website data and provenance files. The full
prepare_samples.py build imports build_b_samples() to retain the same samples.
Requires Pillow; no source dataset archive, inference, or image generation.
"""

import hashlib
import json
from pathlib import Path

from PIL import Image


WEB = Path(__file__).resolve().parents[1]
REPOSITORY = WEB.parent
WORKSPACE = REPOSITORY.parent
FIGURES = REPOSITORY / "docs" / "images"
WEATHER = "sample_synthetic_dataset.png"
PERSPECTIVE = "synthetic-perspective-variations-reduced.png"
ORIGINALS = REPOSITORY / "assets/website-sources/blpr-b-originals"
VIEWPOINT_ORIGINALS = {1: '1373.png', 2: '1376.png', 3: '1379.png', 4: '1415.png', 5: '1418.png', 6: '1421.png', 7: '1388.png', 8: '1392.png', 9: '1402.png', 10: '1406.png'}

# Half-open pixel rectangles: [left, top, right, bottom], in the source PNG.
# The six original panels are separated by a 50 px column gutter and 80 px
# caption strips. These bounds exclude the gutters and printed panel letters.
WEATHER_PANELS = [
    ("a", 1, 1, (0, 0, 1080, 720),
     "Silver car rear and Bolivian plate seen through patches of gray haze."),
    ("b", 1, 2, (1130, 0, 2210, 720),
     "Dark car rear and Bolivian plate seen through a pale, fog-like veil."),
    ("c", 2, 1, (0, 800, 1080, 1520),
     "Close view of a dark Toyota Land Cruiser rear and Bolivian plate with bright highlights."),
    ("d", 2, 2, (1130, 800, 2210, 1520),
     "Blue Toyota Land Cruiser rear and Bolivian plate overlaid with fine rain streaks."),
    ("e", 3, 1, (0, 1600, 1080, 2320),
     "Dark car rear and Bolivian plate with visible white snow-like flakes."),
    ("f", 3, 2, (1130, 1600, 2210, 2320),
     "Close view of a Bolivian plate on a dark vehicle with a bright circular lens flare."),
]

# Six top/bottom-row views, plus four intermediate views from the 4 × 7 grid.
# Angles are transcribed from the figure's visible axes, not camera ground truth.
PERSPECTIVE_CELLS = [
    (1, 1, 1, -60, 60, (21, 0, 190, 113)),
    (2, 1, 4, 0, 60, (549, 0, 718, 113)),
    (3, 1, 7, 60, 60, (1077, 0, 1246, 113)),
    (4, 4, 1, -60, 0, (21, 359, 190, 472)),
    (5, 4, 4, 0, 0, (549, 359, 718, 472)),
    (6, 4, 7, 60, 0, (1077, 359, 1246, 472)),
    (7, 2, 2, -40, 40, (197, 119, 366, 232)),
    (8, 2, 6, 40, 40, (901, 119, 1070, 232)),
    (9, 3, 2, -40, 20, (197, 239, 366, 352)),
    (10, 3, 6, 40, 20, (901, 239, 1070, 352)),
]

# Descriptions of visible effects, not the paper's inconsistent panel captions
# or an inferred record of the original augmentation settings.
VISIBLE_VARIANTS = {
    "a": ("Cloud-like haze", "Cloud-like haze", "Not specified"),
    "b": ("Fog-like haze", "Fog-like haze", "Not specified"),
    "c": ("Bright highlights", "Not specified", "Bright highlights"),
    "d": ("Rain streaks", "Rain streaks", "Not specified"),
    "e": ("Snowflakes", "Snowflakes", "Not specified"),
    "f": ("Lens flare", "Not specified", "Lens flare"),
}


def relative(path):
    return str(path.relative_to(WORKSPACE))


def build_b_samples():
    """Write deterministic figure crops and original-render JPEGs; return data and provenance."""
    destination = WEB / "assets" / "datasets" / "b"
    destination.mkdir(parents=True, exist_ok=True)
    source_images = {}
    for filename, expected_size, figure_label in [
        (WEATHER, (2210, 2400), "fig:weather-based-variations"),
        (PERSPECTIVE, (1246, 489), "fig:perspective-variations"),
    ]:
        path = FIGURES / filename
        with Image.open(path) as image:
            if image.size != expected_size:
                raise ValueError(f"Source figure dimensions changed: {path}: {image.size}")
        source_images[filename] = {
            "image": relative(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "original_dimensions": list(expected_size),
            "figure_label": figure_label,
        }

    for filename in VIEWPOINT_ORIGINALS.values():
        path = ORIGINALS / filename
        with Image.open(path) as image:
            dimensions = list(image.size)
            assert dimensions == [1080, 720], str(path)
        source_images[filename] = {
            "image": relative(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "original_dimensions": dimensions, "figure_label": "fig:perspective-variations",
            "kind": "Original synthetic render", "quality": 90,
        }
    samples, sources = [], []

    def export(filename, key, crop, caption, alt, metadata, mapping):
        source = source_images[filename]
        left, top, right, bottom = crop
        width, height = source["original_dimensions"]
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(f"Invalid crop for {filename}: {crop}")
        target = destination / f"{key}.jpg"
        with Image.open(WORKSPACE / source["image"]) as image:
            image = image.crop(crop).convert("RGBA")
            # The perspective PNG has palette entries with alpha 254/255.
            # Preserve their stored RGB values when exporting opaque JPEGs.
            if image.getchannel("A").getextrema()[0] < 254:
                raise ValueError(f"Unexpected transparency in {filename}: {crop}")
            image = image.convert("RGB")
            image.save(target, "JPEG", quality=source.get("quality", 85), optimize=True)
            output_dimensions = list(image.size)
        samples.append({
            "id": f"B-{key}", "src": str(target.relative_to(WEB)),
            "width": output_dimensions[0], "height": output_dimensions[1],
            "alt": f"BLPR-B sample: {alt}",
            "caption": caption, "boxes": [],
            "metadata": [{"label": "Source", "value": source.get("kind", "Paper figure sample")}, *metadata],
        })
        sources.append({
            "id": f"B-{key}", "image": source["image"],
            "source_sha256": source["sha256"],
            "original_dimensions": source["original_dimensions"],
            "crop_rect": list(crop), "output_dimensions": output_dimensions,
            "figure_label": source["figure_label"], **mapping,
        })

    for panel, row, column, crop, alt in WEATHER_PANELS:
        title, weather, light = VISIBLE_VARIANTS[panel]
        export(WEATHER, f"weather-{panel}", crop, alt, alt,
               [{"label": "Weather variant", "value": weather},
                {"label": "Light variant", "value": light},
                {"label": "Viewpoint variant", "value": "Not specified"}],
               {"panel": panel, "row": row, "column": column})
        samples[-1]["title"] = title

    for number, row, column, horizontal, vertical, crop in PERSPECTIVE_CELLS:
        export(VIEWPOINT_ORIGINALS[number], f"viewpoint-{number}", (0, 0, 1080, 720), "The same vehicle and plate rendered from a different camera position.",
               f"Silver car rear and Bolivian plate; figure axes label this cell "
               f"horizontal {horizontal}° and vertical {vertical}°.",
               [{"label": "Weather variant", "value": "Not specified"},
                {"label": "Light variant", "value": "Not specified"},
                {"label": "Viewpoint variant", "value": str(number)},
                {"label": "Horizontal angle (figure)", "value": f"{horizontal}°"},
                {"label": "Vertical angle (figure)", "value": f"{vertical}°"}],
               {"row": row, "column": column, "matched_figure_crop_rect": list(crop),
                "horizontal_angle_figure_degrees": horizontal,
                "vertical_angle_figure_degrees": vertical})
        samples[-1]["title"] = f"Viewpoint variant {number}"

    dataset = {
        "description": "Blender-generated scenes vary viewpoint, illumination, obstruction, and weather to support detector pretraining and synthetic-to-real adaptation. Gallery samples combine paper weather/light panels and matching original viewpoint renders.",
        "samples": samples,
        "stats": [{"value": "49,392", "label": "Synthetic renders"},
                  {"value": "36", "label": "Unique plate numbers"}],
        "legend": [],
    }
    provenance = {
        "sources": [relative(REPOSITORY / "README.md"), relative(REPOSITORY / "docs" / "main.tex"),
                    *[source["image"] for source in source_images.values()]],
        "source_locations": {
            "published_image_count": "BLPR-repository/README.md:152",
            "dataset_composition": "BLPR-repository/docs/main.tex:201",
            "base_image_count_table": "BLPR-repository/docs/main.tex:140",
            "weather_caption": "BLPR-repository/docs/main.tex:225",
        },
        "source_images": list(source_images.values()),
        "method": {
            "images": "Six weather/light paper panels exported at JPEG quality 85. Ten original 1080×720 viewpoint PNGs matched to the paper grid, exported whole at JPEG quality 90. No resizing or upscaling. Source PNGs preserved unchanged outside the website in assets/website-sources/blpr-b-originals. Matching used thumbnail pixel differences followed by visual inspection; viewpoint 5 has a lighting difference but the same composition.",
            "crop_coordinates": "[left, top, right, bottom] in original source pixels; right and bottom are exclusive. Grid rows and columns are 1-based.",
            "selection": "All six weather/light panels, followed by the first, middle, and last columns of the top and bottom rows of the 4×7 perspective figure, then columns 2 and 6 of rows 2 and 3.",
            "annotations": "No annotation files accompany these figure samples. Every sample has boxes: []; panel and angle metadata describe the paper figure, not ground-truth annotations.",
        },
        "statistics": {
            "published_images": 49392, "base_images": 5292, "obstructed_images": 1764,
            "augmented_images": 42336, "unique_plate_numbers": 36,
            "vehicle_models": 5, "colors_per_vehicle_model": 3,
            "environmental_conditions": 6, "displayed_samples": len(samples), "figure_crops": 6, "original_viewpoint_renders": 10,
        },
        "notes": [
            "The README and main.tex dataset prose report 49,392 final images: 5,292 base + 1,764 obstructed + 42,336 augmented. The comparative table in main.tex reports 5,292 for BLPR-B, matching the base subset rather than the final collection; the website uses the final total.",
            "The prose reports six environmental conditions, with 1,764 obstructed and 5,292 unobstructed images per condition: 6 × (1,764 + 5,292) = 42,336 augmented images. Counts are published claims, not a local corpus audit.",
            "The weather figure caption labels (a) sun flare, (b) fog, (c) snowflakes, (d) rain, (e) cloudy conditions, and (f) luminosity variation. This conflicts with the visible image, including snow-like flakes in (e) and lens flare in (f). Public titles and variant descriptions instead describe visible appearance, not verified augmentation settings. Unavailable settings are marked Not specified, never inferred as None. Original panel letters remain only in internal IDs and provenance.",
            "Viewpoint angles are transcribed from visible figure axes: horizontal −60°, −40°, 0°, 40°, 60° and vertical 60°, 40°, 20°, 0° for the selected cells. The prose describes different Blender angle ranges (horizontal 150° to 30°, vertical 150° to 90°); no conversion between conventions is inferred.",
            "Six weather/light crops come from paper figures; ten original viewpoint renders were supplied in Desktop/viewpoint grid. Figure-axis labels remain based on visually matched cells, not independently verified camera metadata. No spatial bounding boxes are inferred.",
        ],
        "samples": sources,
    }
    return dataset, provenance


def main():
    """Refresh B without loading or re-exporting A, C, or D."""
    data_path = WEB / "scripts" / "dataset-data.js"
    sources_path = WEB / "dataset-sources.json"
    contents = data_path.read_text(encoding="utf-8")
    marker = "window.BLPR_DATASETS = "
    prefix, assignment = contents.split(marker, 1)
    datasets = json.loads(assignment.strip().removesuffix(";"))
    provenance = json.loads(sources_path.read_text(encoding="utf-8"))
    if "B" not in datasets or "B" not in provenance["datasets"]:
        raise ValueError("Expected existing B entries in website data and provenance")
    datasets["B"], provenance["datasets"]["B"] = build_b_samples()
    data_path.write_text(prefix + marker + json.dumps(datasets, indent=2, ensure_ascii=False) + ";\n", encoding="utf-8")
    sources_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": "B", "samples": len(datasets["B"]["samples"]),
                      "exported_bytes": sum((WEB / sample["src"]).stat().st_size for sample in datasets["B"]["samples"])}, indent=2))


if __name__ == "__main__":
    main()
