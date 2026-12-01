#!/usr/bin/env python3
"""Create a deterministic, class-diverse ImageNet validation subset."""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
WNID_PATTERN = re.compile(r"^n\d{8}$")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Select one ImageNet-1K validation image from each of N distinct classes. "
            "Supports class-folder layouts and the official flat validation archive."
        )
    )
    parser.add_argument("--source", type=Path, required=True, help="ImageNet validation root.")
    parser.add_argument("--output", type=Path, default=Path("data/ood_imagenet100"))
    parser.add_argument("--num-images", type=int, default=100)
    parser.add_argument("--seed", type=int, default=202604)
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=None,
        help="ILSVRC2012_validation_ground_truth.txt for a flat validation directory.",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy files instead of creating symbolic links.",
    )
    return parser


def image_paths(source: Path) -> list[Path]:
    paths = sorted(
        path
        for path in source.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise FileNotFoundError(f"No images found under {source}.")
    return paths


def groups_from_class_folders(paths: list[Path]) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = defaultdict(list)
    for path in paths:
        class_name = next(
            (parent.name for parent in path.parents if WNID_PATTERN.match(parent.name)),
            None,
        )
        if class_name is not None:
            groups[class_name].append(path)
    return dict(groups)


def find_ground_truth(source: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        candidate = explicit.expanduser().resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Ground-truth file not found: {candidate}")
    candidates = [
        source / "ILSVRC2012_validation_ground_truth.txt",
        source.parent / "ILSVRC2012_validation_ground_truth.txt",
        source.parent / "devkit" / "data" / "ILSVRC2012_validation_ground_truth.txt",
        source.parent / "ILSVRC2012_devkit_t12" / "data" / "ILSVRC2012_validation_ground_truth.txt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "The validation images are not arranged in n######## class folders and "
        "ILSVRC2012_validation_ground_truth.txt was not found. Pass it with --ground-truth."
    )


def groups_from_flat_validation(
    source: Path,
    paths: list[Path],
    explicit_ground_truth: Path | None,
) -> tuple[dict[str, list[Path]], Path]:
    ground_truth = find_ground_truth(source, explicit_ground_truth)
    labels = [
        line.strip()
        for line in ground_truth.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(labels) != len(paths):
        raise ValueError(
            f"Found {len(paths)} validation images but {len(labels)} labels in {ground_truth}. "
            "The official mapping requires the complete, numerically sorted validation split."
        )
    groups: dict[str, list[Path]] = defaultdict(list)
    for path, label in zip(paths, labels):
        groups[f"class_{int(label):04d}"].append(path)
    return dict(groups), ground_truth


def select_class_diverse(
    groups: dict[str, list[Path]],
    count: int,
    seed: int,
) -> list[tuple[str, Path]]:
    if len(groups) < count:
        raise ValueError(
            f"Requested {count} distinct classes, but only {len(groups)} classes were resolved."
        )
    rng = random.Random(seed)
    class_names = sorted(groups)
    rng.shuffle(class_names)
    selected = []
    for class_name in class_names[:count]:
        candidates = sorted(groups[class_name])
        selected.append((class_name, candidates[rng.randrange(len(candidates))]))
    return selected


def main() -> None:
    args = build_parser().parse_args()
    if args.num_images <= 0:
        raise ValueError("--num-images must be positive.")
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"ImageNet validation directory not found: {source}")

    paths = image_paths(source)
    groups = groups_from_class_folders(paths)
    layout = "class_folders"
    ground_truth = None
    if len(groups) < args.num_images:
        groups, ground_truth = groups_from_flat_validation(
            source,
            paths,
            args.ground_truth,
        )
        layout = "official_flat_validation"
    selected = select_class_diverse(groups, args.num_images, args.seed)

    validation_dir = output / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    existing = [path for path in validation_dir.iterdir() if path.is_file() or path.is_symlink()]
    if existing:
        raise FileExistsError(
            f"{validation_dir} is not empty. Use a new output directory to avoid mixing subsets."
        )

    rows = []
    for output_index, (class_name, source_path) in enumerate(selected):
        source_path = source_path.resolve()
        destination = (
            validation_dir
            / f"{output_index:04d}_{class_name}{source_path.suffix.lower()}"
        )
        if args.copy:
            shutil.copy2(source_path, destination)
            storage_mode = "copy"
        else:
            destination.symlink_to(source_path)
            storage_mode = "symlink"
        rows.append(
            {
                "output_index": output_index,
                "class": class_name,
                "source_path": source_path.as_posix(),
                "destination": destination.as_posix(),
            }
        )

    manifest = {
        "dataset": "ILSVRC2012 ImageNet-1K validation",
        "source": source.as_posix(),
        "source_layout": layout,
        "ground_truth": ground_truth.as_posix() if ground_truth else None,
        "selection": "one image per distinct class after seeded class/file selection",
        "seed": args.seed,
        "num_images": len(rows),
        "num_distinct_classes": len({row["class"] for row in rows}),
        "storage_mode": storage_mode,
        "rows": rows,
    }
    (output / "subset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Prepared {len(rows)} images from {manifest['num_distinct_classes']} "
        f"ImageNet classes in {validation_dir}"
    )


if __name__ == "__main__":
    main()
