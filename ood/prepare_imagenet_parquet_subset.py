#!/usr/bin/env python3
"""Extract a deterministic, class-diverse ImageNet validation subset from Parquet."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/ood_imagenet100"))
    parser.add_argument("--num-images", type=int, default=100)
    parser.add_argument("--seed", type=int, default=202604)
    parser.add_argument("--source-repo", type=str, required=True)
    parser.add_argument("--source-revision", type=str, required=True)
    return parser


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extension(image_record: dict[str, object], payload: bytes) -> str:
    original = Path(str(image_record.get("path") or "")).suffix.lower()
    if original in IMAGE_SUFFIXES:
        return original
    with Image.open(io.BytesIO(payload)) as image:
        detected = (image.format or "JPEG").lower()
    return ".jpg" if detected in {"jpg", "jpeg"} else f".{detected}"


def main() -> None:
    args = build_parser().parse_args()
    if args.num_images <= 0:
        raise ValueError("--num-images must be positive.")
    parquet = args.parquet.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not parquet.is_file():
        raise FileNotFoundError(f"Parquet shard not found: {parquet}")

    parquet_file = pq.ParquetFile(parquet)
    metadata = json.loads(parquet_file.schema_arrow.metadata[b"huggingface"])
    class_names = metadata["info"]["features"]["label"]["names"]
    table = pq.read_table(parquet, columns=["image", "label", "id"])
    labels = [int(value) for value in table.column("label").to_pylist()]
    source_ids = [int(value) for value in table.column("id").to_pylist()]
    images = table.column("image").to_pylist()

    groups: dict[int, list[int]] = defaultdict(list)
    for row_index, label in enumerate(labels):
        groups[label].append(row_index)
    if len(groups) < args.num_images:
        raise ValueError(
            f"Shard contains {len(groups)} distinct classes; {args.num_images} are required."
        )

    rng = random.Random(args.seed)
    selected_labels = sorted(groups)
    rng.shuffle(selected_labels)
    selected: list[tuple[int, int]] = []
    for label in selected_labels[: args.num_images]:
        candidates = sorted(groups[label], key=lambda index: source_ids[index])
        selected.append((label, candidates[rng.randrange(len(candidates))]))

    validation_dir = output / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    existing = [
        path for path in validation_dir.iterdir() if path.is_file() or path.is_symlink()
    ]
    if existing:
        raise FileExistsError(
            f"{validation_dir} is not empty. Use a new output directory to avoid mixing subsets."
        )

    rows = []
    for output_index, (label, row_index) in enumerate(selected):
        image_record = images[row_index]
        payload = image_record["bytes"]
        if not isinstance(payload, bytes):
            raise TypeError(f"Row {row_index} does not contain embedded image bytes.")
        with Image.open(io.BytesIO(payload)) as image:
            image.verify()
        wnid = str(class_names[label])
        suffix = extension(image_record, payload)
        destination = validation_dir / f"{output_index:04d}_{wnid}{suffix}"
        destination.write_bytes(payload)
        rows.append(
            {
                "output_index": output_index,
                "class": wnid,
                "class_index": label,
                "source_row": row_index,
                "source_id": source_ids[row_index],
                "source_image_path": image_record.get("path"),
                "destination": destination.as_posix(),
                "image_sha256": sha256_bytes(payload),
            }
        )

    manifest = {
        "dataset": "ILSVRC2012 ImageNet-1K validation (public Hugging Face mirror)",
        "source_repo": args.source_repo,
        "source_revision": args.source_revision,
        "source_shard": parquet.as_posix(),
        "source_shard_sha256": sha256_file(parquet),
        "source_shard_rows": parquet_file.metadata.num_rows,
        "source_shard_distinct_classes": len(groups),
        "selection": (
            "one image per distinct class after seeded class and within-class selection"
        ),
        "seed": args.seed,
        "num_images": len(rows),
        "num_distinct_classes": len({row["class"] for row in rows}),
        "storage_mode": "extracted original encoded bytes",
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
