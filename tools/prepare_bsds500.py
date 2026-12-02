from __future__ import annotations

import argparse
import shutil
import tarfile
import urllib.request
from pathlib import Path


BSDS500_URL = "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download and prepare BSDS500 images for the phase-retrieval baselines."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--dataset-name", type=str, default="BSDS500")
    parser.add_argument("--url", type=str, default=BSDS500_URL)
    parser.add_argument("--force", action="store_true")
    return parser


def download(url: str, archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if archive_path.exists() and archive_path.stat().st_size > 0:
        print(f"[BSDS500] using existing archive: {archive_path}")
        return
    print(f"[BSDS500] downloading {url}")
    with urllib.request.urlopen(url) as response, archive_path.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    print(f"[BSDS500] wrote archive: {archive_path}")


def extract(archive_path: Path, raw_dir: Path) -> Path:
    marker = raw_dir / "BSR" / "BSDS500" / "data" / "images"
    if marker.exists():
        print(f"[BSDS500] using existing extraction: {marker}")
        return marker
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"[BSDS500] extracting {archive_path}")
    with tarfile.open(archive_path, "r:gz") as archive:
        archive.extractall(raw_dir)
    if not marker.exists():
        raise FileNotFoundError(f"Expected extracted image directory not found: {marker}")
    return marker


def copy_split(source_dir: Path, target_dir: Path, force: bool) -> int:
    if target_dir.exists() and force:
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for source_path in sorted(source_dir.glob("*")):
        if not source_path.is_file() or source_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        target_path = target_dir / source_path.name
        if force or not target_path.exists():
            shutil.copy2(source_path, target_path)
        count += 1
    return count


def copy_combined_split(source_dirs: list[Path], target_dir: Path, force: bool) -> int:
    if target_dir.exists() and force:
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for source_dir in source_dirs:
        for source_path in sorted(source_dir.glob("*")):
            if not source_path.is_file() or source_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            target_path = target_dir / f"{source_dir.name}_{source_path.name}"
            if force or not target_path.exists():
                shutil.copy2(source_path, target_path)
            count += 1
    return count


def write_readme(target_root: Path, url: str, counts: dict[str, int]) -> None:
    lines = [
        "# BSDS500",
        "",
        "Prepared from the Berkeley Segmentation Dataset and Benchmark 500 archive.",
        f"Source archive: {url}",
        "",
        "Baseline-ready layout:",
        f"- train/: {counts.get('train', 0)} images",
        f"- validation/: {counts.get('validation', 0)} images, combined from the official `train`, `val`, and `test` splits",
        "",
        "The validation split is intentionally the full 500-image BSDS500 set for evaluation.",
        "The baseline scripts expose `train`, `validation`, and `all` split choices.",
        "",
    ]
    (target_root / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    data_root = args.data_root
    archive_path = data_root / "_archives" / "BSR_bsds500.tgz"
    raw_dir = data_root / "_raw" / args.dataset_name
    target_root = data_root / args.dataset_name

    download(args.url, archive_path)
    images_dir = extract(archive_path, raw_dir)

    split_map = {
        "train": "train",
    }
    counts: dict[str, int] = {}
    for source_name, target_name in split_map.items():
        source_dir = images_dir / source_name
        if not source_dir.exists():
            raise FileNotFoundError(f"Missing BSDS500 source split: {source_dir}")
        counts[target_name] = copy_split(source_dir, target_root / target_name, args.force)

    validation_sources = [images_dir / name for name in ("train", "val", "test")]
    missing = [path for path in validation_sources if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing BSDS500 source split(s): {missing}")
    counts["validation"] = copy_combined_split(validation_sources, target_root / "validation", args.force)

    write_readme(target_root, args.url, counts)
    print(f"[BSDS500] ready: {target_root}")
    for split_name, count in counts.items():
        print(f"[BSDS500] {split_name}: {count} images")


if __name__ == "__main__":
    main()
