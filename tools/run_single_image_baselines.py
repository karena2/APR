from __future__ import annotations

import argparse
import base64
import csv
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from baselines.common import branch_aligned_phase_display, observation_display_image  # noqa: E402
from utils.metrics import align_to_ground_truth  # noqa: E402

DEFAULT_IMAGE_PATH = ROOT_DIR / "data" / "nala.jpeg"
DEFAULT_BEST_VARIANT_METHODS = [
    "B1A",
    "B1B",
    "B2A",
    "B2B",
    "B3A",
    "B3B",
    "B4A",
    "B4B",
    "B5A",
    "B5B",
    "B6",
    "B7A",
    "B7B",
    "B8A",
    "B8B",
    "B9A",
    "B9B",
    "B10A",
    "B10B",
    "B11A",
    "B12",
    "B12B",
]

TRAINING_TIMING_ARTIFACTS = {
    "B8A": ROOT_DIR / "runs" / "baselines" / "B8A_unrolled_raf" / "checkpoint.pt",
    "B8B": ROOT_DIR / "runs" / "baselines" / "B8B_bregman_unrolled_raf" / "checkpoint.pt",
    "B9A": ROOT_DIR / "runs" / "baselines" / "B9A_fixed_mask_unrolled_pr" / "checkpoint.pt",
    "B9B": ROOT_DIR / "runs" / "baselines" / "B9B_bregman_fixed_mask_unrolled_pr" / "checkpoint.pt",
    "B10A": ROOT_DIR / "runs" / "baselines" / "B10A_hionet_ap" / "checkpoint.pt",
    "B10B": ROOT_DIR / "runs" / "baselines" / "B10B_bregman_hionet_ap" / "checkpoint.pt",
    "B12": ROOT_DIR / "runs" / "baselines" / "B12_agentic_selector" / "training_history.json",
    "B12B": ROOT_DIR / "runs" / "baselines" / "B12_agentic_selector" / "training_history.json",
    "B13": ROOT_DIR / "runs" / "baselines" / "B13_agentic_unrolled" / "training_history.json",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare one input image, run selected baseline methods on it, and export PSNR tables plus "
            "JPG/SVG visualizations of the adjusted input and reconstructions."
        )
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_IMAGE_PATH,
        help=f"Input image path. Defaults to {DEFAULT_IMAGE_PATH.as_posix()}.",
    )
    parser.add_argument("--output-root", type=Path, default=Path("runs/single_image"))
    parser.add_argument("--methods", type=str, default="all", help="Comma-separated methods or all.")
    parser.add_argument(
        "--best-variants",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For A/B baseline families, export only the higher-PSNR variant and exclude B0.",
    )
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--resize-mode", type=str, default="crop", choices=["crop", "pad", "stretch"])
    parser.add_argument("--num-masks", type=int, default=1)
    parser.add_argument("--mask-design", type=str, default="uniform_phase", choices=["gaussian", "uniform_phase", "binary_j"])
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--max-iters", type=int, default=600)
    parser.add_argument("--agent-max-iters", type=int, default=600)
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument(
        "--continue-on-error",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Continue the single-image comparison when an individual baseline fails.",
    )
    parser.add_argument(
        "--stochastic-agent-eval-actions",
        default=True,
        action="store_true",
        help="Use stochastic B12/B12B action sampling.",
    )
    parser.add_argument("--convergence-plot", action="store_true")
    return parser


def safe_token(value: str) -> str:
    token = "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in str(value).strip())
    token = token.strip("._-")
    return token or "image"


def effective_methods_arg(args: argparse.Namespace) -> str:
    if args.best_variants and args.methods.strip().lower() == "all":
        return ",".join(DEFAULT_BEST_VARIANT_METHODS)
    return args.methods


def prepare_image(image_path: Path, image_size: int, resize_mode: str) -> Image.Image:
    image = Image.open(image_path).convert("L")
    if resize_mode == "crop":
        image = ImageOps.fit(image, (image_size, image_size), method=Image.Resampling.BICUBIC, centering=(0.5, 0.5))
    elif resize_mode == "pad":
        image.thumbnail((image_size, image_size), Image.Resampling.BICUBIC)
        canvas = Image.new("L", (image_size, image_size), 0)
        left = (image_size - image.width) // 2
        top = (image_size - image.height) // 2
        canvas.paste(image, (left, top))
        image = canvas
    else:
        image = image.resize((image_size, image_size), Image.Resampling.BICUBIC)
    return image


def write_embedded_svg(image_path: Path, svg_path: Path, title: str | None = None) -> None:
    image = Image.open(image_path)
    mime = "image/jpeg" if image_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    payload = base64.b64encode(image_path.read_bytes()).decode("ascii")
    title_node = f"<title>{html.escape(title)}</title>" if title else ""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{image.width}" height="{image.height}" '
        f'viewBox="0 0 {image.width} {image.height}">\n'
        f"  {title_node}\n"
        f'  <image width="{image.width}" height="{image.height}" preserveAspectRatio="none" '
        f'href="data:{mime};base64,{payload}"/>\n'
        "</svg>\n"
    )
    svg_path.write_text(svg, encoding="utf-8")


def image_data_uri(image_path: Path) -> str:
    mime = "image/jpeg" if image_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    payload = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def save_adjusted_input(image: Image.Image, dataset_dir: Path, assets_dir: Path, stem: str) -> dict[str, str]:
    validation_dir = dataset_dir / "validation"
    train_dir = dataset_dir / "train"
    validation_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)
    dataset_image = validation_dir / "sample_000000.png"
    image.save(dataset_image)
    image.save(train_dir / "sample_000000.png")

    assets_dir.mkdir(parents=True, exist_ok=True)
    png_path = assets_dir / f"{stem}_adjusted.png"
    jpg_path = assets_dir / f"{stem}_adjusted.jpg"
    svg_path = assets_dir / f"{stem}_adjusted.svg"
    image.save(png_path)
    image.convert("RGB").save(jpg_path, quality=95)
    write_embedded_svg(png_path, svg_path, title="Adjusted input image")
    return {"dataset_png": dataset_image.as_posix(), "png": png_path.as_posix(), "jpg": jpg_path.as_posix(), "svg": svg_path.as_posix()}


def run_baseline_final(args: argparse.Namespace, dataset_dir: Path, save_root: Path, log_path: Path) -> Path:
    command = [
        args.python,
        "Baseline_final.py",
        "--data-dir",
        dataset_dir.as_posix(),
        "--split",
        "validation",
        "--save-dir",
        save_root.as_posix(),
        "--image-size",
        str(args.image_size),
        "--num-masks",
        str(args.num_masks),
        "--mask-design",
        args.mask_design,
        "--max-samples",
        "1",
        "--start-index",
        "0",
        "--seed",
        str(args.seed),
        "--precision",
        str(args.precision),
        "--device",
        args.device,
        "--snr-db",
        str(args.snr_db),
        "--methods",
        effective_methods_arg(args),
        "--max-iters",
        str(args.max_iters),
        "--agent-max-iters",
        str(args.agent_max_iters),
        "--no-train-unrolling",
        "--use-cached-learned-checkpoints",
        "--plot-sample-offset",
        "0",
    ]
    if args.continue_on_error:
        command.append("--continue-on-error")
    if args.stochastic_agent_eval_actions:
        command.append("--stochastic-agent-eval-actions")
    if not args.convergence_plot:
        command.append("--no-convergence-plot")

    print("[single image] running Baseline_final.py", flush=True)
    print("[single image] " + " ".join(command), flush=True)
    save_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=ROOT_DIR,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        output_dir: Path | None = None
        for line in process.stdout:
            print(line, end="")
            log_handle.write(line)
            if line.startswith("Writing run outputs to:"):
                output_dir = ROOT_DIR / line.split(":", 1)[1].strip()
        return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)
    if output_dir is None:
        candidates = sorted((ROOT_DIR / save_root).glob("*"), key=lambda path: path.stat().st_mtime, reverse=True)
        if not candidates:
            raise FileNotFoundError(f"Could not locate Baseline_final output under {save_root}")
        output_dir = candidates[0]
    return output_dir


def read_comparison_table(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def add_failed_method_rows(rows: list[dict[str, str]], log_path: Path) -> list[dict[str, str]]:
    if not log_path.exists():
        return rows
    existing = {row.get("method") for row in rows}
    failed_rows: list[dict[str, str]] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.match(r"^([A-Za-z0-9]+) failed with exit code ([0-9-]+)\.", line.strip())
        if not match:
            continue
        method_id, exit_code = match.groups()
        if method_id in existing:
            continue
        existing.add(method_id)
        failed_rows.append(
            {
                "method": method_id,
                "name": "failed",
                "iterations": "",
                "mean_psnr": "nan",
                "psnr_std": "nan",
                "inference_time_sec": "",
                "peak_gpu_memory_mb": "",
                "parameters": f"failed_exit_code={exit_code}; see baseline_final.log",
                "status": "failed",
            }
        )
    return [*rows, *failed_rows]


def method_family(method_id: str) -> str:
    match = re.match(r"^(B\d+)", str(method_id).upper())
    return match.group(1) if match else str(method_id)


def method_family_order(family: str) -> tuple[int, str]:
    match = re.match(r"^B(\d+)$", str(family).upper())
    if match:
        return int(match.group(1)), str(family)
    return 10_000, str(family)


def finite_psnr(row: dict[str, str]) -> float | None:
    try:
        value = float(row.get("mean_psnr", "nan"))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def select_best_variant_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        method_id = str(row.get("method", "")).upper()
        if not method_id or method_id == "B0":
            continue
        family = method_family(method_id)
        grouped.setdefault(family, []).append(row)

    selected: list[dict[str, str]] = []
    for family in sorted(grouped, key=method_family_order):
        candidates = grouped[family]
        finite_candidates = [(finite_psnr(row), row) for row in candidates if finite_psnr(row) is not None]
        if finite_candidates:
            _, best = max(finite_candidates, key=lambda item: item[0] if item[0] is not None else float("-inf"))
        else:
            best = candidates[0]
        selected_row = dict(best)
        selected_row["family"] = family
        selected_row["selected_from"] = ",".join(str(row.get("method", "")) for row in candidates)
        selected.append(selected_row)
    return selected


def selected_method_ids(rows: list[dict[str, str]]) -> list[str]:
    return [str(row.get("method")) for row in rows if row.get("method")]


def training_history_from_artifact(path: Path) -> tuple[list[dict[str, Any]], str]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        history = data.get("history", [])
        return history if isinstance(history, list) else [], path.as_posix()
    payload = torch.load(path, map_location="cpu")
    history: list[dict[str, Any]] = []
    if isinstance(payload, dict):
        metadata = payload.get("metadata")
        if isinstance(metadata, dict) and isinstance(metadata.get("history"), list):
            history = metadata["history"]
        elif isinstance(payload.get("history"), list):
            history = payload["history"]
        elif isinstance(payload.get("training_history"), list):
            history = payload["training_history"]
    return history, path.as_posix()


def training_timing_for_method(method_id: str) -> dict[str, str]:
    method_key = str(method_id).upper()
    artifact = TRAINING_TIMING_ARTIFACTS.get(method_key)
    if artifact is None:
        return {}
    if not artifact.exists():
        return {
            "training_epochs": "",
            "training_timed_epochs": "",
            "training_time_sec": "",
            "training_time_hours": "",
            "training_time_status": "missing_artifact",
            "training_time_source": artifact.as_posix(),
        }
    history, source = training_history_from_artifact(artifact)
    runtimes = [
        float(row["runtime_sec"])
        for row in history
        if isinstance(row, dict) and row.get("runtime_sec") is not None
    ]
    if runtimes:
        total_sec = float(sum(runtimes))
        return {
            "training_epochs": str(len(history)),
            "training_timed_epochs": str(len(runtimes)),
            "training_time_sec": f"{total_sec:.6f}",
            "training_time_hours": f"{total_sec / 3600.0:.6f}",
            "training_time_status": "ok",
            "training_time_source": source,
        }
    return {
        "training_epochs": str(len(history)) if history else "",
        "training_timed_epochs": "0" if history else "",
        "training_time_sec": "",
        "training_time_hours": "",
        "training_time_status": "history_exists_no_runtime_sec" if history else "no_history",
        "training_time_source": source,
    }


def add_training_timing(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    enriched = []
    for row in rows:
        updated = dict(row)
        updated.update(training_timing_for_method(str(row.get("method", ""))))
        enriched.append(updated)
    return enriched


def convergence_group(method_id: str) -> str:
    family = method_family(method_id)
    try:
        index = int(family[1:])
    except (ValueError, IndexError):
        return "traditional"
    if index in {8, 9, 10, 13}:
        return "unrolled"
    if index in {11, 12}:
        return "agent"
    return "traditional"


def psnr_label(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "PSNR=n/a"
    if not math.isfinite(number):
        return "PSNR=n/a"
    return f"PSNR={number:.2f} dB"


def inference_time_label(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.3f}"


def memory_label(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.1f}"


def training_time_label(row: dict[str, str]) -> str:
    value = row.get("training_time_hours")
    try:
        number = float(value) if value not in {None, ""} else float("nan")
    except (TypeError, ValueError):
        number = float("nan")
    if math.isfinite(number):
        return f"{number:.2f}"
    status = str(row.get("training_time_status") or "").strip()
    return status if status else "n/a"


def clean_method_label(row: dict[str, str]) -> str:
    name = str(row.get("name") or row.get("method") or "").strip()
    name = re.sub(r"^B\d+[A-Z]?\s*[:.-]?\s*", "", name, flags=re.IGNORECASE)
    name = re.sub(r"^(Null|Spectral|Bregman)\s+init\s*\+\s*", "", name, flags=re.IGNORECASE)
    name = re.sub(r"^Bregman[-\s]+initialized\s*\+\s*", "", name, flags=re.IGNORECASE)
    name = re.sub(r"^Bregman[-\s]+initialized\s+", "", name, flags=re.IGNORECASE)
    name = re.sub(r"\s+", " ", name).strip()
    if not name:
        return "Method"
    return name[:1].upper() + name[1:]


def svg_group_id(index: int, label: str) -> str:
    token = safe_token(label).replace(".", "_")
    return f"panel-{index:02d}-{token}"


def save_psnr_reports(rows: list[dict[str, str]], output_dir: Path, stem: str = "single_image_psnr") -> dict[str, str]:
    psnr_csv = output_dir / f"{stem}.csv"
    psnr_json = output_dir / f"{stem}.json"
    preferred = [
        "family",
        "method",
        "name",
        "iterations",
        "mean_psnr",
        "psnr_std",
        "inference_time_sec",
        "peak_gpu_memory_mb",
        "training_time_sec",
        "training_time_hours",
        "training_epochs",
        "training_timed_epochs",
        "training_time_status",
        "parameters",
        "status",
        "selected_from",
        "training_time_source",
    ]
    extra = sorted({key for row in rows for key in row.keys()} - set(preferred))
    fields = [field for field in preferred if any(field in row for row in rows)] + extra
    with psnr_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    psnr_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return {"csv": psnr_csv.as_posix(), "json": psnr_json.as_posix()}


def tensor_image_to_pil(image_tensor: torch.Tensor) -> Image.Image:
    image = image_tensor.detach().cpu().clamp(0.0, 1.0)
    array = (image.numpy() * 255.0).round().astype("uint8")
    return Image.fromarray(array, mode="L")


def save_measurement_y(payload: dict[str, Any], image_size: int, assets_dir: Path) -> dict[str, str] | None:
    if "y" not in payload:
        return None
    display = observation_display_image(payload["y"], image_size)
    image = tensor_image_to_pil(display).convert("RGB")
    png_path = assets_dir / "measurement_y.png"
    jpg_path = assets_dir / "measurement_y.jpg"
    svg_path = assets_dir / "measurement_y.svg"
    assets_dir.mkdir(parents=True, exist_ok=True)
    image.save(png_path)
    image.save(jpg_path, quality=95)
    write_embedded_svg(png_path, svg_path, title="Measurement y")
    return {"png": png_path.as_posix(), "jpg": jpg_path.as_posix(), "svg": svg_path.as_posix()}


def export_measurement_y(
    baseline_output_dir: Path,
    image_size: int,
    assets_dir: Path,
    selected_methods: list[str] | None = None,
) -> dict[str, str] | None:
    if selected_methods is None:
        method_ids = [path.name for path in sorted(path for path in baseline_output_dir.iterdir() if path.is_dir())]
    else:
        method_ids = selected_methods
    for method_id in method_ids:
        payload_path = baseline_output_dir / method_id / "reconstructions" / "sample_000000.pt"
        if not payload_path.exists():
            continue
        payload = torch.load(payload_path, map_location="cpu")
        exported = save_measurement_y(payload, image_size, assets_dir)
        if exported is not None:
            return exported
    return None


def export_reconstructions(
    baseline_output_dir: Path,
    image_size: int,
    assets_dir: Path,
    selected_methods: list[str] | None = None,
) -> list[dict[str, Any]]:
    recon_dir = assets_dir / "reconstructions"
    recon_dir.mkdir(parents=True, exist_ok=True)
    exported: list[dict[str, Any]] = []
    comparison_table = read_comparison_table(baseline_output_dir / "comparison_table.csv")
    psnr_by_method = {row["method"]: row.get("mean_psnr", "") for row in comparison_table}
    name_by_method = {row["method"]: row.get("name", "") for row in comparison_table}

    gt_written = False
    if selected_methods is None:
        method_ids = [path.name for path in sorted(path for path in baseline_output_dir.iterdir() if path.is_dir())]
    else:
        method_ids = selected_methods
    for method_id in method_ids:
        method_dir = baseline_output_dir / method_id
        payload_path = method_dir / "reconstructions" / "sample_000000.pt"
        if not payload_path.exists():
            continue
        payload = torch.load(payload_path, map_location="cpu")
        x_true = payload["x_true"]
        gt_gray = (torch.angle(x_true).reshape(image_size, image_size) + torch.pi) / (2.0 * torch.pi)
        if not gt_written:
            gt_png = recon_dir / "ground_truth.png"
            gt_jpg = recon_dir / "ground_truth.jpg"
            gt_svg = recon_dir / "ground_truth.svg"
            gt_image = tensor_image_to_pil(gt_gray).convert("RGB")
            gt_image.save(gt_png)
            gt_image.save(gt_jpg, quality=95)
            write_embedded_svg(gt_png, gt_svg, title="Ground truth")
            gt_written = True

        x_hat = payload["x_hat"]
        x_aligned = align_to_ground_truth(x_hat, x_true)
        display = branch_aligned_phase_display(x_aligned, x_true, gt_gray.reshape(1, -1), image_size)
        png_path = recon_dir / f"{method_id}.png"
        jpg_path = recon_dir / f"{method_id}.jpg"
        svg_path = recon_dir / f"{method_id}.svg"
        recon_image = tensor_image_to_pil(display).convert("RGB")
        recon_image.save(png_path)
        recon_image.save(jpg_path, quality=95)
        write_embedded_svg(png_path, svg_path, title=f"{method_id} reconstruction")
        exported.append(
            {
                "method": method_id,
                "name": name_by_method.get(method_id, ""),
                "psnr_db": psnr_by_method.get(method_id),
                "png": png_path.as_posix(),
                "jpg": jpg_path.as_posix(),
                "svg": svg_path.as_posix(),
            }
        )
    return exported


def convert_comparison_image(baseline_output_dir: Path, assets_dir: Path) -> dict[str, str] | None:
    comparison_png = baseline_output_dir / "comparison_sample_000000.png"
    if not comparison_png.exists():
        return None
    assets_dir.mkdir(parents=True, exist_ok=True)
    target_png = assets_dir / "comparison_reconstructions.png"
    target_jpg = assets_dir / "comparison_reconstructions.jpg"
    target_svg = assets_dir / "comparison_reconstructions.svg"
    shutil.copy2(comparison_png, target_png)
    Image.open(comparison_png).convert("RGB").save(target_jpg, quality=95)
    write_embedded_svg(target_png, target_svg, title="Baseline reconstruction comparison")
    return {"png": target_png.as_posix(), "jpg": target_jpg.as_posix(), "svg": target_svg.as_posix()}


def draw_centered_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], text: str, fill: tuple[int, int, int]) -> None:
    font = ImageFont.load_default()
    left, top, right, bottom = xy
    lines = text.splitlines()
    line_heights = []
    line_widths = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_widths.append(bbox[2] - bbox[0])
        line_heights.append(bbox[3] - bbox[1])
    total_height = sum(line_heights) + max(0, len(lines) - 1) * 4
    y = top + max(0, (bottom - top - total_height) // 2)
    for line, width, height in zip(lines, line_widths, line_heights):
        x = left + max(0, (right - left - width) // 2)
        draw.text((x, y), line, fill=fill, font=font)
        y += height + 4


def make_labeled_panel(image: Image.Image | None, title: str, subtitle: str, tile_size: int, header_h: int) -> Image.Image:
    panel = Image.new("RGB", (tile_size, tile_size + header_h), "white")
    draw = ImageDraw.Draw(panel)
    draw.rectangle((0, 0, tile_size - 1, tile_size + header_h - 1), outline=(190, 198, 208), width=1)
    draw_centered_text(draw, (6, 6, tile_size - 6, header_h - 6), f"{title}\n{subtitle}", fill=(31, 41, 51))
    if image is None:
        draw.rectangle((8, header_h + 8, tile_size - 9, tile_size + header_h - 9), fill=(245, 247, 250), outline=(210, 216, 224))
        draw_centered_text(draw, (8, header_h + 8, tile_size - 8, tile_size + header_h - 8), "No reconstruction", fill=(90, 101, 114))
        return panel

    image = ImageOps.fit(image.convert("RGB"), (tile_size, tile_size), method=Image.Resampling.BICUBIC)
    panel.paste(image, (0, header_h))
    return panel


def write_selected_comparison_svg(
    svg_path: Path,
    selected_rows: list[dict[str, str]],
    reconstructions: list[dict[str, Any]],
    columns: int,
    tile_size: int,
    header_h: int,
    gap: int,
) -> None:
    recon_dir = svg_path.parent / "reconstructions"
    gt_path = recon_dir / "ground_truth.png"
    if not gt_path.exists():
        gt_path = recon_dir / "ground_truth.jpg"
    recon_by_method = {str(item["method"]): item for item in reconstructions}
    panels: list[dict[str, Any]] = [{"title": "GT", "subtitle": "ground truth", "image": gt_path if gt_path.exists() else None}]
    for row in selected_rows:
        method_id = str(row.get("method", ""))
        recon_item = recon_by_method.get(method_id)
        image_path = None
        if recon_item is not None:
            png_value = recon_item.get("png")
            jpg_value = recon_item.get("jpg")
            if png_value and Path(png_value).exists():
                image_path = Path(png_value)
            elif jpg_value and Path(jpg_value).exists():
                image_path = Path(jpg_value)
        panels.append({"title": clean_method_label(row), "subtitle": psnr_label(row.get("mean_psnr")), "image": image_path})

    num_rows = math.ceil(len(panels) / columns)
    width = columns * tile_size + (columns - 1) * gap
    height = num_rows * (tile_size + header_h) + (num_rows - 1) * gap
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "  <title>Selected best baseline comparison</title>",
        '  <rect x="0" y="0" width="100%" height="100%" fill="white"/>',
    ]

    for index, panel in enumerate(panels):
        row = index // columns
        col = index % columns
        x = col * (tile_size + gap)
        y = row * (tile_size + header_h + gap)
        raw_title = str(panel["title"])
        title = html.escape(raw_title)
        subtitle = html.escape(str(panel["subtitle"]))
        parts.extend(
            [
                f'  <g id="{svg_group_id(index, raw_title)}">',
                f'    <rect x="{x}" y="{y}" width="{tile_size}" height="{tile_size + header_h}" '
                'fill="white" stroke="#bec6d0" stroke-width="1"/>',
                f'    <text x="{x + tile_size / 2:.1f}" y="{y + 15}" text-anchor="middle" '
                'font-family="Arial, Helvetica, sans-serif" font-size="12" fill="#1f2933">',
                f"      <tspan x=\"{x + tile_size / 2:.1f}\" dy=\"0\">{title}</tspan>",
                f"      <tspan x=\"{x + tile_size / 2:.1f}\" dy=\"16\">{subtitle}</tspan>",
                "    </text>",
            ]
        )
        image_path = panel["image"]
        if image_path is not None and Path(image_path).exists():
            parts.append(
                f'    <image x="{x}" y="{y + header_h}" width="{tile_size}" height="{tile_size}" '
                f'preserveAspectRatio="none" href="{image_data_uri(Path(image_path))}"/>'
            )
        else:
            parts.extend(
                [
                    f'    <rect x="{x + 8}" y="{y + header_h + 8}" width="{tile_size - 16}" height="{tile_size - 16}" '
                    'fill="#f5f7fa" stroke="#d2d8e0" stroke-width="1"/>',
                    f'    <text x="{x + tile_size / 2:.1f}" y="{y + header_h + tile_size / 2:.1f}" '
                    'text-anchor="middle" dominant-baseline="middle" font-family="Arial, Helvetica, sans-serif" '
                    'font-size="12" fill="#5a6572">No reconstruction</text>',
                ]
            )
        parts.append("  </g>")
    parts.append("</svg>\n")
    svg_path.write_text("\n".join(parts), encoding="utf-8")


def create_selected_comparison_image(
    assets_dir: Path,
    selected_rows: list[dict[str, str]],
    reconstructions: list[dict[str, Any]],
    columns: int = 7,
    tile_size: int = 256,
    header_h: int = 42,
) -> dict[str, str] | None:
    recon_dir = assets_dir / "reconstructions"
    gt_path = recon_dir / "ground_truth.png"
    if not gt_path.exists():
        gt_path = recon_dir / "ground_truth.jpg"
    if not gt_path.exists():
        return None

    recon_by_method = {str(item["method"]): item for item in reconstructions}
    panels: list[Image.Image] = [
        make_labeled_panel(Image.open(gt_path), "GT", "ground truth", tile_size, header_h)
    ]
    for row in selected_rows:
        method_id = str(row.get("method", ""))
        recon_item = recon_by_method.get(method_id)
        image_path = None
        if recon_item is not None:
            image_path = recon_item.get("png") or recon_item.get("jpg")
        image = Image.open(image_path) if image_path and Path(image_path).exists() else None
        panels.append(make_labeled_panel(image, clean_method_label(row), psnr_label(row.get("mean_psnr")), tile_size, header_h))

    rows = math.ceil(len(panels) / columns)
    gap = 10
    bg = (255, 255, 255)
    width = columns * tile_size + (columns - 1) * gap
    height = rows * (tile_size + header_h) + (rows - 1) * gap
    canvas = Image.new("RGB", (width, height), bg)
    for index, panel in enumerate(panels):
        row = index // columns
        col = index % columns
        canvas.paste(panel, (col * (tile_size + gap), row * (tile_size + header_h + gap)))

    assets_dir.mkdir(parents=True, exist_ok=True)
    png_path = assets_dir / "selected_best_comparison_7col.png"
    jpg_path = assets_dir / "selected_best_comparison_7col.jpg"
    svg_path = assets_dir / "selected_best_comparison_7col.svg"
    canvas.save(png_path)
    canvas.save(jpg_path, quality=95)
    write_selected_comparison_svg(svg_path, selected_rows, reconstructions, columns, tile_size, header_h, gap)
    return {"png": png_path.as_posix(), "jpg": jpg_path.as_posix(), "svg": svg_path.as_posix()}


def mean_float(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(sum(finite) / len(finite)) if finite else float("nan")


def aggregate_points(points: list[tuple[int, float]]) -> list[tuple[int, float]]:
    grouped: dict[int, list[float]] = {}
    for iteration, psnr in points:
        if math.isfinite(float(psnr)):
            grouped.setdefault(int(iteration), []).append(float(psnr))
    return [(iteration, mean_float(values)) for iteration, values in sorted(grouped.items()) if math.isfinite(mean_float(values))]


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def convergence_points_from_method(method_dir: Path, report: dict[str, Any]) -> tuple[list[tuple[int, float]], str]:
    rows = report.get("rows", [])
    points: list[tuple[int, float]] = []
    source = "final_only"

    init_values = []
    for row in rows:
        try:
            init_values.append(float(row["init_phase_psnr_db"]))
        except (KeyError, TypeError, ValueError):
            pass
    if init_values:
        points.append((0, mean_float(init_values)))

    report_logs = report.get("logs", [])
    if report_logs:
        for sample in report_logs:
            for item in sample.get("logs", []):
                try:
                    points.append((int(item["iteration"]), float(item["phase_psnr_db"])))
                except (KeyError, TypeError, ValueError):
                    continue
        if len(points) > (1 if init_values else 0):
            return aggregate_points(points), "iteration_logs"

    action_trace_path = method_dir / "action_trace.csv"
    if action_trace_path.exists():
        with action_trace_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if row.get("step") in {None, ""} or row.get("psnr") in {None, ""}:
                    continue
                try:
                    points.append((int(row["step"]) + 1, float(row["psnr"])))
                except (TypeError, ValueError):
                    continue
        if len(points) > (1 if init_values else 0):
            return aggregate_points(points), "action_trace"

    final_values = []
    final_iterations = []
    for row in rows:
        try:
            final_values.append(float(row["phase_psnr_db"]))
        except (KeyError, TypeError, ValueError):
            pass
        try:
            final_iterations.append(int(row.get("iterations", 0)))
        except (TypeError, ValueError):
            pass
    if final_values:
        final_iteration = max(final_iterations) if final_iterations else int(report.get("config", {}).get("max_iters", 0) or 0)
        points.append((final_iteration, mean_float(final_values)))

    return aggregate_points(points), source


def convergence_series(
    baseline_output_dir: Path,
    selected_rows: list[dict[str, str]],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {"unrolled": [], "traditional": [], "agent": []}
    for row in selected_rows:
        method_id = str(row.get("method", ""))
        if not method_id:
            continue
        method_dir = baseline_output_dir / method_id
        report = load_json(method_dir / "report.json")
        if report is None:
            continue
        points, source = convergence_points_from_method(method_dir, report)
        if not points:
            continue
        grouped.setdefault(convergence_group(method_id), []).append(
            {
                "method": method_id,
                "label": clean_method_label(row),
                "source": source,
                "points": points,
            }
        )
    return grouped


def color_for_index(index: int) -> str:
    colors = [
        "#2563eb",
        "#dc2626",
        "#16a34a",
        "#9333ea",
        "#ea580c",
        "#0891b2",
        "#be123c",
        "#4f46e5",
        "#65a30d",
        "#7c2d12",
        "#0f766e",
        "#a21caf",
    ]
    return colors[index % len(colors)]


def svg_polyline(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def write_convergence_csv(series: list[dict[str, Any]], csv_path: Path) -> None:
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "label", "iteration", "phase_psnr_db", "source"])
        writer.writeheader()
        for item in series:
            for iteration, psnr in item["points"]:
                writer.writerow(
                    {
                        "method": item["method"],
                        "label": item["label"],
                        "iteration": iteration,
                        "phase_psnr_db": psnr,
                        "source": item["source"],
                    }
                )


def write_convergence_svg(series: list[dict[str, Any]], svg_path: Path, title: str) -> None:
    width = 980
    height = 560
    left = 72
    right = 230
    top = 52
    bottom = 70
    plot_w = width - left - right
    plot_h = height - top - bottom
    all_points = [(iteration, psnr) for item in series for iteration, psnr in item["points"] if math.isfinite(psnr)]
    if not all_points:
        return
    x_max = max(1, max(iteration for iteration, _ in all_points))
    y_values = [psnr for _, psnr in all_points]
    y_min = math.floor(min(y_values) - 1.0)
    y_max = math.ceil(max(y_values) + 1.0)
    if y_min == y_max:
        y_min -= 1
        y_max += 1

    def sx(iteration: int | float) -> float:
        return left + (float(iteration) / x_max) * plot_w

    def sy(psnr: int | float) -> float:
        return top + (y_max - float(psnr)) / (y_max - y_min) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f"  <title>{html.escape(title)}</title>",
        '  <rect x="0" y="0" width="100%" height="100%" fill="white"/>',
        f'  <text x="{width / 2:.1f}" y="28" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" '
        f'font-size="18" font-weight="700" fill="#111827">{html.escape(title)}</text>',
    ]

    for tick in range(6):
        t = tick / 5
        y_value = y_min + t * (y_max - y_min)
        y = sy(y_value)
        parts.extend(
            [
                f'  <line x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}" stroke="#e5e7eb" stroke-width="1"/>',
                f'  <text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" font-family="Arial, Helvetica, sans-serif" '
                f'font-size="11" fill="#4b5563">{y_value:.1f}</text>',
            ]
        )

    for tick in range(6):
        x_value = round(tick / 5 * x_max)
        x = sx(x_value)
        parts.extend(
            [
                f'  <line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_h}" stroke="#f3f4f6" stroke-width="1"/>',
                f'  <text x="{x:.2f}" y="{top + plot_h + 22}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" '
                f'font-size="11" fill="#4b5563">{x_value}</text>',
            ]
        )

    parts.extend(
        [
            f'  <line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#111827" stroke-width="1.3"/>',
            f'  <line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#111827" stroke-width="1.3"/>',
            f'  <text x="{left + plot_w / 2:.1f}" y="{height - 18}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" '
            'font-size="13" fill="#111827">Iteration</text>',
            f'  <text x="18" y="{top + plot_h / 2:.1f}" text-anchor="middle" transform="rotate(-90 18 {top + plot_h / 2:.1f})" '
            'font-family="Arial, Helvetica, sans-serif" font-size="13" fill="#111827">Phase PSNR (dB)</text>',
        ]
    )

    for index, item in enumerate(series):
        color = color_for_index(index)
        scaled = [(sx(iteration), sy(psnr)) for iteration, psnr in item["points"] if math.isfinite(psnr)]
        if len(scaled) == 1:
            x, y = scaled[0]
            parts.append(f'  <circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{color}"/>')
        else:
            dash = ' stroke-dasharray="6 4"' if item["source"] == "final_only" else ""
            parts.append(
                f'  <polyline fill="none" stroke="{color}" stroke-width="2.1"{dash} '
                f'points="{svg_polyline(scaled)}"/>'
            )
            for x, y in scaled:
                parts.append(f'  <circle cx="{x:.2f}" cy="{y:.2f}" r="2.6" fill="{color}" stroke="white" stroke-width="0.8"/>')

        legend_y = top + 20 + index * 24
        legend_x = left + plot_w + 28
        parts.extend(
            [
                f'  <line x1="{legend_x}" y1="{legend_y}" x2="{legend_x + 24}" y2="{legend_y}" stroke="{color}" stroke-width="2.3"/>',
                f'  <text x="{legend_x + 32}" y="{legend_y + 4}" font-family="Arial, Helvetica, sans-serif" '
                f'font-size="12" fill="#111827">{html.escape(str(item["label"]))}</text>',
            ]
        )

    parts.append("</svg>\n")
    svg_path.write_text("\n".join(parts), encoding="utf-8")


def save_convergence_svgs(
    baseline_output_dir: Path,
    selected_rows: list[dict[str, str]],
    assets_dir: Path,
) -> dict[str, dict[str, str]]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    grouped = convergence_series(baseline_output_dir, selected_rows)
    titles = {
        "unrolled": "Unrolled Methods Convergence",
        "traditional": "Traditional Methods Convergence",
        "agent": "Agent Methods Convergence",
    }
    outputs: dict[str, dict[str, str]] = {}
    for group_name, series in grouped.items():
        if not series:
            continue
        svg_path = assets_dir / f"convergence_{group_name}.svg"
        csv_path = assets_dir / f"convergence_{group_name}.csv"
        write_convergence_svg(series, svg_path, titles.get(group_name, f"{group_name.title()} Convergence"))
        write_convergence_csv(series, csv_path)
        outputs[group_name] = {"svg": svg_path.as_posix(), "csv": csv_path.as_posix()}
    return outputs


def write_html_report(
    run_dir: Path,
    adjusted: dict[str, str],
    measurement: dict[str, str] | None,
    psnr_rows: list[dict[str, str]],
    comparison: dict[str, str] | None,
    reconstructions: list[dict[str, Any]],
    convergence: dict[str, dict[str, str]] | None = None,
) -> Path:
    rows_html = "\n".join(
        f"<tr><td>{row.get('method')}</td><td>{row.get('name')}</td><td>{row.get('iterations')}</td>"
        f"<td>{float(row.get('mean_psnr', 'nan')):.2f}</td>"
        f"<td>{inference_time_label(row.get('inference_time_sec'))}</td>"
        f"<td>{memory_label(row.get('peak_gpu_memory_mb'))}</td>"
        f"<td>{training_time_label(row)}</td></tr>"
        for row in psnr_rows
    )
    comparison_html = ""
    if comparison is not None:
        comparison_rel = Path(comparison["jpg"]).relative_to(run_dir).as_posix()
        comparison_html = f'<h2>Comparison</h2><img src="{comparison_rel}" alt="comparison" />'
    measurement_html = ""
    if measurement is not None:
        measurement_rel = Path(measurement["png"]).relative_to(run_dir).as_posix()
        measurement_html = f'<h2>Measurement y</h2><img src="{measurement_rel}" alt="measurement y" />'
    convergence_html = ""
    if convergence:
        items = []
        for group_name in ["unrolled", "traditional", "agent"]:
            item = convergence.get(group_name)
            if not item:
                continue
            svg_rel = Path(item["svg"]).relative_to(run_dir).as_posix()
            items.append(f'<h3>{group_name.title()}</h3><img src="{svg_rel}" alt="{group_name} convergence" />')
        if items:
            convergence_html = "<h2>Convergence</h2>" + "\n".join(items)
    recon_html = "\n".join(
        f'<figure><img src="{Path(item["jpg"]).relative_to(run_dir).as_posix()}" alt="{item["method"]}" />'
        f'<figcaption>{item["method"]} PSNR={item.get("psnr_db")} dB</figcaption></figure>'
        for item in reconstructions
    )
    adjusted_rel = Path(adjusted["jpg"]).relative_to(run_dir).as_posix()
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Single Image Baseline Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #1f2933; }}
    img {{ max-width: 100%; height: auto; border: 1px solid #d9e2ec; }}
    table {{ border-collapse: collapse; margin: 16px 0; }}
    th, td {{ border: 1px solid #bcccdc; padding: 6px 10px; text-align: left; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; }}
    figure {{ margin: 0; }}
    figcaption {{ font-size: 13px; margin-top: 4px; }}
  </style>
</head>
<body>
  <h1>Single Image Baseline Report</h1>
  <h2>Adjusted Input</h2>
  <img src="{adjusted_rel}" alt="adjusted input" />
  {measurement_html}
  <h2>PSNR</h2>
  <table>
    <tr><th>Method</th><th>Name</th><th>Iterations</th><th>PSNR (dB)</th><th>Inference time (s)</th><th>Peak GPU memory (MB)</th><th>Training time (h)</th></tr>
    {rows_html}
  </table>
  {comparison_html}
  {convergence_html}
  <h2>Reconstructions</h2>
  <div class="grid">{recon_html}</div>
</body>
</html>
"""
    report_path = run_dir / "single_image_report.html"
    report_path.write_text(html, encoding="utf-8")
    return report_path


def main() -> None:
    args = build_parser().parse_args()
    image_path = args.image.expanduser().resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    stem = safe_token(image_path.stem)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = (args.output_root / f"{stem}_{timestamp}").resolve()
    dataset_dir = run_dir / "dataset"
    assets_dir = run_dir / "assets"
    baseline_save_root = run_dir / "baseline_final"
    run_dir.mkdir(parents=True, exist_ok=True)

    adjusted_image = prepare_image(image_path, int(args.image_size), args.resize_mode)
    adjusted_exports = save_adjusted_input(adjusted_image, dataset_dir, assets_dir, stem)
    baseline_log = run_dir / "baseline_final.log"
    baseline_output_dir = run_baseline_final(args, dataset_dir, baseline_save_root, baseline_log)

    all_psnr_rows = add_training_timing(
        add_failed_method_rows(read_comparison_table(baseline_output_dir / "comparison_table.csv"), baseline_log)
    )
    if args.best_variants:
        psnr_rows = select_best_variant_rows(all_psnr_rows)
        all_psnr_exports = save_psnr_reports(all_psnr_rows, run_dir, stem="single_image_all_methods_psnr")
    else:
        psnr_rows = all_psnr_rows
        all_psnr_exports = None
    psnr_exports = save_psnr_reports(psnr_rows, run_dir)

    selected_methods = selected_method_ids(psnr_rows) if args.best_variants else None
    measurement_exports = export_measurement_y(baseline_output_dir, int(args.image_size), assets_dir, selected_methods=selected_methods)
    recon_exports = export_reconstructions(baseline_output_dir, int(args.image_size), assets_dir, selected_methods=selected_methods)
    if args.best_variants:
        comparison_exports = create_selected_comparison_image(assets_dir, psnr_rows, recon_exports, columns=7)
    else:
        comparison_exports = convert_comparison_image(baseline_output_dir, assets_dir)
    convergence_exports = save_convergence_svgs(baseline_output_dir, psnr_rows, assets_dir)
    html_report = write_html_report(
        run_dir,
        adjusted_exports,
        measurement_exports,
        psnr_rows,
        comparison_exports,
        recon_exports,
        convergence_exports,
    )

    manifest = {
        "input_image": image_path.as_posix(),
        "run_dir": run_dir.as_posix(),
        "dataset_dir": dataset_dir.as_posix(),
        "baseline_output_dir": baseline_output_dir.as_posix(),
        "baseline_log": baseline_log.as_posix(),
        "adjusted_input": adjusted_exports,
        "measurement_y": measurement_exports,
        "psnr": psnr_exports,
        "all_methods_psnr": all_psnr_exports,
        "best_variants": bool(args.best_variants),
        "selected_methods": selected_methods,
        "comparison": comparison_exports,
        "convergence": convergence_exports,
        "reconstructions": recon_exports,
        "html_report": html_report.as_posix(),
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nSingle-image run complete")
    print(f"Run directory: {run_dir}")
    print(f"PSNR CSV: {psnr_exports['csv']}")
    if comparison_exports is not None:
        print(f"Comparison JPG: {comparison_exports['jpg']}")
        print(f"Comparison SVG: {comparison_exports['svg']}")
    if measurement_exports is not None:
        print(f"Measurement y PNG: {measurement_exports['png']}")
        print(f"Measurement y SVG: {measurement_exports['svg']}")
    if convergence_exports:
        for group_name, item in convergence_exports.items():
            print(f"Convergence {group_name} SVG: {item['svg']}")
    print(f"HTML report: {html_report}")


if __name__ == "__main__":
    main()
