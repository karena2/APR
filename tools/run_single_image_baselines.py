from __future__ import annotations

import argparse
import base64
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from baselines.common import branch_aligned_phase_display  # noqa: E402
from utils.metrics import align_to_ground_truth  # noqa: E402

DEFAULT_IMAGE_PATH = ROOT_DIR / "data" / "nala.jpeg"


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
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--convergence-plot", action="store_true")
    return parser


def safe_token(value: str) -> str:
    token = "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in str(value).strip())
    token = token.strip("._-")
    return token or "image"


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
    title_node = f"<title>{title}</title>" if title else ""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{image.width}" height="{image.height}" '
        f'viewBox="0 0 {image.width} {image.height}">\n'
        f"  {title_node}\n"
        f'  <image width="{image.width}" height="{image.height}" href="data:{mime};base64,{payload}"/>\n'
        "</svg>\n"
    )
    svg_path.write_text(svg, encoding="utf-8")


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
    write_embedded_svg(jpg_path, svg_path, title="Adjusted input image")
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
        args.methods,
        "--max-iters",
        str(args.max_iters),
        "--agent-max-iters",
        str(args.agent_max_iters),
        "--plot-sample-offset",
        "0",
    ]
    if args.continue_on_error:
        command.append("--continue-on-error")
    if not args.convergence_plot:
        command.append("--no-convergence-plot")

    print("[single image] running Baseline_final.py", flush=True)
    print("[single image] " + " ".join(command), flush=True)
    save_root.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=ROOT_DIR,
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


def save_psnr_reports(rows: list[dict[str, str]], output_dir: Path) -> dict[str, str]:
    psnr_csv = output_dir / "single_image_psnr.csv"
    psnr_json = output_dir / "single_image_psnr.json"
    fields = ["method", "name", "iterations", "mean_psnr", "psnr_std", "parameters"]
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


def export_reconstructions(baseline_output_dir: Path, image_size: int, assets_dir: Path) -> list[dict[str, Any]]:
    recon_dir = assets_dir / "reconstructions"
    recon_dir.mkdir(parents=True, exist_ok=True)
    exported: list[dict[str, Any]] = []
    comparison_table = read_comparison_table(baseline_output_dir / "comparison_table.csv")
    psnr_by_method = {row["method"]: row.get("mean_psnr", "") for row in comparison_table}

    gt_written = False
    for method_dir in sorted(path for path in baseline_output_dir.iterdir() if path.is_dir()):
        method_id = method_dir.name
        payload_path = method_dir / "reconstructions" / "sample_000000.pt"
        if not payload_path.exists():
            continue
        payload = torch.load(payload_path, map_location="cpu")
        x_true = payload["x_true"]
        gt_gray = (torch.angle(x_true).reshape(image_size, image_size) + torch.pi) / (2.0 * torch.pi)
        if not gt_written:
            gt_jpg = recon_dir / "ground_truth.jpg"
            gt_svg = recon_dir / "ground_truth.svg"
            tensor_image_to_pil(gt_gray).convert("RGB").save(gt_jpg, quality=95)
            write_embedded_svg(gt_jpg, gt_svg, title="Ground truth")
            gt_written = True

        x_hat = payload["x_hat"]
        x_aligned = align_to_ground_truth(x_hat, x_true)
        display = branch_aligned_phase_display(x_aligned, x_true, gt_gray.reshape(1, -1), image_size)
        jpg_path = recon_dir / f"{method_id}.jpg"
        svg_path = recon_dir / f"{method_id}.svg"
        tensor_image_to_pil(display).convert("RGB").save(jpg_path, quality=95)
        write_embedded_svg(jpg_path, svg_path, title=f"{method_id} reconstruction")
        exported.append(
            {
                "method": method_id,
                "psnr_db": psnr_by_method.get(method_id),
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
    write_embedded_svg(target_jpg, target_svg, title="Baseline reconstruction comparison")
    return {"png": target_png.as_posix(), "jpg": target_jpg.as_posix(), "svg": target_svg.as_posix()}


def write_html_report(
    run_dir: Path,
    adjusted: dict[str, str],
    psnr_rows: list[dict[str, str]],
    comparison: dict[str, str] | None,
    reconstructions: list[dict[str, Any]],
) -> Path:
    rows_html = "\n".join(
        f"<tr><td>{row.get('method')}</td><td>{row.get('name')}</td><td>{row.get('iterations')}</td>"
        f"<td>{float(row.get('mean_psnr', 'nan')):.2f}</td></tr>"
        for row in psnr_rows
    )
    comparison_html = ""
    if comparison is not None:
        comparison_rel = Path(comparison["jpg"]).relative_to(run_dir).as_posix()
        comparison_html = f'<h2>Comparison</h2><img src="{comparison_rel}" alt="comparison" />'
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
  <h2>PSNR</h2>
  <table>
    <tr><th>Method</th><th>Name</th><th>Iterations</th><th>PSNR (dB)</th></tr>
    {rows_html}
  </table>
  {comparison_html}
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

    psnr_rows = read_comparison_table(baseline_output_dir / "comparison_table.csv")
    psnr_exports = save_psnr_reports(psnr_rows, run_dir)
    recon_exports = export_reconstructions(baseline_output_dir, int(args.image_size), assets_dir)
    comparison_exports = convert_comparison_image(baseline_output_dir, assets_dir)
    html_report = write_html_report(run_dir, adjusted_exports, psnr_rows, comparison_exports, recon_exports)

    manifest = {
        "input_image": image_path.as_posix(),
        "run_dir": run_dir.as_posix(),
        "dataset_dir": dataset_dir.as_posix(),
        "baseline_output_dir": baseline_output_dir.as_posix(),
        "baseline_log": baseline_log.as_posix(),
        "adjusted_input": adjusted_exports,
        "psnr": psnr_exports,
        "comparison": comparison_exports,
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
    print(f"HTML report: {html_report}")


if __name__ == "__main__":
    main()
