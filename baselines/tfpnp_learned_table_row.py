"""Write the "TFPnP, learned actor" row of the main comparison table from the B14.A reports.

    python baselines/tfpnp_learned_table_row.py            # print the row
    python baselines/tfpnp_learned_table_row.py --write    # insert or update it in the paper and redo the markers

The best and second-best markers of every column are recomputed from the means printed in the table. A column
whose report does not exist yet is written as "--". The script can be run again after a new report appears.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "submission" / "T_PAMI___Agent_Phase_Retrieval" / "sections" / "06_experiments.tex"
FINAL = ROOT / "runs" / "baselines" / "Baseline_final"
RUNS = ROOT / "runs" / "baselines"
LABEL = r"TFPnP, learned actor$^{\ddagger}$~\cite{wei2021tfpnp}"
ANCHOR = r"TFPnP proximal~\cite{wei2021tfpnp}"

# Columns of the table, in order. The first existing report of each list is used.
COLUMNS = [
    ("L=1, 30 dB", [RUNS / "B14A_tfpnp_learned" / "report.json"]),
    ("L=1, 25 dB", [FINAL / "ffhq256_uniform_phase_snapshots1_snr25dB" / "B14A" / "report.json"]),
    ("L=1, binary", [FINAL / "ffhq256_binary_j_snapshots1_snr30dB" / "B14A" / "report.json"]),
    ("L=1, Gaussian", [FINAL / "ffhq256_gaussian_snapshots1_snr30dB" / "B14A" / "report.json"]),
    ("L=2, 30 dB", [RUNS / "B14A_tfpnp_learned_L2" / "report.json"]),
    ("L=4, 30 dB", [RUNS / "B14A_tfpnp_learned_L4" / "report.json"]),
    ("L=1, BSDS500", [FINAL / "BSDS500_uniform_phase_snapshots1_snr30dB_run02" / "B14A" / "report.json"]),
]
CELL = re.compile(r"\\\(\s*([-\d.]+)\s*\\pm\s*([-\d.]+)\s*\\\)|\\(?:best|second)\{\s*([-\d.]+)\s*\\pm\s*([-\d.]+)\s*\}")


def summaries():
    out = []
    for name, paths in COLUMNS:
        path = next((p for p in paths if p.exists()), None)
        if path is None:
            out.append((name, None))
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
        assert int(summary["num_samples"]) == 500, (name, summary["num_samples"])
        out.append((name, (float(summary["phase_psnr_db_mean"]), float(summary["phase_psnr_db_std"]))))
    return out


def parse(cell: str):
    match = CELL.fullmatch(cell.strip())
    if match is None:
        return None
    mean, std = (match.group(1), match.group(2)) if match.group(1) is not None else (match.group(3), match.group(4))
    return mean, std


def rewrite(text: str, values) -> str:
    lines = text.split("\n")
    start = next(i for i, line in enumerate(lines) if r"\label{tab:full-comparison}" in line)
    end = next(i for i in range(start, len(lines)) if r"\bottomrule" in lines[i])
    new_cells = [r"\(%.2f \pm %.2f\)" % value if value is not None else "--" for _, value in values]
    new_row = LABEL + " & " + " & ".join(new_cells) + r" \\"
    body = [i for i in range(start, end) if lines[i].rstrip().endswith(r"\\") and r"\pm" in lines[i]]
    existing = [i for i in body if lines[i].startswith(LABEL)]
    if existing:
        lines[existing[0]] = new_row
    else:
        anchor = next(i for i in body if lines[i].startswith(ANCHOR))
        lines.insert(anchor + 1, new_row)
        end += 1
        body = [i for i in range(start, end) if lines[i].rstrip().endswith(r"\\") and r"\pm" in lines[i]]
    # Recompute the markers column by column.
    rows = {i: [cell.strip() for cell in lines[i].rstrip()[:-2].split("&")] for i in body}
    for column in range(1, len(COLUMNS) + 1):
        entries = [(float(parse(cells[column])[0]), i) for i, cells in rows.items() if parse(cells[column]) is not None]
        ranked = sorted(entries, reverse=True)
        best, second = ranked[0][1], ranked[1][1]
        assert ranked[0][0] > ranked[1][0] > ranked[2][0], ("tie", column, ranked[:3])
        for _, i in entries:
            mean, std = parse(rows[i][column])
            inner = f"{mean} \\pm {std}"
            rows[i][column] = (r"\best{%s}" if i == best else r"\second{%s}" if i == second else r"\(%s\)") % inner
    for i, cells in rows.items():
        lines[i] = " & ".join(cells) + r" \\"
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    values = summaries()
    for name, value in values:
        print(f"{name:14s}", "%.2f +- %.2f" % value if value is not None else "no report yet")
    if args.write:
        raw = TABLE.read_bytes().decode("utf-8")
        newline = "\r\n" if "\r\n" in raw else "\n"  # keep the line endings of the file
        text = rewrite(raw.replace("\r\n", "\n"), values)
        TABLE.write_bytes(text.replace("\n", newline).encode("utf-8"))
        print("updated", TABLE)


if __name__ == "__main__":
    main()
