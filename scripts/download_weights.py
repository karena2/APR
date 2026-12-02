"""Download, verify and install the trained weights of the paper.

The archive holds the checkpoints at the paths where the scripts look for them (runs/baselines/<method>/ and
ablations/weights/<experiment>/), so it is extracted at the repository root. Every file is checked against the
SHA-256 values of weights_manifest.json.

    python scripts/download_weights.py                      # download from the default address, verify, install
    python scripts/download_weights.py --url URL            # another address of the same archive
    python scripts/download_weights.py --archive FILE.zip   # install a copy that is already on disk
    python scripts/download_weights.py --check              # only verify the installed files

Existing files with other contents are kept unless --force is given (training a method writes its checkpoint to
the same folder as the released one).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "weights_manifest.json"
DEFAULT_URL = "https://github.com/karena2/APR/releases/download/weights-v1/apr_weights_v1.zip"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(manifest: dict) -> int:
    bad = 0
    for item in manifest["files"]:
        path = ROOT / item["path"]
        if not path.is_file():
            state = "missing"
        elif sha256(path) != item["sha256"]:
            state = "DIFFERENT (retrained or modified)"
        else:
            state = "ok"
        bad += state != "ok"
        print(f"{state:34s} {item['path']}")
    return bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--archive", type=Path, default=None, help="local copy of the archive")
    parser.add_argument("--check", action="store_true", help="verify the installed files and exit")
    parser.add_argument("--force", action="store_true", help="overwrite existing files that differ")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    if args.check:
        sys.exit(1 if check(manifest) else 0)

    archive = args.archive
    if archive is None:
        archive = ROOT / manifest["archive"]
        if not archive.is_file():
            print(f"downloading {args.url}")
            urllib.request.urlretrieve(args.url, archive)
    if sha256(archive) != manifest["archive_sha256"]:
        sys.exit(f"{archive}: SHA-256 does not match weights_manifest.json; the file is incomplete or not this release.")

    expected = {item["path"]: item for item in manifest["files"]}
    with zipfile.ZipFile(archive) as bundle:
        names = [name for name in bundle.namelist() if not name.endswith("/")]
        unknown = sorted(set(names) - set(expected))
        if unknown:
            sys.exit(f"the archive holds files that the manifest does not list: {unknown}")
        for name in names:
            target = ROOT / name
            if target.is_file() and sha256(target) != expected[name]["sha256"] and not args.force:
                print(f"kept (differs; use --force to replace)  {name}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bundle.read(name))
    bad = check(manifest)
    print("all files installed and verified" if not bad else f"{bad} file(s) are not the released ones")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
