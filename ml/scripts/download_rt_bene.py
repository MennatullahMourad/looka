"""Download RT-BENE from Zenodo (record 3685316) into ml/data/raw/rt_bene/.

- Gets the file list (name, size, md5) from the Zenodo API.
- Skips a file that already exists with the right size and md5.
- Verifies size and md5 after each download; a bad file is deleted.
- Writes MANIFEST.csv (name, size, md5, sha256) next to the data.

Licence: CC BY-NC-SA 4.0. Data stays local (ml/data/ is gitignored).

Usage:  python ml/scripts/download_rt_bene.py [--out DIR]
"""
import argparse
import csv
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

RECORD_URL = "https://zenodo.org/api/records/3685316"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "rt_bene"
CHUNK = 1 << 20  # 1 MB


def file_hashes(path):
    md5, sha256 = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            md5.update(block)
            sha256.update(block)
    return md5.hexdigest(), sha256.hexdigest()


def is_valid(path, size, md5):
    if not path.exists() or path.stat().st_size != size:
        return False, None
    got_md5, got_sha = file_hashes(path)
    return got_md5 == md5, got_sha


def download(url, dest, size):
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
        done = 0
        for block in iter(lambda: resp.read(CHUNK), b""):
            out.write(block)
            done += len(block)
            print(f"\r  {dest.name}: {done / 1e6:.1f}/{size / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(RECORD_URL) as resp:
        record = json.load(resp)
    files = sorted(record["files"], key=lambda f: f["key"])
    total = sum(f["size"] for f in files)
    print(f"{len(files)} files, {total / 1e6:.1f} MB -> {args.out}")

    manifest, failed = [], []
    for f in files:
        name, size = f["key"], f["size"]
        md5 = f["checksum"].split(":", 1)[1]
        dest = args.out / name

        ok, sha = is_valid(dest, size, md5)
        if ok:
            print(f"  skip {name} (already valid)")
        else:
            download(f["links"]["self"], dest, size)
            ok, sha = is_valid(dest, size, md5)
            if not ok:
                print(f"  FAILED check: {name} (size or md5 mismatch) - deleted")
                dest.unlink(missing_ok=True)
                failed.append(name)
                continue
        manifest.append({"name": name, "size": size, "md5": md5, "sha256": sha})

    with open(args.out / "MANIFEST.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["name", "size", "md5", "sha256"])
        writer.writeheader()
        writer.writerows(manifest)

    print(f"OK: {len(manifest)}/{len(files)} files verified. Manifest: {args.out / 'MANIFEST.csv'}")
    if failed:
        print("Failed:", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
