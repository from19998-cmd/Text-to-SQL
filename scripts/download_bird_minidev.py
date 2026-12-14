"""Download BIRD Mini-Dev (2025-07-04 classic release) annotations, schemas, SQLite DBs, and build frozen splits.

Usage:
  python scripts/download_bird_minidev.py --dbs debit_card_specializing,california_schools,student_club,financial
  python scripts/download_bird_minidev.py --all
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download, hf_hub_url

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sql_disambig.dataset import build_frozen_splits  # noqa: E402


class HTTPRangeFile(io.RawIOBase):
    """Seekable HTTP Range reader to stream individual `.sqlite` files out of a remote ZIP."""

    def __init__(self, url: str) -> None:
        with requests.get(url, stream=True, timeout=30) as s:
            self.url = s.url
            self.size = int(s.headers["Content-Length"])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b: bytearray | memoryview) -> int:
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        resp = requests.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=180)
        data = resp.content
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Download all 11 BIRD Mini-Dev SQLite databases")
    parser.add_argument(
        "--dbs",
        default="debit_card_specializing,california_schools,student_club,financial",
        help="Comma-separated database IDs to download when --all is not set",
    )
    parser.add_argument("--build-splits", action="store_true", default=True)
    args = parser.parse_args()

    data_dir = PROJECT_ROOT / "data"
    raw_dir = data_dir / "raw"
    db_dir = data_dir / "databases"
    splits_dir = data_dir / "splits"
    for d in (raw_dir, db_dir, splits_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("1. Downloading BIRD Mini-Dev (2025-07-04) questions and SQLite schemas...")
    q_file = hf_hub_download(
        "birdsql/bird_mini_dev",
        "archive/bird_mini_dev_2025-07-04/data/mini_dev_sqlite-00000-of-00001.json",
        repo_type="dataset",
    )
    s_file = hf_hub_download(
        "birdsql/bird_mini_dev",
        "baseline_inference/schemas/sqlite.json",
        repo_type="dataset",
    )
    (raw_dir / "mini_dev_2025_sqlite.json").write_bytes(Path(q_file).read_bytes())
    (raw_dir / "schemas_sqlite.json").write_bytes(Path(s_file).read_bytes())

    print("2. Streaming SQLite databases from Hugging Face...")
    zip_url = hf_hub_url("egtimer/bird-minidev-databases", "minidev.zip", repo_type="dataset")
    buffered = io.BufferedReader(HTTPRangeFile(zip_url), buffer_size=65536)
    wanted = None if args.all else {x.strip() for x in args.dbs.split(",") if x.strip()}

    with zipfile.ZipFile(buffered) as zf:
        sqlite_entries = [
            info for info in zf.infolist()
            if info.filename.endswith(".sqlite") and "__MACOSX" not in info.filename
        ]
        for info in sqlite_entries:
            stem = Path(info.filename).stem
            if wanted is not None and stem not in wanted:
                continue
            out_path = db_dir / f"{stem}.sqlite"
            if out_path.exists() and out_path.stat().st_size == info.file_size:
                print(f"  [Skip] {stem}.sqlite already exists ({info.file_size / 1e6:.2f} MB)")
                continue
            print(f"  [Fetch] {stem}.sqlite ({info.file_size / 1e6:.2f} MB)...")
            out_path.write_bytes(zf.read(info))

    if args.build_splits:
        print("3. Validating Gold SQLs on available databases and generating frozen Dev/Test splits...")
        questions = json.loads((raw_dir / "mini_dev_2025_sqlite.json").read_text(encoding="utf-8"))
        splits = build_frozen_splits(questions, data_dir=data_dir, dev_size=30, test_size=240, seed=2026)
        (splits_dir / "dev_set.json").write_text(
            json.dumps(splits["dev"], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (splits_dir / "test_set.json").write_text(
            json.dumps(splits["test"], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Saved frozen splits: dev={len(splits['dev'])} questions, test={len(splits['test'])} questions.")


if __name__ == "__main__":
    main()
