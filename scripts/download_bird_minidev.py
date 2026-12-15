"""Download BIRD Mini-Dev (2025-07-04 classic release) annotations, schemas, SQLite DBs, and build frozen splits.

Usage:
  python scripts/download_bird_minidev.py --dbs debit_card_specializing,california_schools,student_club,financial
  python scripts/download_bird_minidev.py --all
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import time
import zlib
import zipfile
from collections import Counter
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download, hf_hub_url

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sql_disambig.dataset import build_frozen_splits  # noqa: E402


class HTTPRangeFile(io.RawIOBase):
    """Seekable HTTP Range reader to stream individual `.sqlite` files out of a remote ZIP."""

    def __init__(self, url: str) -> None:
        self.session = requests.Session()
        with self.session.get(url, stream=True, timeout=60) as s:
            s.raise_for_status()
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
        expected = f"bytes {self.pos}-{end}/{self.size}"
        for attempt in range(4):
            try:
                headers = {"Range": f"bytes={self.pos}-{end}", "Accept-Encoding": "identity"}
                with self.session.get(self.url, headers=headers, timeout=180, stream=True) as resp:
                    resp.raise_for_status()
                    if resp.status_code != 206 or resp.headers.get("Content-Range") != expected:
                        raise IOError(f"Expected {expected}, got {resp.headers.get('Content-Range')}")
                    data = resp.content
                    if len(data) != end - self.pos + 1:
                        raise IOError("Incomplete ZIP range")
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)

    def close(self) -> None:
        self.session.close()
        super().close()


def matches_entry(path: Path, info: zipfile.ZipInfo) -> bool:
    if not path.is_file() or path.stat().st_size != info.file_size:
        return False
    crc = 0
    with path.open("rb") as src:
        while block := src.read(1024 * 1024):
            crc = zlib.crc32(block, crc)
    return crc == info.CRC


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Download all 11 BIRD Mini-Dev SQLite databases")
    parser.add_argument(
        "--dbs",
        default="debit_card_specializing,california_schools,student_club,financial",
        help="Comma-separated database IDs to download when --all is not set",
    )
    parser.add_argument("--build-splits", action="store_true", help="Require all databases for splitting")
    args = parser.parse_args()

    data_dir = PROJECT_ROOT / "data"
    raw_dir = data_dir / "raw"
    db_dir = data_dir / "databases"
    splits_dir = data_dir / "splits"
    for d in (raw_dir, db_dir, splits_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("1. Downloading BIRD Mini-Dev (2025-07-04) questions and SQLite schemas...")
    for name, remote in {
        "mini_dev_2025_sqlite.json": "archive/bird_mini_dev_2025-07-04/data/mini_dev_sqlite-00000-of-00001.json",
        "schemas_sqlite.json": "baseline_inference/schemas/sqlite.json",
    }.items():
        if not (raw_dir / name).is_file():
            cached = hf_hub_download("birdsql/bird_mini_dev", remote, repo_type="dataset")
            shutil.copyfile(cached, raw_dir / name)

    print("2. Streaming SQLite databases from Hugging Face...")
    zip_url = hf_hub_url("egtimer/bird-minidev-databases", "minidev.zip", repo_type="dataset")
    buffered = io.BufferedReader(HTTPRangeFile(zip_url), buffer_size=8 * 1024 * 1024)
    wanted = None if args.all else {x.strip() for x in args.dbs.split(",") if x.strip()}

    with buffered, zipfile.ZipFile(buffered) as zf:
        sqlite_entries = [
            info for info in zf.infolist()
            if info.filename.endswith(".sqlite") and "__MACOSX" not in info.filename
        ]
        for info in sqlite_entries:
            stem = Path(info.filename).stem
            if wanted is not None and stem not in wanted:
                continue
            out_path = db_dir / f"{stem}.sqlite"
            if matches_entry(out_path, info):
                print(f"  [Skip] {stem}.sqlite already exists ({info.file_size / 1e6:.2f} MB)")
                continue
            print(f"  [Fetch] {stem}.sqlite ({info.file_size / 1e6:.2f} MB)...")
            temp = out_path.with_suffix(".sqlite.part")
            try:
                with zf.open(info) as src, temp.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                if temp.stat().st_size != info.file_size:
                    raise IOError(f"Incomplete database: {stem}")
                temp.replace(out_path)
            finally:
                temp.unlink(missing_ok=True)

    questions = json.loads((raw_dir / "mini_dev_2025_sqlite.json").read_text(encoding="utf-8"))
    dbs = sorted({q["db_id"] for q in questions})
    missing = [db for db in dbs if not (db_dir / f"{db}.sqlite").is_file()]
    if missing:
        if args.all or args.build_splits:
            raise FileNotFoundError(f"Missing databases: {missing}")
        print("Partial download. Run with --all to generate splits.")
        return

    seed = 2026
    lock = splits_dir / "manifest.json"
    if lock.is_file() and not args.build_splits:
        # Keep the team's committed selection even if SQLite query plans differ.
        frozen = json.loads(lock.read_bytes())
        if frozen["seed"] != seed:
            raise ValueError("Unexpected frozen split seed")
        for name in ("dev", "test"):
            payload = (splits_dir / f"{name}_set.json").read_bytes()
            if hashlib.sha256(payload).hexdigest() != frozen[name]["sha256"]:
                raise ValueError(f"Frozen split checksum mismatch: {name}")
        print("3. Verified frozen Dev/Test checksums.")
        return

    print("3. Validating Gold SQLs and generating frozen Dev/Test splits...")
    splits = build_frozen_splits(questions, data_dir=data_dir, dev_size=30, test_size=240, seed=seed)
    manifest = {
        "seed": seed,
        "valid_count": splits["valid_count"],
        "eligible_count": splits["eligible_count"],
        "over_budget_ids": splits["over_budget_ids"],
    }
    files = {}
    for name, size in (("dev", 30), ("test", 240)):
        items = splits[name]
        by_db = Counter(q["db_id"] for q in items)
        by_level = Counter(q["difficulty"] for q in items)
        if len(items) != size or len(by_db) != 11 or len(by_level) != 3:
            raise ValueError(f"Incomplete coverage in {name}")
        filename = f"{name}_set.json"
        # Single-line JSON keeps byte hashes stable across Git autocrlf settings.
        payload = json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        files[filename] = payload
        manifest[name] = {
            "count": len(items),
            "by_db": dict(sorted(by_db.items())),
            "by_difficulty": dict(sorted(by_level.items())),
            "file": filename,
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    for filename, payload in files.items():
        target = splits_dir / filename
        if target.exists() and target.read_text(encoding="utf-8") != payload.decode("utf-8"):
            raise ValueError(f"Refusing to overwrite a different frozen split: {target}")
    for filename, payload in files.items():
        target = splits_dir / filename
        if not target.exists():
            temp = target.with_suffix(".tmp")
            temp.write_bytes(payload)
            temp.replace(target)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
