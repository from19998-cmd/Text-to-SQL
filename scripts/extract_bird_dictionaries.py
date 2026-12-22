"""Stream official BIRD database_description/*.csv files for all 11 Mini-Dev DBs and audit incremental value.

Strict anti-leakage policy:
- ONLY reads static table-level CSV files `<db_id>/database_description/*.csv` from official BIRD database ZIPs
  and `data/raw/schemas_sqlite.json` (DDL baseline comments).
- NEVER reads any question split JSON (`mini_dev*.json`, `dev_set.json`, `test_set.json`), `evidence`, or `SQL`.
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_url

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from download_bird_minidev import HTTPRangeFile, matches_entry  # noqa: E402

FORBIDDEN_PATH_TOKENS = ("dev_set", "test_set", "mini_dev", "splits", "records.json", "base.json")


def assert_safe_dictionary_source(path: Path) -> None:
    """Guardrail: dictionary loader/auditor must never read question/evidence/SQL files."""
    norm = str(path.resolve()).replace("\\", "/").lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok.lower() in norm:
            raise PermissionError(f"Anti-leakage violation: dictionary module attempted to access {path}")
    if path.suffix.lower() == ".csv":
        dict_root = str((PROJECT_ROOT / "data" / "dictionaries").resolve()).replace("\\", "/").lower()
        if not norm.startswith(dict_root):
            raise PermissionError(f"CSV path outside data/dictionaries is forbidden: {path}")
    elif path.name != "schemas_sqlite.json":
        raise PermissionError(f"Unexpected non-CSV dictionary reference file: {path}")


def extract_from_remote_zip(zip_url: str, wanted_dbs: set[str], out_root: Path) -> dict[str, int]:
    counts = {db: 0 for db in wanted_dbs}
    buffered = io.BufferedReader(HTTPRangeFile(zip_url), buffer_size=4 * 1024 * 1024)
    with buffered, zipfile.ZipFile(buffered) as zf:
        for info in zf.infolist():
            if info.is_dir() or "__MACOSX" in info.filename:
                continue
            parts = Path(info.filename).parts
            # Match .../<db_id>/database_description/<table_file>.csv
            if len(parts) < 3 or not info.filename.lower().endswith(".csv"):
                continue
            if parts[-2].lower() != "database_description":
                continue
            db_id = parts[-3]
            if db_id not in wanted_dbs:
                continue
            filename = parts[-1]
            if filename.startswith("._"):
                continue
            target_dir = out_root / db_id
            target_dir.mkdir(parents=True, exist_ok=True)
            out_path = target_dir / filename
            if matches_entry(out_path, info):
                counts[db_id] += 1
                continue
            temp = out_path.with_suffix(".csv.part")
            try:
                with zf.open(info) as src, temp.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=256 * 1024)
                if temp.stat().st_size != info.file_size:
                    raise IOError(f"Incomplete CSV entry: {info.filename}")
                temp.replace(out_path)
                counts[db_id] += 1
            finally:
                temp.unlink(missing_ok=True)
    return counts


def ensure_dictionaries() -> Path:
    schema_path = PROJECT_ROOT / "data" / "raw" / "schemas_sqlite.json"
    assert_safe_dictionary_source(schema_path)
    schemas = json.loads(schema_path.read_text(encoding="utf-8"))
    wanted_dbs = set(schemas.keys())
    assert len(wanted_dbs) == 11, f"Expected 11 DBs in schemas_sqlite.json, got {len(wanted_dbs)}"

    out_root = PROJECT_ROOT / "data" / "dictionaries"
    out_root.mkdir(parents=True, exist_ok=True)

    existing = {
        db: len(list((out_root / db).glob("*.csv"))) if (out_root / db).is_dir() else 0
        for db in wanted_dbs
    }
    missing = {db for db, c in existing.items() if c == 0}
    if not missing:
        print("All 11 DB dictionary directories already populated locally.")
        return out_root

    print(f"Streaming database_description/*.csv for {len(missing)} DBs from egtimer/bird-minidev-databases...")
    primary_url = hf_hub_url("egtimer/bird-minidev-databases", "minidev.zip", repo_type="dataset")
    try:
        extract_from_remote_zip(primary_url, wanted_dbs, out_root)
    except Exception as exc:
        print(f"Primary ZIP warning: {exc}")

    existing = {
        db: len(list((out_root / db).glob("*.csv"))) if (out_root / db).is_dir() else 0
        for db in wanted_dbs
    }
    still_missing = {db for db, c in existing.items() if c == 0}
    if still_missing:
        print(f"Fallback to birdsql/bird_mini_dev for missing DBs: {sorted(still_missing)}...")
        api = HfApi()
        files = api.list_repo_files("birdsql/bird_mini_dev", repo_type="dataset")
        zip_candidates = [f for f in files if f.lower().endswith(".zip")]
        print(f"  Candidate fallback ZIPs in birdsql/bird_mini_dev: {zip_candidates}")
        for zname in zip_candidates:
            zurl = hf_hub_url("birdsql/bird_mini_dev", zname, repo_type="dataset")
            try:
                extract_from_remote_zip(zurl, still_missing, out_root)
            except Exception as exc:
                print(f"  Fallback {zname} failed: {exc}")
            existing = {
                db: len(list((out_root / db).glob("*.csv"))) if (out_root / db).is_dir() else 0
                for db in wanted_dbs
            }
            still_missing = {db for db, c in existing.items() if c == 0}
            if not still_missing:
                break

    final_counts = {
        db: len(list((out_root / db).glob("*.csv"))) if (out_root / db).is_dir() else 0
        for db in sorted(wanted_dbs)
    }
    print("Extracted CSV file counts per DB:", json.dumps(final_counts, indent=2))
    if any(v == 0 for v in final_counts.values()):
        raise RuntimeError(f"Missing CSV dictionaries for DBs: {[k for k, v in final_counts.items() if v == 0]}")
    return out_root


def decode_csv_bytes(raw: bytes) -> tuple[str, str]:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace"), "latin-1-replace"


def parse_schema_comments(ddl: str) -> dict[tuple[str, str], str]:
    """Extract existing `(table_lower, col_lower) -> comment_without_example` from schemas_sqlite.json."""
    comments: dict[tuple[str, str], str] = {}
    current_table: str | None = None
    for line in ddl.splitlines():
        m_tab = re.match(r"\s*CREATE\s+TABLE\s+[`\"']?([^`\"'\s(]+)[`\"']?\s*\(", line, re.I)
        if m_tab:
            current_table = m_tab.group(1).strip().lower()
            continue
        if current_table and line.strip().startswith(")"):
            current_table = None
            continue
        if not current_table:
            continue
        if line.strip().upper().startswith(("PRIMARY KEY", "FOREIGN KEY", "UNIQUE", "CHECK", "CONSTRAINT")):
            continue
        m_col = re.match(r"^\s*[`\"']([^`\"']+)[`\"']\s+\S+", line)
        if m_col:
            col = m_col.group(1).strip().lower()
            raw_comment = line.split("--", 1)[1].strip() if "--" in line else ""
            # Strip trailing `; example: [...]` or `example: [...]`
            desc_part = re.sub(r"(?:;\s*)?example:\s*\[.*\]\s*$", "", raw_comment, flags=re.I).strip()
            comments[(current_table, col)] = desc_part
    return comments


CP1252_CONTROLS = str.maketrans({
    "\x91": "'",
    "\x92": "'",
    "\x93": '"',
    "\x94": '"',
    "\x95": "•",
    "\x96": "-",
    "\x97": "-",
    "\xa0": " ",
    "\ufffd": " ",
})

NOISY_VAL_PATTERNS = re.compile(
    r"^(?:"
    r"n/?a|none|null|unuseful|not (?:quite )?useful|"
    r"same (?:as 1|with position.*)|"
    r"commonsense (?:evidence|reasoning)\s*:?|"
    r"\(see text values in .* above\)|"
    r"references the \w+ table\.?|"
    r"e\.g\.?\s*[\d\-:/\sT.]+|yyyy-mm-dd|exact time|seconds/?|in minutes\s*/\s*seconds\s*/\s*\.\.\.|"
    r"0-100 which is calculated by fifa\.?|"
    r"true\s*/\s*false"
    r")$",
    re.I,
)


def clean_dict_text(text: str) -> str:
    return (text or "").translate(CP1252_CONTROLS).strip()


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", clean_dict_text(text)).strip()


def _alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def audit_all_dictionaries(dict_root: Path) -> dict[str, Any]:
    schema_path = PROJECT_ROOT / "data" / "raw" / "schemas_sqlite.json"
    assert_safe_dictionary_source(schema_path)
    schemas = json.loads(schema_path.read_text(encoding="utf-8"))

    report: dict[str, Any] = {"dbs": {}, "totals": {}}
    grand_total_cols = 0
    grand_high_value = 0

    for db_id in sorted(schemas.keys()):
        schema_comments = parse_schema_comments(schemas[db_id])
        db_dir = dict_root / db_id
        csv_files = sorted(db_dir.glob("*.csv"))
        db_entries = []
        high_value_entries = []
        encodings_used = set()

        for csv_path in csv_files:
            assert_safe_dictionary_source(csv_path)
            text, enc = decode_csv_bytes(csv_path.read_bytes())
            encodings_used.add(enc)
            table_name = csv_path.stem
            reader = csv.reader(io.StringIO(text))
            rows = list(reader)
            if not rows:
                continue
            headers = [h.strip().lower() for h in rows[0]]
            for raw_row in rows[1:]:
                if not any(cell.strip() for cell in raw_row):
                    continue
                row_map: dict[str, str] = {}
                extra_cells: list[str] = []
                for idx, cell in enumerate(raw_row):
                    val = clean_dict_text(cell)
                    if idx < len(headers) and headers[idx]:
                        row_map[headers[idx]] = val
                    elif val:
                        extra_cells.append(val)
                orig_col = (
                    row_map.get("original_column_name")
                    or row_map.get("column_name")
                    or (clean_dict_text(raw_row[0]) if raw_row else "")
                )
                if not orig_col:
                    continue
                col_alias = row_map.get("column_name", "")
                col_desc = row_map.get("column_description", "")
                val_desc = row_map.get("value_description", "")
                if extra_cells:
                    # Recover shifted value_description in dirty CSVs (e.g. financial/account.csv frequency).
                    val_desc = "\n".join([x for x in (val_desc, *extra_cells) if x])
                data_fmt = row_map.get("data_format", "")

                existing_desc = schema_comments.get((table_name.lower(), orig_col.lower()), "")
                norm_col_desc = normalize_ws(col_desc)
                norm_val_desc = normalize_ws(val_desc)
                norm_existing = normalize_ws(existing_desc)
                norm_alias = normalize_ws(col_alias)

                reasons = []
                if (
                    norm_val_desc
                    and not NOISY_VAL_PATTERNS.match(norm_val_desc)
                    and norm_val_desc.lower() != norm_existing.lower()
                    and norm_val_desc.lower() not in norm_existing.lower()
                ):
                    reasons.append("value_description")

                # Check truncated (120-char cutoff in schemas_sqlite.json) or substantially richer column_description
                if norm_col_desc:
                    if not norm_existing and _alnum(norm_col_desc) != _alnum(orig_col):
                        reasons.append("missing_in_schema")
                    elif (
                        len(norm_existing) >= 115
                        and len(norm_col_desc) > len(norm_existing) + 3
                        and norm_col_desc.lower().startswith(norm_existing[:80].lower())
                    ):
                        reasons.append("truncated_in_schema")
                    elif (
                        norm_col_desc.lower() != norm_existing.lower()
                        and norm_col_desc.lower() not in norm_existing.lower()
                        and len(norm_col_desc) > len(norm_existing) + 15
                    ):
                        reasons.append("richer_col_desc")

                # Keep only genuinely informative aliases (not CamelCase splits or ID copy-paste typos)
                alias_tokens = set(re.findall(r"[a-z0-9]+", norm_alias.lower()))
                existing_tokens = set(re.findall(r"[a-z0-9]+", (norm_existing + " " + orig_col).lower()))
                novel_alias_tokens = alias_tokens - existing_tokens - {"id", "the", "of", "in", "to", "for", "no"}
                if (
                    norm_alias
                    and _alnum(norm_alias) != _alnum(orig_col)
                    and norm_alias.lower() not in {norm_existing.lower(), norm_col_desc.lower()}
                    and norm_alias.lower() not in norm_existing.lower()
                    and novel_alias_tokens
                    and not (orig_col.lower().endswith(("id", "year")) and "id" in alias_tokens and len(novel_alias_tokens) <= 2)
                ):
                    reasons.append("column_alias")

                entry = {
                    "table": table_name,
                    "column": orig_col,
                    "column_alias": col_alias,
                    "data_format": data_fmt,
                    "column_description": col_desc,
                    "value_description": val_desc,
                    "schema_comment": existing_desc,
                    "reasons": reasons,
                }
                db_entries.append(entry)
                if reasons:
                    high_value_entries.append(entry)

        grand_total_cols += len(db_entries)
        grand_high_value += len(high_value_entries)
        report["dbs"][db_id] = {
            "csv_files": len(csv_files),
            "encodings": sorted(encodings_used),
            "total_csv_columns": len(db_entries),
            "schema_ddl_columns": len(schema_comments),
            "incremental_high_value_columns": len(high_value_entries),
            "with_value_description": sum("value_description" in e["reasons"] for e in high_value_entries),
            "truncated_or_richer_desc": sum(
                bool({"truncated_in_schema", "richer_col_desc", "missing_in_schema"} & set(e["reasons"]))
                for e in high_value_entries
            ),
            "high_value_preview": high_value_entries,
        }

    report["totals"] = {
        "total_csv_columns": grand_total_cols,
        "incremental_high_value_columns": grand_high_value,
    }
    return report


def main() -> None:
    dict_root = ensure_dictionaries()
    report = audit_all_dictionaries(dict_root)
    print("\n=== 11-DB Official CSV Dictionary Audit ===")
    print(f"{'Database':<26} | {'CSV Files':>9} | {'Total Cols':>10} | {'High-Val':>8} | {'ValDesc':>7} | {'Richer/Trunc':>12} | Encodings")
    print("-" * 98)
    for db_id, info in report["dbs"].items():
        print(
            f"{db_id:<26} | {info['csv_files']:>9} | {info['total_csv_columns']:>10} | "
            f"{info['incremental_high_value_columns']:>8} | {info['with_value_description']:>7} | "
            f"{info['truncated_or_richer_desc']:>12} | {','.join(info['encodings'])}"
        )
    print("-" * 98)
    print(
        f"{'TOTAL':<26} | {'':>9} | {report['totals']['total_csv_columns']:>10} | "
        f"{report['totals']['incremental_high_value_columns']:>8} |"
    )

    out_audit = dict_root / "audit_report.json"
    out_audit.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full dictionary audit to {out_audit}")


if __name__ == "__main__":
    main()
