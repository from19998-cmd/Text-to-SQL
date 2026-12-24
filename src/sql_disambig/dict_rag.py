"""Per-DB isolated deterministic data dictionary RAG and Level-1 self-disambiguation gate.

Anti-leakage redline:
- ONLY reads static table-level CSV files `data/dictionaries/<db_id>/*.csv` (extracted from official
  BIRD `<db_id>/database_description/*.csv`) and baseline DDL `data/raw/schemas_sqlite.json`.
- NEVER reads any question split JSON (`mini_dev*.json`, `dev_set.json`, `test_set.json`),
  `evidence`, or reference `SQL`. Path assertions are enforced on every file read.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import sqlite3
from typing import Any, Sequence

import sqlglot
from sqlglot import exp

from . import v21
from .dataset import resolve_db_path
from .executor import is_empty_or_null_result, result_signature, safe_execute

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DICT_ROOT = PROJECT_ROOT / "data" / "dictionaries"
DEFAULT_SCHEMA_PATH = PROJECT_ROOT / "data" / "raw" / "schemas_sqlite.json"

FORBIDDEN_PATH_TOKENS = (
    "dev_set",
    "test_set",
    "mini_dev",
    "splits",
    "records.json",
    "base.json",
    "plans.json",
    "verified_parts",
    "simulator_audit",
)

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
    r"e\.g\.?\s*[\d\-:/\sT.]+|yyyy-mm-dd|in the form yymmdd\.?|exact time|seconds/?|in minutes\s*/\s*seconds\s*/\s*\.\.\.|"
    r"0-100 which is calculated by fifa\.?|"
    r"(?:the\s+)?unit(?:\s+is)?\s*[:：]?\s*(?:us\s+|u\.s\.\s+)?dollars?\.?|"
    r"unit\s*[:：]\s*usd\.?|"
    r"\(?km\s*/\s*h\)?|"
    r"each value refers to different rules to play\.?|"
    r"each bank has unique two-letter code\.?|"
    r"when is this record updated last time\.?|"
    r"number of test takers in each school\.?|"
    r"true\s*/\s*false"
    r")$",
    re.I,
)

# Normalize known typos in official BIRD CSV descriptions and common inflections
SPELLING_FIXES = {
    "hematoclit": "hematocrit",
    "alkaliphophatase": "alkaline phosphatase",
    "rhuematoid": "rheumatoid",
    "insurrance": "insurance",
    "acount": "account",
    "colour": "color",
    "colours": "colors",
    "goalkeep": "goalkeeper",
    "12nd": "12th",
    "unkown": "unknown",
    "sensitve": "sensitive",
    "lager": "larger",
}

STOPWORDS = set((
    "a an the and or of in on to for by with from at as is are was were be been being "
    "that this these those it its they them their he him his she her we us our you your "
    "what which who whom whose when where why how "
    "many much list show find give tell get return calculate compute count number total "
    "among between having have has had do does did can could should would will may might "
    "all any each every both either neither only other another such more most less least "
    "than over under above below into out about after before during within without per "
    "top bottom highest lowest shortest longest fastest slowest largest smallest "
    "first second third last average avg sum min max percent percentage ratio "
    "year years month months day days "
    "thus therefore also usually typically general generally particular particularly said "
    "please state write indicate name names id ids table tables record records row rows "
    "database field fields value values column columns information detail details based using used use"
).split())

BOILERPLATE_DICT_WORDS = set((
    "commonsense evidence reasoning normal range stands refers refer means mean "
    "coded follows listed below definitions definition valid note notes example examples "
    "unit dollar dollars usd form format null empty true false yes no "
    "higher lower bigger smaller larger faster slower leads implies appear appears "
    "calculated identify identifies identifying unique identifier number string text integer real date"
).split())

GENERIC_COLUMN_NAMES = set((
    "id name type status date time code notes description text title body comment score "
    "count amount price balance duration payments position rank number grid lap stop "
    "city state county country location address url website phone email zip "
    "side hand power loyalty colors format source category approved age"
).split())


def assert_safe_dictionary_source(path: Path, allowed_dict_root: Path = DEFAULT_DICT_ROOT) -> None:
    """Hard anti-leakage assertion: forbid reading any split/question/evidence/SQL JSON."""
    resolved = path.resolve()
    norm = str(resolved).replace("\\", "/").lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok.lower() in norm:
            raise PermissionError(f"Anti-leakage violation: dictionary RAG cannot read {path}")
    if resolved.suffix.lower() == ".csv":
        root_norm = str(allowed_dict_root.resolve()).replace("\\", "/").lower()
        if not norm.startswith(root_norm):
            raise PermissionError(f"CSV dictionary file outside allowed root {allowed_dict_root}: {path}")
    elif resolved.name != "schemas_sqlite.json":
        raise PermissionError(f"Unexpected non-CSV dictionary source file: {path}")


def clean_text(text: str) -> str:
    return (text or "").translate(CP1252_CONTROLS).strip()


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", clean_text(text)).strip()


def _alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def decode_csv_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _stem(word: str) -> str:
    w = SPELLING_FIXES.get(word, word)
    if " " in w:
        return w
    if w.startswith("un") and len(w) >= 6 and w[2:] in {"paid", "approved", "finished", "graded", "recorded"}:
        return w[2:]
    if len(w) >= 5:
        if w.endswith("ies") and len(w) >= 6:
            return w[:-3] + "y"
        if w.endswith("ves") and len(w) >= 6:
            return w[:-3] + "f"
        if w.endswith(("ches", "shes", "xes", "zes", "ses")) and not w.endswith("uses"):
            return w[:-2]
        if w.endswith("s") and not w.endswith(("ss", "us", "is", "as", "os")):
            return w[:-1]
        if w.endswith("ing") and len(w) >= 7:
            return w[:-3]
        if w.endswith("ed") and len(w) >= 6:
            return w[:-2]
    return w


def tokenize(text: str, keep_short_codes: bool = False) -> list[str]:
    norm = clean_text(text).lower()
    for bad, good in SPELLING_FIXES.items():
        if bad in norm:
            norm = re.sub(r"\b" + re.escape(bad) + r"\b", good, norm)
    # Split CamelCase as well before tokenizing
    camel_split = re.sub(r"([a-z])([A-Z])", r"\1 \2", clean_text(text))
    combined = norm + " " + camel_split.lower()
    raw_tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", combined)
    out: list[str] = []
    for tok in raw_tokens:
        parts = [tok] + (tok.split("-") if "-" in tok else [])
        for p in parts:
            p = SPELLING_FIXES.get(p, p)
            for sub in p.split():
                if sub in STOPWORDS:
                    continue
                if len(sub) < 2 and not (keep_short_codes and sub):
                    continue
                st = _stem(sub)
                if st not in STOPWORDS and (len(st) >= 2 or keep_short_codes):
                    out.append(st)
                if sub != st and sub not in STOPWORDS and len(sub) >= 2:
                    out.append(sub)
    return out


def extract_defined_codes(val_desc: str) -> set[str]:
    """Extract discrete enum/short-code literals explicitly defined in value_description."""
    if not val_desc:
        return set()
    cleaned = re.sub(r"commonsense\s+(?:evidence|reasoning)\s*:\s*", "", clean_text(val_desc), flags=re.I)
    codes: set[str] = set()
    for m in re.finditer(r"['\"“”‘’]([^'\"“”‘’\n]{1,28})['\"“”‘’]", cleaned):
        c = m.group(1).strip()
        if c:
            codes.add(c)
    ignore_keys = {"note", "notes", "unit", "example", "commonsense", "evidence", "reasoning", "normal", "values", "1", "2"}
    for m in re.finditer(
        r"(?:^|[\n;•·/])\s*['\"]?([A-Za-z0-9_+\-*=#∞]{1,15})['\"]?\s*"
        r"(?:=|:|：|-->|stands\s+for|-\s+|\u2013\s+)",
        cleaned,
        flags=re.I,
    ):
        c = m.group(1).strip()
        if c.lower() not in ignore_keys or re.search(
            r"(?:^|[\n;•·/])\s*" + re.escape(c) + r"\s*(?:=|:|：)\s*[A-Za-z]", cleaned
        ):
            codes.add(c)
    # Handle `0: N; 1: Y` or `0: disallow 1: allow` inline patterns
    for m in re.finditer(r"\b([0-9])\s*[:=]\s*[A-Za-z]", cleaned):
        codes.add(m.group(1))
    return codes


def has_actionable_ast_disambig(val_desc: str, reasons: Sequence[str]) -> bool:
    """Whether an entry carries concrete code/formula/threshold/null/date rules worth AST-triggered lookup."""
    if "column_alias" in reasons and not val_desc:
        # Opaque column codes like district.A5..A8
        return True
    if not val_desc:
        return False
    v = clean_text(val_desc)
    if extract_defined_codes(v):
        return True
    if re.search(
        r"(?:normal\s+range|[<>]=?|\b\d+\s*-\s*\d+\b|yymmdd|\bnull\b|\bempty\b|"
        r"\b0\s*,?\s*it\s+means\b|\s=\s*\w+\s*[/*x+\-]\s*\w+|divide|multiply|summarized\s+from)",
        v,
        re.I,
    ):
        return True
    return False


@dataclass(frozen=True)
class DictEntry:
    db_id: str
    table: str
    column: str
    column_alias: str
    column_description: str
    value_description: str
    schema_comment: str
    reasons: tuple[str, ...]
    defined_codes: frozenset[str]
    actionable_ast: bool
    name_tokens: frozenset[str]
    col_tokens: frozenset[str]
    val_tokens: frozenset[str]
    novel_val_tokens: frozenset[str]
    anchor_tokens: frozenset[str]
    phrases: tuple[str, ...]

    def format_bullet(self) -> str:
        header = f"- `{self.table}`.`{self.column}`"
        label = normalize_ws(self.column_alias) or normalize_ws(self.column_description)
        if label and _alnum(label) != _alnum(self.column):
            header += f" ({label[:110]})"
        parts: list[str] = []
        if "truncated_in_schema" in self.reasons or "richer_col_desc" in self.reasons or "missing_in_schema" in self.reasons:
            parts.append(normalize_ws(self.column_description))
        if self.value_description and "value_description" in self.reasons:
            vd = re.sub(r"^commonsense\s+(?:evidence|reasoning)\s*:\s*", "", normalize_ws(self.value_description), flags=re.I)
            if vd and vd.lower() not in " ".join(parts).lower():
                parts.append(vd)
        body = "; ".join(p for p in parts if p)
        return f"{header}: {body}" if body else header


@dataclass
class DatabaseDictionary:
    db_id: str
    ddl_tables: dict[str, str]
    ddl_columns: dict[tuple[str, str], str]
    all_entries: dict[tuple[str, str], DictEntry]
    high_value_entries: list[DictEntry]
    idf: dict[str, float] = field(default_factory=dict)
    avg_dl: float = 1.0


def _parse_ddl_metadata(ddl: str) -> tuple[dict[str, str], dict[tuple[str, str], str], dict[tuple[str, str], str], dict[tuple[str, str], str]]:
    """Return `(tables_case, cols_case, comments, examples)` from schemas_sqlite.json DDL."""
    tables_case: dict[str, str] = {}
    cols_case: dict[tuple[str, str], str] = {}
    comments: dict[tuple[str, str], str] = {}
    examples: dict[tuple[str, str], str] = {}
    cur_table: str | None = None
    for line in ddl.splitlines():
        m_tab = re.match(r"\s*CREATE\s+TABLE\s+[`\"']?([^`\"'\s(]+)[`\"']?\s*\(", line, re.I)
        if m_tab:
            raw_t = m_tab.group(1).strip()
            cur_table = raw_t.lower()
            tables_case[cur_table] = raw_t
            continue
        if cur_table and line.strip().startswith(")"):
            cur_table = None
            continue
        if not cur_table:
            continue
        if line.strip().upper().startswith(("PRIMARY KEY", "FOREIGN KEY", "UNIQUE", "CHECK", "CONSTRAINT")):
            continue
        m_col = re.match(r"^\s*[`\"']([^`\"']+)[`\"']\s+\S+", line)
        if m_col:
            raw_c = m_col.group(1).strip()
            col_l = raw_c.lower()
            cols_case[(cur_table, col_l)] = raw_c
            raw_comment = line.split("--", 1)[1].strip() if "--" in line else ""
            m_ex = re.search(r"example:\s*\[(.*)\]\s*$", raw_comment, flags=re.I)
            if m_ex:
                examples[(cur_table, col_l)] = m_ex.group(1)
            desc_part = re.sub(r"(?:;\s*)?example:\s*\[.*\]\s*$", "", raw_comment, flags=re.I).strip()
            comments[(cur_table, col_l)] = desc_part
    return tables_case, cols_case, comments, examples


def _extract_phrases(alias: str, col_desc: str, val_desc: str, reasons: Sequence[str]) -> tuple[str, ...]:
    phrases: set[str] = set()
    sources = []
    if alias and "column_alias" in reasons:
        sources.append(alias)
    if val_desc and "value_description" in reasons:
        sources.append(val_desc)
    if col_desc and any(r in reasons for r in ("truncated_in_schema", "richer_col_desc", "missing_in_schema")):
        sources.append(col_desc)

    for src in sources:
        norm = clean_text(src).lower()
        for bad, good in SPELLING_FIXES.items():
            norm = re.sub(r"\b" + re.escape(bad) + r"\b", good, norm)
        # Split on definitions separators (`:`, `=`, `;`, `\n`, `•`, `/`, `stands for`, `refers to`, `means`)
        segments = re.split(
            r"[\n;•·=/]|stands\s+for|refers?\s+to|-->|(?<!\d):(?!\d)|：|\(|\)",
            norm,
            flags=re.I,
        )
        for seg in segments:
            words = [w for w in re.findall(r"[a-z0-9]+", seg) if w not in BOILERPLATE_DICT_WORDS]
            content = [w for w in words if w not in STOPWORDS and len(w) >= 3]
            if 2 <= len(words) <= 5 and len(content) >= 2:
                phrase = " ".join(words)
                if len(phrase) >= 7:
                    phrases.add(phrase)
            if 2 <= len(content) <= 4:
                cphrase = " ".join(content)
                if len(cphrase) >= 7:
                    phrases.add(cphrase)
    return tuple(sorted(phrases))


@lru_cache(maxsize=32)
def load_all_dictionaries(
    dict_root: Path = DEFAULT_DICT_ROOT,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> dict[str, DatabaseDictionary]:
    """Load and index all 11 DB static CSV dictionaries with strict path assertions."""
    assert_safe_dictionary_source(schema_path, allowed_dict_root=dict_root)
    schemas: dict[str, str] = json.loads(schema_path.read_text(encoding="utf-8"))

    out: dict[str, DatabaseDictionary] = {}
    for db_id, ddl in sorted(schemas.items()):
        tables_case, cols_case, comments, examples = _parse_ddl_metadata(ddl)
        db_dir = dict_root / db_id
        if not db_dir.is_dir():
            raise FileNotFoundError(f"Dictionary directory missing for {db_id}: {db_dir}")

        raw_rows_by_table: dict[str, list[dict[str, str]]] = {}
        for csv_path in sorted(db_dir.glob("*.csv")):
            assert_safe_dictionary_source(csv_path, allowed_dict_root=dict_root)
            text = decode_csv_bytes(csv_path.read_bytes())
            rows = list(csv.reader(io.StringIO(text)))
            if not rows:
                continue
            headers = [h.strip().lower() for h in rows[0]]
            t_low = csv_path.stem.lower()
            parsed_rows: list[dict[str, str]] = []
            for raw_row in rows[1:]:
                if not any(c.strip() for c in raw_row):
                    continue
                row_map: dict[str, str] = {}
                extra_cells: list[str] = []
                for idx, cell in enumerate(raw_row):
                    val = clean_text(cell)
                    if idx < len(headers) and headers[idx]:
                        row_map[headers[idx]] = val
                    elif val:
                        extra_cells.append(val)
                orig_col = (
                    row_map.get("original_column_name")
                    or row_map.get("column_name")
                    or (clean_text(raw_row[0]) if raw_row else "")
                )
                if not orig_col:
                    continue
                val_desc = row_map.get("value_description", "")
                if extra_cells:
                    val_desc = "\n".join([x for x in (val_desc, *extra_cells) if x])
                parsed_rows.append({
                    "orig_col": orig_col,
                    "col_alias": row_map.get("column_name", ""),
                    "col_desc": row_map.get("column_description", ""),
                    "val_desc": val_desc,
                })
            raw_rows_by_table[t_low] = parsed_rows

        # Repair row-shifted enum descriptions verified against schemas_sqlite.json examples
        for t_low, t_rows in raw_rows_by_table.items():
            for r in t_rows:
                vd = r["val_desc"]
                if not vd:
                    continue
                c_low = r["orig_col"].lower()
                own_ex = examples.get((t_low, c_low), "")
                quotes = re.findall(r"['\"]([^'\"]{1,12})['\"]", vd)
                if quotes and own_ex and not any(q.lower() in own_ex.lower() for q in quotes):
                    siblings = [
                        sr for sr in t_rows
                        if sr is not r
                        and not sr["val_desc"]
                        and all(f"'{q}'" in examples.get((t_low, sr["orig_col"].lower()), "") for q in quotes)
                    ]
                    if len(siblings) == 1:
                        siblings[0]["val_desc"] = vd
                        r["val_desc"] = ""

        all_entries: dict[tuple[str, str], DictEntry] = {}
        high_value: list[DictEntry] = []
        db_entity_words = set(re.findall(r"[a-z]+", db_id.lower())) | set(tables_case.keys())

        for t_low, t_rows in sorted(raw_rows_by_table.items()):
            true_table = tables_case.get(t_low, t_low)
            for r in t_rows:
                orig_col = r["orig_col"]
                c_low = orig_col.lower()
                true_col = cols_case.get((t_low, c_low), orig_col)
                col_alias = r["col_alias"]
                col_desc = r["col_desc"]
                val_desc = r["val_desc"]
                existing_desc = comments.get((t_low, c_low), "")

                norm_col_desc = normalize_ws(col_desc)
                norm_val_desc = normalize_ws(val_desc)
                norm_existing = normalize_ws(existing_desc)
                norm_alias = normalize_ws(col_alias)

                reasons: list[str] = []
                if (
                    norm_val_desc
                    and not NOISY_VAL_PATTERNS.match(norm_val_desc)
                    and norm_val_desc.lower() != norm_existing.lower()
                    and norm_val_desc.lower() not in norm_existing.lower()
                ):
                    reasons.append("value_description")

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

                short_alias = col_alias if len(col_alias.split()) <= 3 else ""
                name_toks = set(tokenize(f"{true_col} {short_alias}")) - BOILERPLATE_DICT_WORDS
                col_toks = set(tokenize(f"{true_col} {col_alias} {col_desc}")) - BOILERPLATE_DICT_WORDS
                existing_toks = set(tokenize(existing_desc)) - BOILERPLATE_DICT_WORDS
                val_toks = (
                    set(tokenize(val_desc)) - BOILERPLATE_DICT_WORDS
                    if "value_description" in reasons
                    else set()
                )
                novel_val_toks = val_toks - existing_toks
                # Exclude ultra-generic bare table/db entity words from sole anchor eligibility
                broad_entity = {_stem(w) for w in db_entity_words if len(w) >= 3} | db_entity_words
                anchors = (col_toks | val_toks) - broad_entity
                defined_codes = frozenset(extract_defined_codes(val_desc)) if "value_description" in reasons else frozenset()
                phrases = _extract_phrases(col_alias, col_desc, val_desc, reasons) if reasons else ()

                entry = DictEntry(
                    db_id=db_id,
                    table=true_table,
                    column=true_col,
                    column_alias=col_alias,
                    column_description=col_desc,
                    value_description=val_desc,
                    schema_comment=existing_desc,
                    reasons=tuple(reasons),
                    defined_codes=defined_codes,
                    actionable_ast=has_actionable_ast_disambig(val_desc if "value_description" in reasons else "", reasons),
                    name_tokens=frozenset(name_toks - broad_entity),
                    col_tokens=frozenset(col_toks),
                    val_tokens=frozenset(val_toks),
                    novel_val_tokens=frozenset(novel_val_toks - broad_entity),
                    anchor_tokens=frozenset(anchors),
                    phrases=phrases,
                )
                all_entries[(true_table.lower(), true_col.lower())] = entry
                if reasons:
                    high_value.append(entry)

        # Compute per-DB Okapi BM25 IDF across ALL schema columns so shared schema words get accurate IDF
        n_docs = max(len(all_entries), 1)
        df: dict[str, int] = {}
        for e in all_entries.values():
            for tok in e.anchor_tokens:
                df[tok] = df.get(tok, 0) + 1
        idf = {
            tok: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for tok, freq in df.items()
        }
        avg_dl = (
            sum(max(len(e.anchor_tokens), 1) for e in high_value) / len(high_value)
            if high_value
            else 1.0
        )

        out[db_id] = DatabaseDictionary(
            db_id=db_id,
            ddl_tables=tables_case,
            ddl_columns=cols_case,
            all_entries=all_entries,
            high_value_entries=high_value,
            idf=idf,
            avg_dl=avg_dl,
        )
    return out


def get_db_dictionary(db_id: str) -> DatabaseDictionary:
    dicts = load_all_dictionaries()
    if db_id not in dicts:
        raise KeyError(f"Unknown db_id {db_id!r}. Available: {sorted(dicts)}")
    return dicts[db_id]


def _normalize_question_for_phrase(question: str) -> str:
    norm = clean_text(question).lower()
    for bad, good in SPELLING_FIXES.items():
        norm = re.sub(r"\b" + re.escape(bad) + r"\b", good, norm)
    # Expand common business/domain paraphrases purely at lexical level
    if "unpaid" in norm:
        norm += " not paid"
    if "over budget" in norm or "exceeded budget" in norm:
        norm += " exceeded the budget"
    return re.sub(r"[^a-z0-9]+", " ", norm).strip()


def _extract_sql_referenced_columns(
    db_dict: DatabaseDictionary,
    sqls: Sequence[str],
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """Return `(disambig_cols, all_ref_cols)` referenced in candidate SQLs via sqlglot AST."""
    disambig_cols: set[tuple[str, str]] = set()
    all_ref_cols: set[tuple[str, str]] = set()

    # Map column_lower -> list of tables owning that column in this DB
    col_owners: dict[str, list[str]] = {}
    for t_low, c_low in db_dict.ddl_columns:
        col_owners.setdefault(c_low, []).append(t_low)

    for sql in sqls:
        if not sql or not sql.strip():
            continue
        try:
            tree = sqlglot.parse_one(sql, read="sqlite")
        except Exception:
            continue

        aliases: dict[str, str] = {}
        ref_tables: list[str] = []
        for t in tree.find_all(exp.Table):
            if t.name:
                t_low = t.name.lower()
                if t_low in db_dict.ddl_tables:
                    aliases[t.alias_or_name.lower()] = t_low
                    if t_low not in ref_tables:
                        ref_tables.append(t_low)

        for col_node in tree.find_all(exp.Column):
            c_low = col_node.name.lower()
            if not c_low:
                continue
            t_low: str | None = None
            if col_node.table and col_node.table.lower() in aliases:
                t_low = aliases[col_node.table.lower()]
            elif len(ref_tables) == 1 and (ref_tables[0], c_low) in db_dict.ddl_columns:
                t_low = ref_tables[0]
            else:
                candidates = [t for t in col_owners.get(c_low, []) if t in ref_tables] or col_owners.get(c_low, [])
                if len(candidates) == 1:
                    t_low = candidates[0]
            if not t_low:
                continue

            pair = (t_low, c_low)
            all_ref_cols.add(pair)

            # Check if used in predicate, CASE/IIF, arithmetic, or ordering (not just trivial FK join)
            in_join_on = col_node.find_ancestor(exp.Join) is not None
            in_filter = col_node.find_ancestor(exp.Where, exp.Having, exp.Case, exp.If) is not None
            in_math = col_node.find_ancestor(exp.Div, exp.Mul, exp.Add, exp.Sub) is not None
            in_order = col_node.find_ancestor(exp.Order) is not None
            if in_filter or in_math or (in_order and not in_join_on):
                disambig_cols.add(pair)
            elif not in_join_on:
                # Projected column in SELECT: count as disambig if it defines discrete enum codes or formula
                entry = db_dict.all_entries.get(pair)
                if entry and (entry.defined_codes or "total price" in entry.value_description.lower()):
                    disambig_cols.add(pair)

    return disambig_cols, all_ref_cols


MIN_RETRIEVAL_SCORE = 3.6


def retrieve_dict_entries(
    db_id: str,
    question: str,
    candidate_sqls: Sequence[str] = (),
    top_k: int = 6,
) -> list[DictEntry]:
    """Deterministic per-DB dictionary retriever (BM25 + phrase/column match + optional sqlglot AST lookup).

    Returns at most `top_k` incremental high-value `DictEntry` items, or `[]` when no entry passes
    the strict relevance threshold.
    """
    db_dict = get_db_dictionary(db_id)
    if not db_dict.high_value_entries:
        return []

    q_clean = clean_text(question)
    q_low = q_clean.lower()
    q_phrase_norm = _normalize_question_for_phrase(question)
    q_words_norm = set(q_phrase_norm.split())
    q_tokens = set(tokenize(question))
    if "unpaid" in q_low:
        q_tokens.update({"paid", "debt"})

    disambig_ast_cols, all_ast_cols = _extract_sql_referenced_columns(db_dict, candidate_sqls) if candidate_sqls else (set(), set())

    k1 = 1.5
    b = 0.75
    scored: list[tuple[float, str, str, DictEntry]] = []

    for entry in db_dict.high_value_entries:
        pair = (entry.table.lower(), entry.column.lower())
        score = 0.0
        strong_signal = False
        has_novel_match = bool(q_tokens & entry.novel_val_tokens)
        is_prose_only = not entry.actionable_ast and set(entry.reasons) <= {"value_description"}

        # For qualitative prose-only entries (no codes, no formula, no threshold/range, no null rule,
        # and column already described in schemas_sqlite.json), only trigger if question mentions
        # the novel qualitative concept in value_description (e.g., "popular" -> ViewCount, "moral" -> alignment).
        if is_prose_only and entry.schema_comment and not has_novel_match:
            continue

        # 1. Exact column / acronym / distinct identifier match in question
        col_low = entry.column.lower()
        is_acronym = bool(re.fullmatch(r"[A-Z0-9\-]{2,10}", entry.column)) and col_low not in {"id", "url"}
        if is_acronym:
            if re.search(r"(?<![A-Za-z0-9])" + re.escape(col_low) + r"(?![A-Za-z0-9])", q_low):
                score += 7.0
                strong_signal = True
        elif len(col_low) >= 4 and col_low not in GENERIC_COLUMN_NAMES:
            col_words = re.sub(r"([a-z])([A-Z])", r"\1 \2", entry.column).lower()
            col_words = re.sub(r"[^a-z0-9]+", " ", col_words).strip()
            if col_words and (
                re.search(r"\b" + re.escape(col_low) + r"s?\b", q_low)
                or (len(col_words) >= 5 and col_words in q_phrase_norm)
            ):
                score += 5.5
                strong_signal = True
        elif col_low in GENERIC_COLUMN_NAMES:
            # Generic column name (`status`, `type`, `price`, `age`, `score`, `power`, ...):
            # require table context AND either defined_codes/null-rule or novel value concept match
            tab_words = [_stem(w) for w in re.findall(r"[a-z0-9]+", entry.table.lower()) if len(w) >= 3]
            if (
                re.search(r"\b" + re.escape(col_low) + r"s?\b", q_low)
                and any(tw in q_tokens for tw in tab_words)
                and (entry.defined_codes or has_novel_match)
            ):
                score += 4.2
                strong_signal = True

        # 2. Multi-word phrase match from alias / value_description / rich description
        matched_phrases = [
            p for p in entry.phrases
            if (p in q_phrase_norm or (set(p.split()) <= q_words_norm and len(p.split()) >= 3))
            and (not is_prose_only or bool(set(tokenize(p)) & entry.novel_val_tokens))
        ]
        if matched_phrases:
            best_len = max(len(p.split()) for p in matched_phrases)
            score += 4.8 + 0.6 * min(best_len, 4)
            strong_signal = True

        # 3. Okapi BM25 over field-specific anchor tokens
        overlap = q_tokens & entry.anchor_tokens
        if overlap:
            dl = max(len(entry.anchor_tokens), 1)
            denom_norm = k1 * (1.0 - b + b * (dl / max(db_dict.avg_dl, 1.0)))
            bm25 = 0.0
            max_tok_idf = 0.0
            for tok in overlap:
                idf = db_dict.idf.get(tok, 1.0)
                max_tok_idf = max(max_tok_idf, idf)
                tf = (1.5 if tok in entry.col_tokens else 0.0) + (1.3 if tok in entry.val_tokens else 0.0)
                tf = max(tf, 1.0)
                bm25 += idf * (tf * (k1 + 1.0)) / (tf + denom_norm)
            score += bm25
            non_generic_overlap = {t for t in overlap if t not in GENERIC_COLUMN_NAMES}
            if len(non_generic_overlap) >= 2 or (len(overlap) >= 2 and bool(overlap & (entry.name_tokens | entry.novel_val_tokens))):
                strong_signal = True
            elif len(non_generic_overlap) == 1:
                sole = next(iter(non_generic_overlap))
                if (
                    (sole in entry.name_tokens and len(entry.name_tokens) <= 3)
                    or (sole in entry.novel_val_tokens and max_tok_idf >= 2.2)
                ) and bm25 >= MIN_RETRIEVAL_SCORE:
                    strong_signal = True

        # 4. sqlglot AST referenced-column exact dictionary lookup
        if pair in disambig_ast_cols and entry.actionable_ast:
            # Avoid firing solely on trivial gender='F' when neither gender/female/male nor code ambiguity is contested,
            # UNLESS question actually mentions gender/female/male/sex or score already > 0.
            if col_low in {"gender", "sex"} and not (overlap or {"female", "male", "gender", "sex", "woman", "women", "man", "men"} & q_words_norm):
                pass
            else:
                score += 6.5
                strong_signal = True
        elif pair in all_ast_cols and score >= 1.8:
            score += 2.2
            strong_signal = True

        if strong_signal and score >= MIN_RETRIEVAL_SCORE:
            scored.append((score, entry.table, entry.column, entry))

    scored.sort(key=lambda x: (-x[0], x[1], x[2]))
    return [item[3] for item in scored[:top_k]]


def format_dict_context(entries: Sequence[DictEntry]) -> str:
    """Format retrieved entries into concise prompt context, or `""` when empty."""
    if not entries:
        return ""
    lines = ["Official Data Dictionary (verified table/column definitions):"]
    for e in entries:
        lines.append(e.format_bullet())
    return "\n".join(lines)


def retrieve_and_check_passthrough(
    db_id: str,
    question: str,
    prior_sc_samples: Sequence[str] = (),
    top_k: int = 6,
) -> dict[str, Any]:
    """Two-stage deterministic check for mathematically equivalent zero-request pass-through reuse.

    1. Pre-generation retrieval `pre_entries = retrieve_dict_entries(db_id, question, top_k=top_k)`.
    2. If `pre_entries` is empty and `prior_sc_samples` (the `extra_context==""` SC samples) are given,
       check if AST-referenced columns hit actionable `value_description` disambiguation rules.
    3. If both return empty (`dict_context == ""`), `passthrough = True` (0 API calls needed!).
    """
    pre_entries = retrieve_dict_entries(db_id, question, candidate_sqls=(), top_k=top_k)
    if pre_entries:
        # Also allow AST union up to top_k if prior_sc_samples are NOT needed, or keep pure pre_entries for Direct/SC!
        # Keeping pure pre_entries when pre_entries != [] makes Direct+RAG / SC+RAG 100% standalone!
        entries = pre_entries
        trigger = "question"
    elif prior_sc_samples:
        ast_entries = retrieve_dict_entries(db_id, question, candidate_sqls=prior_sc_samples, top_k=top_k)
        entries = ast_entries
        trigger = "ast_fallback" if ast_entries else "none"
    else:
        entries = []
        trigger = "none"

    dict_context = format_dict_context(entries)
    return {
        "passthrough": dict_context == "",
        "trigger": trigger,
        "entries": entries,
        "dict_context": dict_context,
        "matched_fields": [f"{e.table}.{e.column}" for e in entries],
    }


def _implicit_codes_resolved_by_dict(
    sql: str,
    question: str,
    db_id: str,
    entries: Sequence[DictEntry],
) -> bool:
    """Return True if EVERY implicit short-code literal in `sql` is explicitly defined in `entries`."""
    tree = v21.parse(sql)
    if tree is None:
        return False
    db_dict = get_db_dictionary(db_id)
    entry_map = {(e.table.lower(), e.column.lower()): e for e in entries}

    aliases: dict[str, str] = {}
    ref_tables: list[str] = []
    for t in tree.find_all(exp.Table):
        if t.name and t.name.lower() in db_dict.ddl_tables:
            t_low = t.name.lower()
            aliases[t.alias_or_name.lower()] = t_low
            if t_low not in ref_tables:
                ref_tables.append(t_low)

    col_owners: dict[str, list[str]] = {}
    for t_low, c_low in db_dict.ddl_columns:
        col_owners.setdefault(c_low, []).append(t_low)

    implicit_lits: list[exp.Literal] = []
    for lit in tree.find_all(exp.Literal):
        code = lit.this
        if (
            lit.is_string
            and lit.find_ancestor(exp.Where, exp.Having, exp.If)
            and re.fullmatch(r"[A-Za-z]{1,2}|[^\w\s%_]{1,2}", code)
            and not re.search(r"(?<!\w)" + re.escape(code) + r"(?!\w)", question)
        ):
            implicit_lits.append(lit)

    if not implicit_lits:
        return False

    for lit in implicit_lits:
        pred = lit.find_ancestor(exp.EQ, exp.NEQ, exp.In, exp.Like, exp.Is)
        if pred is None:
            return False
        col_node = pred.this if isinstance(pred.this, exp.Column) else pred.find(exp.Column)
        if not isinstance(col_node, exp.Column):
            return False
        c_low = col_node.name.lower()
        t_low: str | None = None
        if col_node.table and col_node.table.lower() in aliases:
            t_low = aliases[col_node.table.lower()]
        elif len(ref_tables) == 1 and (ref_tables[0], c_low) in db_dict.ddl_columns:
            t_low = ref_tables[0]
        else:
            cands = [t for t in col_owners.get(c_low, []) if t in ref_tables] or col_owners.get(c_low, [])
            if len(cands) == 1:
                t_low = cands[0]
        if not t_low:
            return False

        entry = entry_map.get((t_low, c_low))
        if entry is None or "value_description" not in entry.reasons:
            return False
        code_val = lit.this.strip()
        if code_val not in entry.defined_codes and not re.search(
            r"(?<!\w)" + re.escape(code_val) + r"(?!\w)", entry.value_description
        ):
            return False

    return True


def plan_with_dict(
    db_path: Path,
    db_id: str,
    sc: dict[str, Any],
    question: str,
    schema: str,
    entries: Sequence[DictEntry],
) -> dict[str, Any]:
    """Two-level disambiguation gate with Level-1 official dictionary self-disambiguation.

    - Level 1: If `4:0` (`[4]`) or `3:1` (`[3, 1]`) has `implicit_code` risk and every implicit
      short code in `sc['sql']` is explicitly defined in the retrieved official `value_description`,
      remove `implicit_code` so high-confidence dictionary-grounded consensus passes without asking.
    - Level 2: Remaining uncertainty (`<=2` weak consensus, `threshold` boundary sensitivity,
      `category` severity ambiguity, `attribute` / `formula` split, or undefined codes) proceeds
      to `v21` + `screen_v21` interactive clarification.
    """
    flags = v21.risks(sc, question, schema)
    votes = sc["votes"]
    resolved_by_dict: list[str] = []

    if (
        "implicit_code" in flags
        and votes in ([4], [3, 1])
        and entries
        and _implicit_codes_resolved_by_dict(sc["sql"], question, db_id, entries)
    ):
        flags = [f for f in flags if f != "implicit_code"]
        resolved_by_dict.append("implicit_code")

    weak = max(votes or [0]) <= 2
    active = weak or (bool(flags) and votes in ([4], [3, 1]))
    context, probes = v21.profile(db_path, sc, question) if active else ("", [])

    if votes == [4] and active:
        tree = v21.parse(sc["sql"])
        if tree and "threshold" in flags:
            for pred in tree.find_all(exp.GT, exp.GTE, exp.LT, exp.LTE):
                if isinstance(pred.expression, exp.Literal) and pred.expression.this not in question:
                    flip = {exp.GT: exp.GTE, exp.GTE: exp.GT, exp.LT: exp.LTE, exp.LTE: exp.LT}
                    pred.replace(flip[type(pred)](this=pred.this.copy(), expression=pred.expression.copy()))
                    probes.insert(0, tree.sql("sqlite"))
                    break
        probes = probes[:2]
        sig = result_signature(safe_execute(db_path, sc["sql"])["rows"])
        active = any(
            r["ok"] and not is_empty_or_null_result(r["rows"]) and result_signature(r["rows"]) != sig
            for r in (safe_execute(db_path, p) for p in probes)
        )

    return dict(
        sqls=sc["samples"],
        probes=probes,
        context=context,
        risks=flags,
        dict_resolved_risks=resolved_by_dict,
        ask=active,
    )


def resolve_dict_code_casing(
    db_id: str,
    table: str,
    column: str,
    codes: Sequence[str],
    db_path: Path | None = None,
) -> dict[str, str]:
    """Map dictionary-documented string codes to their unique physical casing in SQLite when drifted.

    Only returns mappings `{documented_code: physical_code}` where exact-case lookup returns 0 rows
    and case-insensitive lookup (`COLLATE NOCASE`) finds a single unique string in `table.column`.
    """
    if not codes:
        return {}
    db_dict = get_db_dictionary(db_id)
    t_real = db_dict.ddl_tables.get(table.lower())
    c_real = db_dict.ddl_columns.get((table.lower(), column.lower()))
    if not t_real or not c_real:
        return {}
    target_db = db_path if db_path is not None else resolve_db_path(db_id)
    if not target_db.is_file():
        return {}

    qt = '"' + t_real.replace('"', '""') + '"'
    qc = '"' + c_real.replace('"', '""') + '"'
    remapped: dict[str, str] = {}
    conn = sqlite3.connect(target_db.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        for code in codes:
            if not code or not isinstance(code, str):
                continue
            try:
                exact = conn.execute(f"SELECT 1 FROM {qt} WHERE {qc} = ? LIMIT 1", (code,)).fetchone()
                if exact is not None:
                    continue
                nocase = conn.execute(
                    f"SELECT DISTINCT {qc} FROM {qt} WHERE {qc} = ? COLLATE NOCASE LIMIT 2",
                    (code,),
                ).fetchall()
                if len(nocase) == 1 and isinstance(nocase[0][0], str) and nocase[0][0] != code:
                    remapped[code] = nocase[0][0]
            except sqlite3.Error:
                continue
    finally:
        conn.close()
    return remapped


def align_sql_literal_case(
    db_id: str,
    sql: str,
    db_path: Path | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """Deterministically align string equality/IN literals to unique physical SQLite casing.

    Safety rule (zero false positives):
    - Only inspects `col = 'val'`, `col != 'val'`, and `col IN ('val1', ...)` where `col` resolves
      unambiguously to a real `table.column` in `db_id`'s schema.
    - If `SELECT 1 FROM table WHERE col = 'val' LIMIT 1` already matches >= 1 row, leaves `'val'` untouched.
    - Only when exact match returns 0 rows AND `COLLATE NOCASE` finds a single unique physical string
      in `table.column` does it replace `'val'` with the physical database string.
    """
    if not sql or not sql.strip():
        return sql, []
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return sql, []

    db_dict = get_db_dictionary(db_id)
    target_db = db_path if db_path is not None else resolve_db_path(db_id)
    if not target_db.is_file():
        return sql, []

    aliases: dict[str, str] = {}
    ref_tables: list[str] = []
    for t in tree.find_all(exp.Table):
        if t.name and t.name.lower() in db_dict.ddl_tables:
            real_t = db_dict.ddl_tables[t.name.lower()]
            aliases[t.alias_or_name.lower()] = real_t
            if real_t not in ref_tables:
                ref_tables.append(real_t)

    if not ref_tables:
        return sql, []

    col_owners: dict[str, list[tuple[str, str]]] = {}
    for (t_low, c_low), real_c in db_dict.ddl_columns.items():
        col_owners.setdefault(c_low, []).append((db_dict.ddl_tables[t_low], real_c))

    changes: list[dict[str, str]] = []
    lookup_cache: dict[tuple[str, str, str], str | None] = {}
    conn = sqlite3.connect(target_db.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        for pred in tree.find_all(exp.EQ, exp.NEQ, exp.In):
            col_node: exp.Column | None = None
            lits: list[exp.Literal] = []
            if isinstance(pred, exp.In):
                if isinstance(pred.this, exp.Column):
                    col_node = pred.this
                    lits = [e for e in pred.expressions if isinstance(e, exp.Literal)]
            else:
                if isinstance(pred.this, exp.Column) and isinstance(pred.expression, exp.Literal):
                    col_node = pred.this
                    lits = [pred.expression]
                elif isinstance(pred.expression, exp.Column) and isinstance(pred.this, exp.Literal):
                    col_node = pred.expression
                    lits = [pred.this]

            if col_node is None or not lits:
                continue

            c_low = col_node.name.lower()
            target_col: tuple[str, str] | None = None
            if col_node.table and col_node.table.lower() in aliases:
                real_t = aliases[col_node.table.lower()]
                real_c = db_dict.ddl_columns.get((real_t.lower(), c_low))
                if real_c:
                    target_col = (real_t, real_c)
            elif len(ref_tables) == 1:
                real_t = ref_tables[0]
                real_c = db_dict.ddl_columns.get((real_t.lower(), c_low))
                if real_c:
                    target_col = (real_t, real_c)
            else:
                cands = [(rt, rc) for rt, rc in col_owners.get(c_low, []) if rt in ref_tables]
                if len(cands) == 1:
                    target_col = cands[0]

            if target_col is None:
                continue

            real_t, real_c = target_col
            qt = '"' + real_t.replace('"', '""') + '"'
            qc = '"' + real_c.replace('"', '""') + '"'

            for lit in lits:
                if not lit.is_string or not lit.this:
                    continue
                val = lit.this
                cache_key = (real_t, real_c, val)
                if cache_key not in lookup_cache:
                    replacement: str | None = None
                    try:
                        exact = conn.execute(
                            f"SELECT 1 FROM {qt} WHERE {qc} = ? LIMIT 1", (val,)
                        ).fetchone()
                        if exact is None:
                            nocase = conn.execute(
                                f"SELECT DISTINCT {qc} FROM {qt} WHERE {qc} = ? COLLATE NOCASE LIMIT 2",
                                (val,),
                            ).fetchall()
                            if (
                                len(nocase) == 1
                                and isinstance(nocase[0][0], str)
                                and nocase[0][0] != val
                            ):
                                replacement = nocase[0][0]
                    except sqlite3.Error:
                        replacement = None
                    lookup_cache[cache_key] = replacement

                new_val = lookup_cache[cache_key]
                if new_val is not None:
                    lit.set("this", new_val)
                    changes.append({"field": f"{real_t}.{real_c}", "from": val, "to": new_val})
    finally:
        conn.close()

    return (tree.sql("sqlite") if changes else sql), changes
