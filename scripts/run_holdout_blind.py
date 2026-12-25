"""Frozen Stage 2 (SiliconFlow Qwen/Qwen3.8-27B). No scores are displayed while collecting."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
import hashlib
from http.client import IncompleteRead, RemoteDisconnected
import json
import os
from pathlib import Path
import random
import threading
import time
from types import FunctionType
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import run_dict_rag as r
from build_holdout import S, verify
from sql_disambig import baselines as b, llm_client, v21

SF_ENDPOINT = "https://api.siliconflow.cn/v1/chat/completions"
SF_MODEL = "Qwen/Qwen3.8-27B"
DEFAULT_WORKERS = 8

OUT = r.RESULTS_DIR / "holdout_qwen38_sf_final"
API = (SF_ENDPOINT, SF_MODEL)
FAMILY = ("v21", "v21_soft", "sc_rag_case", "v21_soft_rag_case")

_pace_lock = threading.Lock()
_next_launch = 0.0
_REQUEST_TIMEOUT = 90.0


def load_siliconflow_key() -> str:
    env_val = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    if env_val:
        return env_val
    env_path = r.PROJECT_ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            s = line.strip()
            if s.startswith("SILICONFLOW_API_KEY="):
                key = s.split("=", 1)[1].strip().strip("'\"")
                if key:
                    return key
    raise RuntimeError("Missing SILICONFLOW_API_KEY in .env or environment")


def sf_chat_completion(
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 4096,
    api_key: str | None = None,
    seed: int = 42,
    retries: int = 8,
) -> dict:
    """Protocol-matched Qwen3.8-27B client on SiliconFlow (thinking disabled, max_tokens=4096, per-call cache)."""
    global _next_launch
    key = api_key or load_siliconflow_key()
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 4096,
        "seed": seed,
        "stream": False,
        "enable_thinking": False,
    }
    body = json.dumps(payload).encode("utf-8")
    directory: Path | None = getattr(llm_client._checkpoint, "path", None)
    cache: Path | None = None
    if directory is not None:
        directory.mkdir(exist_ok=True, parents=True)
        cache = directory / (hashlib.sha256(body).hexdigest() + ".json")
        if cache.exists():
            return json.loads(cache.read_bytes())

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
    }
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with _pace_lock:
                wait = _next_launch - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                _next_launch = time.monotonic() + 0.08
            req = Request(endpoint, data=body, headers=headers)
            with urlopen(req, timeout=_REQUEST_TIMEOUT) as resp:
                data = json.load(resp)
            choice = data["choices"][0]
            result = {
                "content": (choice["message"].get("content") or "").strip(),
                "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage", {}),
            }
            if cache is not None:
                temp = cache.with_suffix(f".{threading.get_ident()}.tmp")
                temp.write_text(json.dumps(result), encoding="utf-8")
                temp.replace(cache)
            return result
        except (HTTPError, URLError, TimeoutError, RemoteDisconnected, IncompleteRead, ConnectionResetError) as exc:
            last_err = exc
            code = getattr(exc, "code", "")
            print(f"[SF retry {attempt + 1}/{retries + 1}] {type(exc).__name__} {code}", flush=True)
            if isinstance(exc, HTTPError) and exc.code in (400, 401, 403, 404):
                err_body = exc.read().decode("utf-8", "ignore")
                raise RuntimeError(f"Fatal HTTP {exc.code}: {err_body}") from exc
            if attempt < retries:
                if isinstance(exc, HTTPError) and exc.code == 429:
                    ra = exc.headers.get("Retry-After", "") if exc.headers else ""
                    delay = float(ra) if ra.isdigit() else min(30.0, 3.0 * (attempt + 1))
                else:
                    delay = min(20.0, 1.5 * (attempt + 1))
                time.sleep(delay + random.uniform(0.1, 0.6))

    raise RuntimeError(f"SiliconFlow request failed after {retries + 1} attempts: {last_err}")


# Bind frozen callers to the protocol-matched SiliconFlow transport without altering src/sql_disambig/
llm_client.chat_completion = sf_chat_completion
b.chat_completion = sf_chat_completion
r.chat_completion = sf_chat_completion


def set_keep_awake(enable: bool) -> None:
    """Prevent Windows automatic sleep while the batch job is active."""
    try:
        flags = 0x80000001 if enable else 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def evaluate(item, schema, key):
    i, name, q, evidence = (item[k] for k in ("question_id", "db_id", "question", "evidence"))
    path = OUT / "verified_parts" / f"q_{i}.json"
    if path.exists():
        row = r.load_json(path)
        assert row["question_id"] == i and row["question"] == q and len(row["arms"]) == 14
        return row
    db = r.resolve_db_path(name)
    r.set_request_directory(OUT / "calls" / str(i))

    def call(messages):
        return sf_chat_completion(*API, messages, api_key=key)["content"]

    direct = b.run_direct(schema, q, *API, key)
    sc = b.run_self_consistency(db, schema, q, *API, k=4, api_key=key, first_sql=direct["sql"])
    arms = dict(direct=direct, sc=sc)

    # Bind the frozen text baseline to the Stage-2 simulator in a thread-local namespace.
    def simulator(endpoint, model, question, definitions, ask, **kwargs):
        turn = r.simulate(call, question, definitions, ask)
        return {k: v for k, v in turn.items() if k != "question"}

    fn = b.run_text_only_clarify
    clarify = FunctionType(fn.__code__, dict(vars(b), simulate_user_reply=simulator),
                           fn.__name__, fn.__defaults__)
    text = clarify(schema, q, evidence, *API, key, direct["sql"], sc["sql"])
    if text["turns"] and text["dialogue"][0]["valid"]:
        res = r.safe_execute(db, text["sql"], max_steps=60000)
        if not res["ok"] or r.is_empty_or_null_result(res["rows"]):
            text["sql"] = sc["sql"]
    arms["text_clarify"] = text

    def align(sql):
        return r.align_sql_literal_case(name, sql, db)[0]

    def interact(suffix, context="", entries=None):
        base = arms["sc" + suffix]
        sql = base["sql"]
        case = suffix.endswith("_case")
        pool = (r.plan_with_dict(db, name, base, q, schema, entries) if suffix
                else v21.plan(db, base, q, schema))
        reuse = case and arms["v21_rag"]["turns"]
        if pool["ask"] and not reuse:
            report = r.cluster_and_diff_hypotheses(
                db, pool["sqls"], False, True, pool["probes"])["ast_diff_report"]
            prompt_schema = schema + ("\n\n" + context if context else "")
            ask = v21.ask_question(call, prompt_schema, q, pool, report)
            turn = r.simulate(call, q, evidence, ask)
        for method in ("v21", "v21_soft"):
            guarded = method == "v21"
            pred, reason, dialogue = sql, "default", []
            if pool["ask"]:
                if reuse:
                    old = arms[method + "_rag"]
                    turn = old["dialogue"][0]
                    pred = align(old["sql"]) if turn["valid_reply"] else sql
                    reason = old["stop_reason"]
                elif suffix:
                    pred, reason = r.resolve_with_dict(
                        call, db, schema, q, context, sql, pool, report, turn,
                        guarded=guarded, db_id=name, align_case=case)
                else:
                    pred, reason = v21.resolve(call, db, schema, q, sql, pool,
                                               report, turn, guarded=guarded)
                dialogue = [turn]
            arms[method + suffix] = dict(sql=pred, turns=len(dialogue), dialogue=dialogue,
                                         stop_reason=reason, initial_pool=pool)

    interact("")
    info = r.retrieve_and_check_passthrough(name, q, prior_sc_samples=sc["samples"], top_k=6)
    ctx = info["dict_context"]
    assert info["passthrough"] == (ctx == "")
    if not ctx:
        for method in ("direct", "sc", "v21", "v21_soft"):
            arms[method + "_rag"] = arms[method].copy()
    else:
        first = r.extract_sql(call(b.sql_gen_messages(schema, q, ctx)))
        arms["direct_rag"] = dict(sql=first, turns=0)
        arms["sc_rag"] = b.run_self_consistency(
            db, schema, q, *API, k=4, api_key=key, first_sql=first, context=ctx)
        interact("_rag", ctx, info["entries"])
    samples = list(map(align, arms["sc_rag"]["samples"]))
    arms["direct_rag_case"] = dict(sql=samples[0], turns=0)
    arms["sc_rag_case"] = b.run_self_consistency(db, schema, q, *API, saved=samples)
    interact("_rag_case", ctx, info["entries"])
    arms["oracle"] = b.run_oracle(schema, q, evidence, *API, key)
    gold = r.safe_execute(db, item["SQL"], max_steps=60000)
    assert gold["ok"] and gold["rows"]
    grades = {}
    for method, arm in arms.items():
        if arm["turns"] and not arm["dialogue"][0]["valid_reply"]:
            assert arm["sql"] == arms[method.replace("v21_soft", "sc").replace(
                "v21", "sc").replace("text_clarify", "sc")]["sql"]
        if arm["sql"] not in grades:
            grades[arm["sql"]] = r.grade_prediction(db, arm["sql"], gold["rows"])
        arm.update(grades[arm["sql"]])
    row = dict(question_id=i, db_id=name, difficulty=item["difficulty"], question=q,
               gold_evidence=evidence, gold_sql=item["SQL"], arms=arms,
               rag_meta={k: v for k, v in info.items() if k != "entries"})
    r.save_json(path, row)
    return row


def evaluate_resilient(item, schema, key, rounds: int = 3):
    """Retry a question from its per-call cache if a transient network glitch occurs."""
    for attempt in range(rounds):
        try:
            return evaluate(item, schema, key)
        except RuntimeError as exc:
            if "Fatal HTTP" in str(exc) or attempt + 1 >= rounds:
                raise
            wait_s = 15 * (attempt + 1)
            print(
                f"[retry] q_{item['question_id']} transient error ({exc}); "
                f"sleeping {wait_s}s before resuming from cached calls...",
                flush=True,
            )
            time.sleep(wait_s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    _REQUEST_TIMEOUT = args.timeout
    assert verify()["holdout"]["count"] == 226
    rows = r.load_json(S / "holdout_set.json")
    target_rows = rows[:2] if args.pilot else rows
    total = len(rows)
    schemas = r.load_json(S.parent / "raw/schemas_sqlite.json")
    key = load_siliconflow_key()
    r.load_all_dictionaries()
    set_keep_awake(True)
    t0 = time.monotonic()
    try:
        ordered_records = [None] * len(target_rows)
        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            future_to_idx = {
                workers.submit(evaluate_resilient, item, schemas[item["db_id"]], key): idx
                for idx, item in enumerate(target_rows)
            }
            for fut in as_completed(future_to_idx):
                idx = future_to_idx[fut]
                row = fut.result()
                ordered_records[idx] = row
                done += 1
                elapsed_min = (time.monotonic() - t0) / 60.0
                rate = done / elapsed_min if elapsed_min > 0 else 0.0
                eta_min = (len(target_rows) - done) / rate if rate > 0 else 0.0
                stamp = time.strftime("%H:%M:%S")
                print(
                    f"[{stamp}] Verified {done}/{len(target_rows)} "
                    f"(q_{row['question_id']}, elapsed={elapsed_min:.1f}m, ETA={eta_min:.1f}m)",
                    flush=True,
                )
        assert all(rec is not None for rec in ordered_records)
        if not args.pilot:
            assert len(ordered_records) == 226
            assert [rec["question_id"] for rec in ordered_records] == [q["question_id"] for q in rows]
            r.save_json(OUT / "records.json", ordered_records)
    finally:
        set_keep_awake(False)
