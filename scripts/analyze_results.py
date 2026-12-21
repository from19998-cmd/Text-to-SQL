"""[Member E] Summarize paired execution accuracy, turn efficiency, and W->R / R->W transitions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def analyze(records_path: Path) -> dict:
    records = json.loads(records_path.read_text(encoding="utf-8"))
    if not records:
        raise ValueError("Empty records.json")

    arms = list(records[0]["arms"].keys())
    n = len(records)
    summary: dict = {"num_questions": n, "arms": {}}

    for arm in arms:
        correct = sum(r["arms"][arm]["ex"] for r in records)
        valid = sum(int(r["arms"][arm]["exec_ok"]) for r in records)
        turns = sum(r["arms"][arm]["turns"] for r in records)
        w2r = r2w = 0
        if "direct" in arms and arm != "direct":
            for r in records:
                d_ex = r["arms"]["direct"]["ex"]
                a_ex = r["arms"][arm]["ex"]
                if d_ex == 0 and a_ex == 1:
                    w2r += 1
                elif d_ex == 1 and a_ex == 0:
                    r2w += 1
        summary["arms"][arm] = {
            "correct": correct,
            "total": n,
            "ex_pct": round(100.0 * correct / n, 2),
            "exec_valid_pct": round(100.0 * valid / n, 2),
            "step_limit_hits": sum(r["arms"][arm].get("error") == "interrupted" for r in records),
            "empty_sql": sum(not r["arms"][arm].get("sql", "").strip() for r in records),
            "ask_pct": round(100 * sum(r["arms"][arm]["turns"] > 0 for r in records) / n, 2),
            "avg_turns": round(turns / n, 2),
            "w_to_r": w2r,
            "r_to_w": r2w,
        }

    if "direct" in summary["arms"] and "oracle" in summary["arms"]:
        low = summary["arms"]["direct"]["correct"]
        high = summary["arms"]["oracle"]["correct"]
        gap = high - low
        for arm in arms:
            rec = round(100.0 * (summary["arms"][arm]["correct"] - low) / gap, 1) if gap > 0 else None
            summary["arms"][arm]["gap_recovery_pct"] = rec

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="Path to results/<run_name>/records.json")
    args = parser.parse_args()

    summary = analyze(args.records)
    out_dir = args.records.parent
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "summary.csv"
    rows = [{"arm": k, **v} for k, v in summary["arms"].items()]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"| Arm | EX (%) | Correct / N | Avg Turns | W->R | R->W | Gap Recovery (%) |")
    print(f"|---|---:|---:|---:|---:|---:|---:|")
    for arm, st in summary["arms"].items():
        gr = st.get("gap_recovery_pct", "-")
        print(
            f"| `{arm}` | {st['ex_pct']:.2f}% | {st['correct']}/{st['total']} | "
            f"{st['avg_turns']:.2f} | {st['w_to_r']} | {st['r_to_w']} | {gr} |"
        )


if __name__ == "__main__":
    main()
