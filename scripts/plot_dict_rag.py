"""Validate 240-question Dictionary RAG invariants, render 300 DPI figures, and build quantitative tables."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from math import comb
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from extract_bird_dictionaries import audit_all_dictionaries  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "results"


def load_json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def mcnemar_exact(a: dict[int, dict[str, Any]], b: dict[int, dict[str, Any]]) -> tuple[int, int, float]:
    """Two-sided exact binomial McNemar test for `a` relative to baseline `b`."""
    w2r = sum(a[i]["ex"] > b[i]["ex"] for i in a)
    r2w = sum(a[i]["ex"] < b[i]["ex"] for i in a)
    n = w2r + r2w
    if n == 0:
        return 0, 0, 1.0
    p = min(1.0, 2.0 * sum(comb(n, j) for j in range(min(w2r, r2w) + 1)) / (2 ** n))
    return w2r, r2w, p


def configure_matplotlib() -> None:
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    options = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC"]
    available = [f for f in options if f in fonts]
    if not available:
        raise RuntimeError("Missing CJK font (Microsoft YaHei / SimHei)")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": available + ["DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 10.5,
        "axes.titlepad": 14,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#A4B0BC",
        "text.color": "#18334B",
        "axes.axisbelow": True,
        "grid.color": "#E3E9EF",
    })


def validate_and_collect(split: str = "test") -> dict[str, Any]:
    rag_dir = RESULTS_DIR / f"{split}_qwen38_dict_rag"
    v21_dir = RESULTS_DIR / f"{split}_qwen38_v2_1"
    rag_rows = {r["question_id"]: r for r in load_json(rag_dir / "records.json")}
    v21_rows = {r["question_id"]: r for r in load_json(v21_dir / "records.json")}

    expected_n = 240 if split == "test" else 30
    assert len(rag_rows) == len(v21_rows) == expected_n
    assert set(rag_rows) == set(v21_rows)

    if split == "test":
        soft_base_rows = {
            r["question_id"]: r["arms"]["ours"]
            for r in load_json(RESULTS_DIR / "test_v2_1_ablate_no_conservative" / "records.json")
        }
    else:
        from run_dict_rag import reconstruct_baseline_v21_soft
        schemas = load_json(PROJECT_ROOT / "data" / "raw" / "schemas_sqlite.json")
        soft_base_rows = {
            qid: json.loads(json.dumps(
                reconstruct_baseline_v21_soft(v21_rows[qid], schemas[v21_rows[qid]["db_id"]], v21_dir, None)
            ))
            for qid in v21_rows
        }

    passthrough_count = 0
    for qid, r in rag_rows.items():
        v = v21_rows[qid]
        sb = soft_base_rows[qid]
        for k in ("db_id", "difficulty", "question", "gold_sql", "gold_evidence"):
            assert r[k] == v[k], f"Metadata mismatch on Q{qid} field {k}"

        ra = r["arms"]
        va = v["arms"]
        assert ra["direct"] == va["direct"], f"Direct mismatch on Q{qid}"
        assert ra["oracle"] == va["oracle"], f"Oracle mismatch on Q{qid}"

        # Check SC+RAG sample pool integrity
        assert len(ra["sc_rag"]["samples"]) == 4
        assert ra["sc_rag"]["samples"][0] == ra["direct_rag"]["sql"]

        # Check V2.1+RAG and V2.1_soft+RAG invariants
        for arm_name in ("v21_rag", "v21_soft_rag"):
            arm = ra[arm_name]
            assert arm["initial_pool"]["sqls"] == ra["sc_rag"]["samples"]
            assert bool(arm["turns"]) == arm["initial_pool"]["ask"]
            if arm["turns"] == 0:
                assert arm["sql"] == ra["sc_rag"]["sql"], f"Zero-turn must equal sc_rag on Q{qid} {arm_name}"
            else:
                assert len(arm["dialogue"]) == 1
                if not arm["dialogue"][0]["valid_reply"]:
                    assert arm["sql"] == ra["sc_rag"]["sql"], f"Invalid reply failed to fall back to sc_rag on Q{qid} {arm_name}"
        assert ra["v21_rag"]["dialogue"] == ra["v21_soft_rag"]["dialogue"]

        # Strict check on zero-request pass-through questions
        if r["rag_meta"]["passthrough"]:
            passthrough_count += 1
            assert r["rag_meta"]["dict_context"] == ""
            assert r["rag_meta"]["matched_fields"] == []
            assert ra["direct_rag"] == va["direct"]
            assert ra["sc_rag"] == va["sc"]
            assert ra["v21_rag"] == va["ours"]
            assert ra["v21_soft_rag"] == sb

    print(
        f"[ASSERTIONS PASSED] split={split}, N={expected_n}, "
        f"passthrough_exact_matches={passthrough_count}, "
        f"rag_triggered={expected_n - passthrough_count}, "
        f"100% invalid-reply fallback to sc_rag verified."
    )

    groups: dict[str, dict[int, dict[str, Any]]] = {
        "direct": {i: v21_rows[i]["arms"]["direct"] for i in rag_rows},
        "direct_rag": {i: rag_rows[i]["arms"]["direct_rag"] for i in rag_rows},
        "sc": {i: v21_rows[i]["arms"]["sc"] for i in rag_rows},
        "sc_rag": {i: rag_rows[i]["arms"]["sc_rag"] for i in rag_rows},
        "v21": {i: v21_rows[i]["arms"]["ours"] for i in rag_rows},
        "v21_rag": {i: rag_rows[i]["arms"]["v21_rag"] for i in rag_rows},
        "v21_soft": {i: soft_base_rows[i] for i in rag_rows},
        "v21_soft_rag": {i: rag_rows[i]["arms"]["v21_soft_rag"] for i in rag_rows},
        "oracle": {i: v21_rows[i]["arms"]["oracle"] for i in rag_rows},
    }
    return {
        "split": split,
        "n": expected_n,
        "rag_dir": rag_dir,
        "rag_rows": rag_rows,
        "v21_rows": v21_rows,
        "soft_base_rows": soft_base_rows,
        "groups": groups,
    }


def render_figures(bundle: dict[str, Any]) -> Path:
    configure_matplotlib()
    dest = bundle["rag_dir"] / "figures"
    dest.mkdir(parents=True, exist_ok=True)

    n = bundle["n"]
    groups = bundle["groups"]
    rag_rows = bundle["rag_rows"]
    v21_rows = bundle["v21_rows"]

    direct_c = sum(x["ex"] for x in groups["direct"].values())
    oracle_c = sum(x["ex"] for x in groups["oracle"].values())
    gap = max(oracle_c - direct_c, 1)

    ordered = [
        ("direct", "Direct", "#7E8D9E"),
        ("direct_rag", "Direct\n+RAG", "#3B7DDD"),
        ("sc", "纯净 SC", "#6C7A89"),
        ("sc_rag", "SC\n+RAG", "#2B90D9"),
        ("v21", "V2.1\n硬护栏", "#5B7065"),
        ("v21_rag", "V2.1+RAG\n硬护栏", "#00897B"),
        ("v21_soft", "V2.1\n软约束", "#8D6E63"),
        ("v21_soft_rag", "V2.1+RAG\n软约束", "#D96B27"),
        ("oracle", "Oracle\n完整口径", "#6A4C93"),
    ]

    # Figure 1: 2x2 Orthogonal Accuracy (EX%) and Gap Recovery (%)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.8), layout="constrained")
    fig.suptitle(f"无字典 vs 官方数据字典 RAG 正交主实验对比（{bundle['split']} 集 · N={n}）", fontsize=16, fontweight="bold")
    names = [lbl for _, lbl, _ in ordered]
    colors = [c for _, _, c in ordered]
    ex_vals = [100.0 * sum(x["ex"] for x in groups[k].values()) / n for k, _, _ in ordered]
    rec_vals = [100.0 * (sum(x["ex"] for x in groups[k].values()) - direct_c) / gap for k, _, _ in ordered]

    for ax, vals, title, ylim_pad in [
        (ax1, ex_vals, "执行准确率 EX (%)", 14),
        (ax2, rec_vals, "相对 Direct → Oracle 的口径差距追回率 (%)", 18),
    ]:
        ax.grid(axis="y")
        ax.tick_params(length=0, pad=6)
        rects = ax.bar(range(len(ordered)), vals, color=colors, width=0.66)
        ax.set_xticks(range(len(ordered)), names, fontsize=9.2)
        ax.bar_label(rects, fmt="%.1f%%", padding=4, fontsize=8.8)
        ax.set_title(title, fontsize=12.5, fontweight="bold")
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.set_ylim(min(0.0, min(vals) - 5), max(vals) + ylim_pad)
        ax.axhline(0, color="#A4B0BC", lw=0.8)
    fig.savefig(dest / "fig1_orthogonal_ex_and_recovery.png", dpi=300, facecolor="white")
    plt.close(fig)

    # Figure 2: Clarification Rate (%) vs Execution Accuracy (%) Pareto Frontier
    fig, ax = plt.subplots(1, 1, figsize=(10.6, 5.8), layout="constrained")
    fig.suptitle(f"交互打扰率与执行准确率帕累托前沿推移（N={n}）", fontsize=15.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.65)
    pts = {}
    markers = {
        "direct": "o", "direct_rag": "o",
        "sc": "s", "sc_rag": "s",
        "v21": "^", "v21_rag": "^",
        "v21_soft": "D", "v21_soft_rag": "D",
        "oracle": "*",
    }
    for k, lbl, col in ordered:
        ask_pct = 100.0 * sum(x["turns"] > 0 for x in groups[k].values()) / n
        ex_pct = 100.0 * sum(x["ex"] for x in groups[k].values()) / n
        pts[k] = (ask_pct, ex_pct)
        clean_lbl = lbl.replace("\n", " ")
        ax.scatter(
            ask_pct, ex_pct, color=col, s=190 if k == "oracle" else 135,
            marker=markers[k], zorder=4,
            label=f"{clean_lbl}  ({ask_pct:.1f}% 追问, {ex_pct:.2f}% EX)",
        )

    for src, dst, col in [
        ("direct", "direct_rag", "#3B7DDD"),
        ("sc", "sc_rag", "#2B90D9"),
        ("v21", "v21_rag", "#00897B"),
        ("v21_soft", "v21_soft_rag", "#D96B27"),
    ]:
        x0, y0 = pts[src]
        x1, y1 = pts[dst]
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.9, shrinkA=8, shrinkB=8),
            zorder=3,
        )

    ax.set_xlabel("追问触发率 (%)", fontsize=11.5)
    ax.set_ylabel("执行准确率 EX (%)", fontsize=11.5)
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.margins(x=0.12, y=0.16)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9.8)
    fig.savefig(dest / "fig2_clarification_vs_accuracy_frontier.png", dpi=300, facecolor="white")
    plt.close(fig)

    # Figure 3: Per-Database EX Comparison across all 11 BIRD Mini-Dev Databases
    dbs = sorted({r["db_id"] for r in rag_rows.values()})
    fig, ax = plt.subplots(1, 1, figsize=(15.0, 6.4), layout="constrained")
    fig.suptitle(f"11 个行业数据库分库执行准确率对比（N={n}）", fontsize=15.5, fontweight="bold")
    ax.grid(axis="y")
    ax.tick_params(length=0, pad=6)
    db_series = [
        ("sc", "纯净 SC", "#8FA0B0"),
        ("v21", "V2.1 硬护栏", "#52796F"),
        ("sc_rag", "SC+RAG", "#2B90D9"),
        ("v21_rag", "V2.1+RAG 硬护栏", "#00897B"),
        ("v21_soft_rag", "V2.1+RAG 软约束", "#D96B27"),
    ]
    width = 0.16
    for idx, (k, lbl, col) in enumerate(db_series):
        offset = (idx - (len(db_series) - 1) / 2) * (width + 0.01)
        vals = []
        for db in dbs:
            qids = [i for i, r in rag_rows.items() if r["db_id"] == db]
            vals.append(100.0 * sum(groups[k][i]["ex"] for i in qids) / len(qids))
        ax.bar([j + offset for j in range(len(dbs))], vals, width=width, color=col, label=lbl)
    ax.set_xticks(range(len(dbs)), [d.replace("_", "\n") for d in dbs], fontsize=9.0)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set_ylim(0, 108)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.11), frameon=False, fontsize=10)
    fig.savefig(dest / "fig3_per_database_ex_lift.png", dpi=300, facecolor="white")
    plt.close(fig)

    # Figure 4: Difficulty Breakdown & Two-Level Gate Turn Allocation
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.4, 5.6), layout="constrained")
    fig.suptitle(f"分难度准确率与两级消歧门控职责划分（N={n}）", fontsize=15.5, fontweight="bold")
    levels = ["simple", "moderate", "challenging"]
    lvl_labels = ["Simple", "Moderate", "Challenging"]
    diff_series = [
        ("direct", "Direct", "#8FA0B0"),
        ("sc", "纯净 SC", "#64748B"),
        ("v21", "V2.1 硬护栏", "#52796F"),
        ("sc_rag", "SC+RAG", "#2B90D9"),
        ("v21_rag", "V2.1+RAG 硬护栏", "#00897B"),
        ("v21_soft_rag", "V2.1+RAG 软约束", "#D96B27"),
    ]
    ax_l.grid(axis="y")
    ax_l.tick_params(length=0, pad=6)
    w_d = 0.13
    for idx, (k, lbl, col) in enumerate(diff_series):
        offset = (idx - (len(diff_series) - 1) / 2) * (w_d + 0.01)
        vals = []
        for lv in levels:
            qids = [i for i, r in rag_rows.items() if r["difficulty"].lower() == lv]
            vals.append(100.0 * sum(groups[k][i]["ex"] for i in qids) / max(len(qids), 1))
        ax_l.bar([j + offset for j in range(3)], vals, width=w_d, color=col, label=lbl)
    ax_l.set_xticks(range(3), lvl_labels, fontsize=10.5)
    ax_l.set_title("三个难度等级执行准确率 (%)", fontsize=12.5, fontweight="bold")
    ax_l.yaxis.set_major_formatter(PercentFormatter(100))
    ax_l.set_ylim(0, 105)
    ax_l.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.11), frameon=False, fontsize=9)

    # Right panel: Gate & Audit breakdown comparing V2.1 No-Dict vs V2.1+RAG
    ax_r.grid(axis="y")
    ax_r.tick_params(length=0, pad=6)

    def funnel_counts(arm_dict: dict[int, dict[str, Any]]) -> list[int]:
        no_ask = sum(x["turns"] == 0 for x in arm_dict.values())
        asked = [x["dialogue"][0] for x in arm_dict.values() if x["turns"] > 0]
        valid = sum(bool(d["valid_reply"]) for d in asked)
        refused = sum(bool(d["refused"]) and not bool(d["valid_reply"]) for d in asked)
        blocked = len(asked) - valid - refused
        return [no_ask, valid, refused, blocked]

    cats = ["首级放行\n(0 追问)", "二级追问\n有效回复", "二级追问\n无依据拒答", "二级追问\n护栏拦截"]
    c_v21 = funnel_counts(groups["v21"])
    c_rag = funnel_counts(groups["v21_rag"])
    r1 = ax_r.bar([i - 0.18 for i in range(4)], c_v21, width=0.34, color="#64748B", label="无字典 V2.1")
    r2 = ax_r.bar([i + 0.18 for i in range(4)], c_rag, width=0.34, color="#00897B", label="V2.1+RAG")
    ax_r.bar_label(r1, fmt="%d", padding=4, fontsize=9.5)
    ax_r.bar_label(r2, fmt="%d", padding=4, fontsize=9.5)
    ax_r.set_xticks(range(4), cats, fontsize=9.8)
    ax_r.set_title("两级门控放行与模拟器审核题数对比", fontsize=12.5, fontweight="bold")
    ax_r.margins(y=0.2)
    ax_r.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.11), frameon=False, fontsize=10)

    fig.savefig(dest / "fig4_difficulty_and_two_level_gate.png", dpi=300, facecolor="white")
    plt.close(fig)
    return dest


def build_paired_summary(bundle: dict[str, Any]) -> dict[str, Any]:
    """Build lightweight commit-safe aggregate JSON summary (`paired_summary.json`)."""
    n = bundle["n"]
    groups = bundle["groups"]
    rag_rows = bundle["rag_rows"]
    v21_rows = bundle["v21_rows"]

    direct_c = sum(x["ex"] for x in groups["direct"].values())
    oracle_c = sum(x["ex"] for x in groups["oracle"].values())
    gap = oracle_c - direct_c

    arm_labels = [
        ("direct", "Direct (无字典)"),
        ("direct_rag", "Direct+RAG"),
        ("sc", "纯净 SC (无字典)"),
        ("sc_rag", "SC+RAG"),
        ("v21", "V2.1 硬护栏 (无字典)"),
        ("v21_rag", "V2.1+RAG 硬护栏"),
        ("v21_soft", "V2.1 软约束 (无字典)"),
        ("v21_soft_rag", "V2.1+RAG 软约束"),
        ("oracle", "Oracle (完整口径上限)"),
    ]

    orthogonal_table = []
    for key, label in arm_labels:
        g = groups[key]
        c = sum(x["ex"] for x in g.values())
        ok = sum(int(bool(x["exec_ok"])) for x in g.values())
        asks = sum(x["turns"] > 0 for x in g.values())
        rec = round(100.0 * (c - direct_c) / gap, 2) if gap > 0 else None
        orthogonal_table.append({
            "key": key,
            "label": label,
            "correct": c,
            "total": n,
            "ex_pct": round(100.0 * c / n, 2),
            "exec_valid_pct": round(100.0 * ok / n, 2),
            "ask_count": asks,
            "ask_pct": round(100.0 * asks / n, 2),
            "gap_recovery_pct": rec,
        })

    # Statistical tests
    test_targets = ["direct_rag", "sc_rag", "v21_rag", "v21_soft_rag"]
    baselines_map = {
        "direct": "Direct",
        "sc": "纯净 SC",
        "sc_rag": "SC+RAG",
        "v21": "V2.1 硬护栏",
        "v21_soft": "V2.1 软约束",
    }
    mcnemar_table = []
    for t in test_targets:
        row_stat: dict[str, Any] = {"arm": t}
        for b_key, b_lbl in baselines_map.items():
            w2r, r2w, p = mcnemar_exact(groups[t], groups[b_key])
            row_stat[b_key] = {"w_to_r": w2r, "r_to_w": r2w, "p_value": round(p, 6)}
        mcnemar_table.append(row_stat)

    # Gate transition breakdown (V2.1 No-Dict vs V2.1+RAG)
    asked_before = {i for i, x in groups["v21"].items() if x["turns"] > 0}
    asked_after = {i for i, x in groups["v21_rag"].items() if x["turns"] > 0}
    saved_asks = sorted(asked_before - asked_after)
    retained_asks = sorted(asked_before & asked_after)
    added_asks = sorted(asked_after - asked_before)

    dict_self_disambig_qids = sorted(
        i for i, r in rag_rows.items()
        if r["arms"]["v21_rag"].get("initial_pool", {}).get("dict_resolved_risks")
    )
    saved_by_reason = Counter()
    for i in saved_asks:
        old_pool = v21_rows[i]["arms"]["ours"].get("initial_pool", {})
        new_pool = rag_rows[i]["arms"]["v21_rag"].get("initial_pool", {})
        if new_pool.get("dict_resolved_risks"):
            saved_by_reason["level1_dict_code_resolved"] += 1
        elif max(v21_rows[i]["arms"]["sc"].get("votes") or [0]) <= 2 and max(rag_rows[i]["arms"]["sc_rag"].get("votes") or [0]) >= 3:
            saved_by_reason["rag_consensus_strengthened_to_3plus"] += 1
        else:
            saved_by_reason["risk_eliminated_in_new_sql"] += 1

    # Audit funnel
    funnel = {}
    for label, arm_dict, base_sc_dict in [
        ("无字典 V2.1 (硬护栏)", groups["v21"], groups["sc"]),
        ("无字典 V2.1 (软约束)", groups["v21_soft"], groups["sc"]),
        ("V2.1+RAG (硬护栏)", groups["v21_rag"], groups["sc_rag"]),
        ("V2.1+RAG (软约束)", groups["v21_soft_rag"], groups["sc_rag"]),
    ]:
        asked_ids = [i for i, x in arm_dict.items() if x["turns"] > 0]
        ds = [arm_dict[i]["dialogue"][0] for i in asked_ids]
        valid = sum(bool(d["valid_reply"]) for d in ds)
        refused = sum(bool(d["refused"]) and not bool(d["valid_reply"]) for d in ds)
        blocked = len(ds) - valid - refused
        edits = sum(arm_dict[i]["sql"] != base_sc_dict[i]["sql"] for i in asked_ids)
        funnel[label] = {
            "asked": len(ds),
            "refused": refused,
            "blocked": blocked,
            "valid": valid,
            "valid_pct": round(100.0 * valid / len(ds), 2) if ds else 0.0,
            "partial_reply": sum(bool(d.get("partial_reply")) for d in ds),
            "sql_leak": sum(bool(d.get("sql_leak")) for d in ds),
            "unsupported_fact": sum(bool(d.get("unsupported_fact")) for d in ds),
            "unsupported_direction": sum(bool(d.get("unsupported_direction")) for d in ds),
            "unrelated": sum(bool(d.get("unrelated")) for d in ds),
            "rewrites_vs_sc": edits,
            "stop_reasons": dict(Counter(arm_dict[i]["stop_reason"] for i in arm_dict)),
        }

    # By difficulty
    by_difficulty = {}
    for lv in ("simple", "moderate", "challenging"):
        qids = [i for i, r in rag_rows.items() if r["difficulty"].lower() == lv]
        by_difficulty[lv] = {
            "count": len(qids),
            "rag_hits": sum(not rag_rows[i]["rag_meta"]["passthrough"] for i in qids),
            **{
                k: {
                    "correct": sum(groups[k][i]["ex"] for i in qids),
                    "ex_pct": round(100.0 * sum(groups[k][i]["ex"] for i in qids) / len(qids), 2),
                }
                for k, _ in arm_labels
            },
        }

    # By database
    by_database = {}
    for db in sorted({r["db_id"] for r in rag_rows.values()}):
        qids = [i for i, r in rag_rows.items() if r["db_id"] == db]
        by_database[db] = {
            "count": len(qids),
            "rag_hits": sum(not rag_rows[i]["rag_meta"]["passthrough"] for i in qids),
            **{
                k: {
                    "correct": sum(groups[k][i]["ex"] for i in qids),
                    "ex_pct": round(100.0 * sum(groups[k][i]["ex"] for i in qids) / len(qids), 1),
                }
                for k, _ in arm_labels
            },
        }

    dict_audit = audit_all_dictionaries(PROJECT_ROOT / "data" / "dictionaries")
    dict_table = {
        db: {
            "csv_files": info["csv_files"],
            "total_csv_columns": info["total_csv_columns"],
            "incremental_high_value_columns": info["incremental_high_value_columns"],
            "with_value_description": info["with_value_description"],
            "truncated_or_richer_desc": info["truncated_or_richer_desc"],
            "encodings": info["encodings"],
        }
        for db, info in dict_audit["dbs"].items()
    }

    out = {
        "split": bundle["split"],
        "num_questions": n,
        "passthrough_questions": sum(r["rag_meta"]["passthrough"] for r in rag_rows.values()),
        "triggered_rag_questions": sum(not r["rag_meta"]["passthrough"] for r in rag_rows.values()),
        "trigger_breakdown": dict(Counter(r["rag_meta"]["trigger"] for r in rag_rows.values())),
        "dictionary_audit": {
            "totals": dict_audit["totals"],
            "by_db": dict_table,
        },
        "orthogonal_2x2": orthogonal_table,
        "mcnemar_tests": mcnemar_table,
        "gate_responsibility": {
            "asked_before": len(asked_before),
            "asked_after": len(asked_after),
            "net_turn_delta": len(asked_after) - len(asked_before),
            "saved_ask_count": len(saved_asks),
            "retained_ask_count": len(retained_asks),
            "added_ask_count": len(added_asks),
            "saved_by_reason": dict(saved_by_reason),
            "level1_dict_code_resolved_total_qids": len(dict_self_disambig_qids),
            "saved_ask_qids": saved_asks,
            "retained_ask_qids": retained_asks,
            "added_ask_qids": added_asks,
        },
        "audit_funnel": funnel,
        "by_difficulty": by_difficulty,
        "by_database": by_database,
    }
    save_json(bundle["rag_dir"] / "paired_summary.json", out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    args = parser.parse_args()

    bundle = validate_and_collect(args.split)
    fig_dir = render_figures(bundle)
    summary = build_paired_summary(bundle)
    print(f"Rendered 4 300-DPI figures to {fig_dir}")
    print("2x2 Orthogonal Summary:")
    for row in summary["orthogonal_2x2"]:
        print(
            f"  {row['label']:<22} | {row['correct']:>3}/{row['total']} ({row['ex_pct']:>6.2f}%) | "
            f"asks={row['ask_count']:>3} ({row['ask_pct']:>5.2f}%) | recovery={row['gap_recovery_pct']}%"
        )


if __name__ == "__main__":
    main()
