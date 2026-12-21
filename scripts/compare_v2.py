"""Validate paired checkpoints and generate the V1/V2 diagnostic report."""
import json
from collections import Counter
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
MAIN = ROOT / "test_qwen38_v2"
SWITCHES = ("no_clarify", "no_conservative", "no_equiv_gate", "no_ast_diff")


def load(name):
    rows = json.loads((ROOT / name / "records.json").read_bytes())
    assert len(rows) == len({r["question_id"] for r in rows}) == 240
    return {r["question_id"]: r for r in rows}


def paired(a, b):
    wins = sum(a[i]["ex"] > b[i]["ex"] for i in a)
    losses = sum(a[i]["ex"] < b[i]["ex"] for i in a)
    n = wins + losses
    p = min(1., 2 * sum(comb(n, j) for j in range(min(wins, losses)+1)) / 2**n)
    return f"{wins} | {losses} | {p:.6f}"


def compare():
    old, new = load("test_qwen38_main"), load(MAIN.name)
    ablations = {k: load("test_v2_ablate_"+k) for k in SWITCHES}
    for other in [old, *ablations.values()]:
        assert other.keys() == new.keys()
        for i, row in new.items():
            for field in ("question", "db_id", "gold_evidence", "gold_sql", "difficulty"):
                assert row[field] == other[i][field]
    for i, row in new.items():
        a, b = row["arms"], old[i]["arms"]
        g, o = a["grounded_sc"], a["ours"]
        assert a["direct"] == b["direct"] and a["oracle"] == b["oracle"]
        assert a["sc"]["samples"] == b["sc"]["samples"]
        assert o["initial_pool"]["sqls"] == g["samples"]
        for k in ("ours", "text_clarify"):
            if any(not d["valid"] for d in a[k].get("dialogue", [])):
                assert a[k]["sql"] == g["sql"]
        if not o["turns"]:
            assert o["sql"] == g["sql"]
        for k, group in ablations.items():
            item = group[i]["arms"]["ours"]
            assert item["initial_pool"] == o["initial_pool"]
            if k == "no_clarify":
                assert not item["turns"] and item["sql"] == g["sql"] and item["ex"] == g["ex"]
            if k == "no_conservative":
                assert item["dialogue"] == o["dialogue"]
            if k == "no_equiv_gate":
                assert item["turns"] and (not o["turns"] or item == o)
            if k == "no_ast_diff":
                assert item["turns"] == o["turns"]
    groups = {}
    for version, rows in (("V1", old), ("V2", new)):
        for arm in next(iter(rows.values()))["arms"]:
            groups[version+" "+arm] = {i: r["arms"][arm] for i, r in rows.items()}
    for k, rows in ablations.items():
        groups[k] = {i: r["arms"]["ours"] for i, r in rows.items()}
    lines = ["# V1 → V2 同题配对改进验证", "",
             "本表使用原 240 题诊断集。V2 依据 V1 失败案例设计，结果不能作为独立留出集上的泛化证明。"
             "EX 沿用仓库原库执行判分，最多取 2,000 行，按去重结果集比较。追问率为至少追问一次的题目占比。",
             "", "| 版本与方法 | 正确数 | EX | 追问题数 | 追问率 |", "|---|---:|---:|---:|---:|"]
    for label, group in groups.items():
        correct = sum(a["ex"] for a in group.values())
        asks = sum(bool(a["turns"]) for a in group.values())
        lines.append(f"| {label} | {correct} | {correct/240:.2%} | {asks} | {asks/240:.2%} |")
    lines += ["", "## 配对结果", "", "修对和改错均以右侧对照为起点。双侧精确 McNemar 检验仅使用判分不一致的题目，无不一致时记 p=1。未做多重校正，同库题目可能相关。",
              "", "| 方法 | 对照 | 修对 | 改错 | p |", "|---|---|---:|---:|---:|"]
    pairs = [("V1 ours", "V1 sc"), ("V2 sc", "V1 sc"), ("V2 text_clarify", "V1 text_clarify")]
    pairs += [("V2 ours", k) for k in ["V1 ours", "V2 direct", "V2 sc", "V2 grounded_sc", "V2 text_clarify", *SWITCHES]]
    for a, b in pairs:
        lines.append(f"| {a} | {b} | {paired(groups[a], groups[b])} |")
    ours = groups["V2 ours"]
    lines += ["", "## 复用与审核", "",
              "Direct、Oracle 经复判直接复用。SC 用 V1 四条样本离线重算。Grounded SC 和 Ours 共用四条接地样本，探针零票。"
              "关追问等于 Grounded SC，关保守更新仅对有效回复重裁决，关等价门仅补追问零轮题，关 AST 差分保留相同候选和门控。"
              "Text Clarify 零轮使用 Direct，两种追问组的无效回复均回退 Grounded SC。",
              "", f"Ours 各决策次数为 {dict(Counter(a['stop_reason'] for a in ours.values()))}。"]
    audit = json.loads((MAIN / "audit_summary.json").read_bytes())
    lines += ["", f"主实验共 {audit['turns']} 轮，拦截 {audit['blocked']} 轮，有效 {audit['valid']} 轮。"
              "自动标记不能直接解释为误杀率。拦截前回复仅保存在本地。",
              "", "## V1 相对 Direct 改错题复查", "",
              "| 题号 | V1 Ours | V2 SC | Grounded SC | V2 Ours | 轮次 | 决策 |",
              "|---:|---:|---:|---:|---:|---:|---|"]
    for i in sorted(ours):
        if groups["V1 direct"][i]["ex"] > groups["V1 ours"][i]["ex"]:
            a = ours[i]
            lines.append(f"| {i} | 0 | {groups['V2 sc'][i]['ex']} | {groups['V2 grounded_sc'][i]['ex']} | "
                         f"{a['ex']} | {a['turns']} | {a['stop_reason']} |")
    report = MAIN / "COMPARISON_V1_VS_V2.md"
    marker = "## 本次运行复核"
    if report.exists():
        previous = report.read_text(encoding="utf-8")
        tables, sep, notes = previous.partition(marker)
        if sep and tables.strip() == "\n".join(lines).strip():
            lines.extend(["", marker + notes.rstrip()])
    report.write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    compare()
