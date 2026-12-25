"""Aggregate only complete Stage-2 records, then compare with paired Stage 1."""
from collections import Counter
from statistics import mean
import re
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from audit_simulator import audit
from plot_dict_rag import mcnemar_exact, validate_and_collect
from run_holdout_blind import API, DEFAULT_WORKERS, OUT, S, FAMILY, r, verify

LEVELS = ["simple", "moderate", "challenging"]
BASES = ["direct", "sc", "sc_rag", "sc_rag_case"]
METHODS = ["direct", "sc", "text_clarify", "v21", "v21_soft",
           "direct_rag", "sc_rag", "v21_rag", "v21_soft_rag",
           "direct_rag_case", "sc_rag_case", "v21_rag_case", "v21_soft_rag_case", "oracle"]
FREEZE = "e5a6da5643a49c93474e8e3d5b747a08bcb1794f"


def stage_one():
    bundle = validate_and_collect()
    case = r.load_json(r.RESULTS_DIR / "test_qwen38_dict_rag_case_align/records.json")
    rows = []
    for row in case:
        i = row["question_id"]
        v = bundle["v21_rows"][i]
        assert row["question"] == v["question"] and row["gold_sql"] == v["gold_sql"]
        arms = {m: group[i] for m, group in bundle["groups"].items()}
        arms["text_clarify"] = v["arms"]["text_clarify"]
        arms.update({m + "_case": a for m, a in row["arms"].items() if m.endswith("_rag")})
        rows.append(dict(v, arms=arms))
    assert len(rows) == len({x["question_id"] for x in rows}) == 240
    return rows


def paired(rows, adjust=False):
    data = {m: {x["question_id"]: x["arms"][m] for x in rows} for m in METHODS}
    out = {}
    for b in BASES:
        for m in METHODS:
            if m == b:
                continue
            w, l, p = mcnemar_exact(data[m], data[b])
            out[m + "/" + b] = dict(w2r=w, r2w=l, p=p)
    if adjust:
        prev = 0
        for j, pair in enumerate(sorted((out[m + "/sc"] for m in FAMILY), key=lambda z: z["p"])):
            prev = pair["holm"] = min(1, max(prev, (len(FAMILY) - j) * pair["p"]))
    return out


def summarize(rows):
    def split(key):
        groups = {}
        for val in sorted({x[key] for x in rows}):
            group = [x["arms"] for x in rows if x[key] == val]
            groups[val] = dict(n=len(group), **{
                m: sum(a[m]["ex"] for a in group) for m in METHODS})
        return groups
    levels = split("difficulty")
    n = len(rows)
    stats = {}
    for m in METHODS:
        arms = [x["arms"][m] for x in rows]
        c = sum(a["ex"] for a in arms)
        t = sum(a["turns"] for a in arms)
        stats[m] = dict(correct=c, micro=c/n, macro=mean(levels[k][m]/levels[k]["n"] for k in LEVELS),
                        exec_rate=mean(a["exec_ok"] for a in arms), asked=t, ask_rate=t/n)
    d = stats["direct"]["correct"]
    gap = stats["oracle"]["correct"] - d
    for z in stats.values():
        z["recovery"] = (z["correct"] - d)/gap if gap else None
    return dict(n=n, overall=stats, difficulty=levels, db=split("db_id"))


def check(rows):
    gate = Counter()
    for x, q in zip(rows, r.load_json(S / "holdout_set.json"), strict=True):
        assert all(x[k] == q[k] for k in ("question_id", "question", "difficulty", "db_id"))
        assert x["gold_sql"] == q["SQL"] and x["gold_evidence"] == q["evidence"]
        a = x["arms"]
        assert set(a) == set(METHODS)
        if x["rag_meta"]["passthrough"]:
            gate["passthrough"] += 1
            for m in ("direct", "sc", "v21", "v21_soft"):
                assert a[m] == a[m + "_rag"]
        else:
            gate["retrieved"] += 1
        gate["ask_" + "".join(str(a[m]["turns"]) for m in
                               ("v21", "v21_rag", "v21_rag_case"))] += 1
        for s in ("", "_rag", "_rag_case"):
            sc = a["sc" + s]
            assert len(sc["samples"]) == 4 and sc["samples"][0] == a["direct" + s]["sql"]
            hard = a["v21" + s]
            assert hard["dialogue"] == a["v21_soft" + s]["dialogue"]
            assert bool(hard["turns"]) == hard["initial_pool"]["ask"]
            if hard["initial_pool"].get("dict_resolved_risks"):
                gate["resolved" + s] += 1
            for m in ["v21" + s, "v21_soft" + s] + ([] if s else ["text_clarify"]):
                arm = a[m]
                if not arm["turns"]:
                    assert arm["sql"] == (a["direct"] if m == "text_clarify" else sc)["sql"]
                elif not arm["dialogue"][0]["valid_reply"]:
                    assert arm["sql"] == sc["sql"]
                    gate["invalid_fallback"] += 1
    result = audit(rows)
    norm = lambda t: re.sub(r"\s+", "", t or "").lower().strip(";")
    gold = {x["question_id"]: norm(x["gold_sql"]) for x in rows}
    leaks = sum(gold[d["question_id"]] in norm(d["reply"]) for d in result["dialogues"])
    result.pop("dialogues")
    result.update(gate=dict(gate), full_sql_matches=leaks)
    assert not leaks
    return result


def figures(s, gate):
    dest = OUT / "figures"
    dest.mkdir(exist_ok=True)
    def save(fig, name):
        fig.savefig(dest / (name + ".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
    stats = s["overall"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), layout="constrained")
    for ax, keys in zip(axes, [("micro", "macro"), ("recovery",)]):
        for j, k in enumerate(keys):
            ax.barh([i + .36*j for i in range(len(METHODS))],
                    [100*stats[m][k] for m in METHODS], height=.34,
                    color=["#136880", "#e89949"][j], label=k)
        ax.set_yticks(range(len(METHODS)), METHODS)
        ax.invert_yaxis()
        ax.legend()
        ax.set_xlabel("EX (%)" if ax == axes[0] else "Direct to Oracle gap recovered (%)")
    save(fig, "01_accuracy")
    fig, ax = plt.subplots(figsize=(12, 7), layout="constrained")
    points = []
    for j, m in enumerate(METHODS[:-1]):
        x, y = [100*stats[m][k] for k in ("ask_rate", "micro")]
        points.append((x, y))
        ax.scatter(x, y, s=65, label=f"{j+1}  {m}")
    for x, y in set(points):
        ax.annotate(",".join(str(i+1) for i, p in enumerate(points) if p == (x, y)),
                    (x, y), xytext=(5, 2), textcoords="offset points")
    best = -1
    frontier = []
    for x, y in sorted(set(points), key=lambda p: (p[0], -p[1])):
        if y > best:
            frontier.append((x, y))
            best = y
    ax.plot(*zip(*frontier), "--", color="#136880")
    ax.legend(bbox_to_anchor=(1, 1))
    ax.set(xlabel="Questions asked (%)", ylabel="Micro EX (%)")
    save(fig, "02_frontier")
    for key, filename in [("db", "03_database"), ("difficulty", "04_difficulty")]:
        groups = s[key]
        labels = LEVELS if key == "difficulty" else list(groups)
        fig, ax = plt.subplots(figsize=(15, len(labels)*.55+3), layout="constrained")
        values = [[100*groups[k][m]/groups[k]["n"] for m in METHODS] for k in labels]
        ax.imshow(values, cmap="Blues", aspect="auto", vmin=0, vmax=100)
        ax.set_xticks(range(len(METHODS)), METHODS, rotation=35, ha="right")
        ax.set_yticks(range(len(labels)), [f"{k} ({groups[k]['n']})" for k in labels])
        for i, row in enumerate(values):
            for j, v in enumerate(row):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="white" if v>55 else "black")
        ax.set_title("Micro EX (%)" if key == "db" else
                     f"All {s['n']}  |  dictionary hits {gate['retrieved']}  |  bypass {gate['passthrough']}\n"
                     + "    ".join(f"{m} asks {stats[m]['asked']}" for m in ("v21","v21_rag","v21_rag_case")))
        save(fig, filename)


def report(stages, pairs, checks, manifest, blind):
    s = stages["blind"]
    lines = ["# Stage 2 独立盲测", "", f"冻结提交 `{FREEZE}`。496 道合格题按开发、诊断、盲测分别划分为 30、240、226 题。三者 ID 互斥，排除 518、701。逐文件 SHA256 已核对。", ""]
    def table(headers, rows):
        lines.extend(["", "|" + "|".join(headers) + "|", "|" + "---|"*len(headers)])
        lines.extend("|" + "|".join(map(str, row)) + "|" for row in rows)
        lines.append("")
    table(["集合", "题数", "SHA256"], [(k, manifest[k]["count"], manifest[k]["sha256"])
                                      for k in ("dev","test","holdout")])
    lines.extend(["## 盲测表现", "", "Micro 按题计，Macro 对三档 EX 等权。追回率等于相对 Direct 净增正确数除以 Oracle 相对 Direct 的净增正确数。Oracle 读取人工口径，仅作参照。"])
    table(["方法","正确","Micro EX","Macro EX","可执行","追问数","追问率","追回率"],
          [(m,z["correct"],f"{z['micro']:.2%}",f"{z['macro']:.2%}",f"{z['exec_rate']:.2%}",
            z["asked"],f"{z['ask_rate']:.2%}",f"{z['recovery']:.2%}") for m,z in s["overall"].items()])
    for field, title in [("difficulty","难度"), ("db","数据库")]:
        lines.append(f"## 按{title}拆分")
        table([title,"题数"]+METHODS, [[k,g["n"]]+[f"{g[m]} ({g[m]/g['n']:.1%})" for m in METHODS]
                                     for k,g in s[field].items()])
    lines.extend(["## 两级门控与审核", "", "ask 后三位依次表示纯净、字典、字典加对齐三组是否追问。无效回退按方法计，共享对话会重复计数。直通一致性和无效回复回退均通过逐题断言。"])
    table(["事件","计数"], sorted(checks["gate"].items()))
    fields = ["valid_reply","partial_reply","refused","sql_leak","unsupported_fact","unsupported_direction","unrelated"]
    table(["组别"]+fields, [[m]+[a[k] for k in fields] for m,a in checks["v21_by_arm"].items()])
    lines.append(f"标志可重叠。sql_leak 指原始回复触发筛查。交付回复完整标准 SQL 命中 {checks['full_sql_matches']}，独立 SQL 或别名候选 {checks['sql_or_alias_candidates']}，待核查标志共 {checks['review_required']} 条。")
    lines.extend(["", "## 跨阶段比较", "", "各列为正确数、Micro EX、Macro EX。诊断集参与方法开发，合并检验仅作描述。"])
    table(["方法","诊断 240","盲测 226","合并 466"],
          [[m]+[f"{z['correct']} · {z['micro']:.2%} · {z['macro']:.2%}" for z in
                 (t["overall"][m] for t in stages.values())] for m in METHODS])
    for m in FAMILY:
        def delta(stage, metric):
            t = stages[stage]["overall"]
            return 100*(t[m][metric]-t["sc"][metric])
        d, h = [delta(k,"micro") for k in ("diagnostic","blind")]
        direction = "两阶段均为正" if min(d,h)>0 else "未观察到两阶段均为正的增益"
        db = {k:g[m]-g["sc"] for k,g in s["db"].items()}
        lines.append(f"- {m} 相对 SC 的 Micro 差值为 {d:+.2f}、{h:+.2f} 个百分点，{direction}。盲测 Macro 差值 {delta('blind','macro'):+.2f} 个百分点，分库净变化介于 {min(db.values()):+d} 至 {max(db.values()):+d} 题。")
    lines.append("\n盲测 Moderate 占 159/226，Challenging 仅 11 题。难度构成与库内题型同时变化，不能将差异归因于单一因素。共享数据库也限制了独立性假设。")
    for stage, title in [("blind","独立盲测"),("combined","合并全集")]:
        lines.extend(["",f"## {title}配对检验","","从基线到实验组，按不一致题做双侧精确 McNemar。仅盲测预登记四项对 SC 的检验做 Holm 校正。"])
        table(["实验组 / 基线","W→R","R→W","原始 p","Holm p"],
              [[k,z["w2r"],z["r2w"],f"{z['p']:.6g}",format(z["holm"],".6g") if "holm" in z else "—"]
               for k,z in pairs[stage].items()])
    lines.extend(["## 个案", "", "按题号选取各类首例，比较纯净 SC 与软约束字典对齐组。"])
    for before, after, label in [(0,1,"修对"),(1,0,"回落"),(0,0,"未修对")]:
        for x in blind:
            a = x["arms"]
            z = a["v21_soft_rag_case"]
            if (a["sc"]["ex"],z["ex"]) == (before,after):
                path = " → ".join(str(a[m]["ex"]) for m in ["sc","sc_rag","v21_soft_rag","v21_soft_rag_case"])
                lines.extend(["",f"### {label} Q{x['question_id']} · {x['db_id']}","",x["question"],"",
                              f"SC → 字典投票 → 软约束追问策略 → 对齐的 EX 依次为 {path}。最终追问 {z['turns']} 次，停止原因为 {z['stop_reason']}。"])
                break
    (OUT/"FINAL_BLIND_TEST_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__ == "__main__":
    manifest = verify()
    blind = r.load_json(OUT/"records.json")
    assert len(blind) == 226
    subprocess.run([sys.executable, "-X", "utf8", str(S.parents[1]/"scripts/audit_simulator.py"), str(OUT)],
                   check=True)
    checks = check(blind)
    diagnostic = stage_one()
    combined = diagnostic + blind
    assert len({x["question_id"] for x in combined}) == 466
    groups = dict(diagnostic=diagnostic, blind=blind, combined=combined)
    stages = {k:summarize(v) for k,v in groups.items()}
    pairs = {k:paired(v,k=="blind") for k,v in groups.items()}
    for key, value in dict(summary=stages, paired_summary=pairs, audit_summary=checks,
                           meta=dict(freeze=FREEZE, manifest=manifest, endpoint=API[0], model=API[1],
                                     family=FAMILY, workers=DEFAULT_WORKERS, max_tokens=4096,
                                     thinking=False, k=4, top_k=6)).items():
        r.save_json(OUT/(key+".json"),value)
    figures(stages["blind"],checks["gate"])
    report(stages,pairs,checks,manifest,blind)
