"""Render paired EX, clarification, and timing figures from experiment directories."""
import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

from analyze_results import analyze

LABELS = {"direct": "直接生成", "sc": "自一致投票", "grounded_sc": "接地投票", "text_clarify": "文本追问",
          "ours": "执行引导消歧", "oracle": "完整口径"}
COLORS = ["#61748A", "#4C8DB5", "#9E526B", "#BD762C", "#007D70", "#7155A4"]
AMB = {"COLUMN_MAPPING": "列映射", "VALUE_OR_THRESHOLD": "取值与阈值",
       "FORMULA_OR_AGGREGATION": "公式与聚合", "JOIN_OR_SCOPE": "连接与范围"}


def configure():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    options = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC"]
    available = [f for f in options if f in fonts]
    if not available:
        raise RuntimeError("Install Microsoft YaHei, SimHei or Noto Sans CJK SC")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": available + ["DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 11, "axes.titlepad": 16,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.edgecolor": "#A4B0BC", "text.color": "#18334B",
                         "axes.axisbelow": True, "grid.color": "#DFE6EC"})


def panel(title, cols=2):
    fig, axes = plt.subplots(1, cols, figsize=(13, 5.6), layout="constrained")
    fig.suptitle(title, fontsize=17, fontweight="bold")
    for ax in fig.axes:
        ax.grid(axis="y")
        ax.tick_params(length=0, pad=7)
    return fig, axes


def bars(ax, names, values, title, percent=True):
    ax.set_title(title)
    if all(v is None for v in values):
        ax.text(.5, .5, "完整口径 EX 未高于直接生成，追回率无定义", ha="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    rects = ax.bar(names, values, color=COLORS, width=.64)
    ax.bar_label(rects, fmt="%.1f" if percent else "%d", padding=5)
    ax.margins(y=.22)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.axhline(0, color="#A4B0BC", lw=.7)


def save(fig, dest, name):
    fig.savefig(dest / name, dpi=300, facecolor="white")
    plt.close(fig)


def render(main, extra, benchmark, dest):
    configure()
    dest.mkdir(parents=True, exist_ok=True)
    records = json.loads((main / "records.json").read_bytes())
    stats = analyze(main / "records.json")["arms"]
    keys = [k for k in LABELS if k in stats]
    names = [LABELS[k] for k in keys]
    scores = [stats[k]["ex_pct"] for k in keys]
    tag = f"{main.name}  ·  {len(records)} 题"
    fig, (left, right) = panel(f"执行准确率与口径缺失追回率    |    {tag}")
    bars(left, names, scores, "执行准确率 EX")
    bars(right, names, [stats[k].get("gap_recovery_pct") for k in keys], "相对直接生成与完整口径的差距追回率")
    save(fig, dest, "fig1_main_comparison.png")

    fig, ax = panel(f"追问成本与执行准确率    |    {tag}", 1)
    for i, key in enumerate(keys):
        turns = stats[key]["avg_turns"]
        ax.scatter(turns, scores[i], color=COLORS[i], s=135, marker=["o", "s", "^", "D", "X", "P"][i],
                   label=f"{names[i]}    {turns:.2f} 轮    {scores[i]:.1f}%", alpha=.85)
    ax.set(xlabel="平均追问轮次", ylabel="执行准确率 EX", ylim=(0, min(110, max(scores) + 15)))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.margins(x=.12)
    ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    save(fig, dest, "fig2_turns_vs_accuracy.png")

    fig, (left, right) = panel(f"分难度表现与歧义类型    |    {tag}")
    levels = ["simple", "moderate", "challenging"]
    for i, key in enumerate(keys):
        groups = [[r["arms"][key]["ex"] for r in records if r["difficulty"].lower() == level] for level in levels]
        left.bar([j + (i-(len(keys)-1)/2)*.15 for j in range(3)], [100*mean(g) if g else float("nan") for g in groups],
                 width=.14, color=COLORS[i], label=names[i])
    left.set_xticks(range(3), [s.title() for s in levels])
    left.set_title("各难度执行准确率")
    left.yaxis.set_major_formatter(PercentFormatter(100))
    left.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False, fontsize=9)
    counts = [sum(kind in r["arms"]["ours"]["ambiguity_types"] for r in records) for kind in AMB]
    bars(right, list(AMB.values()), counts, "执行引导消歧触发题数（可多选）", False)
    save(fig, dest, "fig3_difficulty_and_ambiguity.png")

    fig, (left, right) = panel(f"模块消融与大表试跑耗时    |    {tag}")
    variants = {"完整方法": stats["ours"]["ex_pct"]}
    for run in extra:
        meta = json.loads((run / "meta.json").read_bytes())
        rows = json.loads((run / "records.json").read_bytes())
        if sorted(r["question_id"] for r in rows) != sorted(r["question_id"] for r in records):
            raise ValueError(f"Unpaired ablation: {run}")
        switches = {"no_conservative_update": "关保守更新", "no_mutator": "关变异", "no_equiv_gate": "关等价门",
                    "no_ast_diff": "关差分", "use_shadow_db": "抽样库"}
        active = [v for k, v in switches.items() if meta["ablations"].get(k)]
        if meta.get("max_turns") == 0:
            active.append("关闭追问")
        label = " + ".join(active) or run.name
        if label in variants:
            label = run.name
        variants[label] = 100*mean(r["arms"]["ours"]["ex"] for r in rows)
    bars(left, list(variants), list(variants.values()), "执行准确率" if extra else "执行准确率（未提供消融数据）")
    if benchmark:
        data = json.loads((benchmark / "summary.json").read_bytes())
        for offset, key, label, color in [(-.18, "full_ms", "原库", COLORS[0]), (.18, "shadow_ms", "抽样子库", COLORS[3])]:
            rects = right.bar([i+offset for i in range(len(data))], [s[key] for s in data.values()],
                              width=.34, label=label, color=color)
            right.bar_label(rects, fmt="%.2f", padding=4, fontsize=9)
        right.set_yscale("log")
        right.margins(y=.22)
        right.set_xticks(range(len(data)), [s.replace("_", "\n", 1) for s in data], fontsize=9)
        right.set_title("开发集基准 · 单次试跑均值（毫秒，对数轴，另计建库）")
        right.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.15))
    else:
        right.set_axis_off()
        right.text(.5, .5, "未提供大表基准数据", ha="center")
    save(fig, dest, "fig4_ablation_and_latency.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main", type=Path)
    parser.add_argument("runs", type=Path, nargs="*")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    ablations = [p for p in args.runs if (p / "records.json").exists()]
    timings = [p for p in args.runs if p not in ablations]
    if len(timings) > 1:
        parser.error("Only one benchmark directory is supported")
    render(args.main, ablations, timings[0] if timings else None, args.out or args.main / "figures")
