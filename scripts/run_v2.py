"""Run the fixed SJTU experiment sequentially, sharing the gateway budget."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from compare_v2 import MAIN, ROOT, SWITCHES
sys.path.insert(0, str(ROOT.parent / "src"))
from sql_disambig.llm_client import SJTU_ENDPOINT


def run(script, *args):
    subprocess.run([sys.executable, "-X", "utf8", "scripts/"+script+".py", *args],
                   cwd=ROOT.parent, check=True)


def experiment(name, split, *args):
    directory = ROOT / name
    run("run_experiment", "--model", "qwen3.8-27b", "--endpoint", SJTU_ENDPOINT,
        "--workers", "2", "--split", split, "--run-name", name, *args)
    run("analyze_results", directory / "records.json")
    run("audit_simulator", directory)
    return directory


def validate_dev(directory):
    rows = json.loads((directory / "records.json").read_bytes())
    assert len(rows) == 30
    asks = fixes = losses = 0
    for row in rows:
        a = row["arms"]
        g, o = a["grounded_sc"], a["ours"]
        assert o["initial_pool"]["sqls"] == g["samples"]
        asks += bool(o["turns"])
        fixes += o["ex"] > g["ex"]
        losses += o["ex"] < g["ex"]
        for k in ("ours", "text_clarify"):
            for pair in a[k].get("dialogue", []):
                assert "raw_reply" in pair
                assert pair["valid"] or a[k]["sql"] == g["sql"]
    print(f"Dev asks {asks}/30, fixes {fixes}, regressions {losses}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["dev", "test"], required=True)
    stage = parser.parse_args().stage
    key = ROOT.parent / ".env"
    if key.exists():
        for line in key.read_text(encoding="utf-8-sig").splitlines():
            if line.startswith("OPENAI_API_KEY="):
                os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip("'\"")
    if not os.environ.get("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY for SJTU")
    for name in ("SILICONFLOW_API_KEY", "DEEPSEEK_API_KEY"):
        os.environ.pop(name, None)
    dev = ROOT / "dev_qwen38_v2"
    if stage == "dev":
        experiment(dev.name, "dev")
        validate_dev(dev)
        return
    validate_dev(dev)
    experiment(MAIN.name, "test", "--reuse-v1", "results/test_qwen38_main")
    outputs = []
    for switch, flags in zip(SWITCHES, [("--max-turns", "0"), ("--no-conservative-update",),
                                       ("--no-equiv-gate",), ("--no-ast-diff",)], strict=True):
        time.sleep(6.2)
        outputs.append(experiment("test_v2_ablate_"+switch, "test", "--arms", "ours",
                                  "--reuse-hypotheses-from", "results/test_qwen38_v2", *flags))
    run("compare_v2")
    run("plot_figures", MAIN, *outputs, ROOT / "shadow_benchmark")


if __name__ == "__main__":
    main()
