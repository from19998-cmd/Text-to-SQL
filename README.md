# 基于执行等价聚类与抽象语法树差分的交互式 Text-to-SQL 语义消歧研究

《生成式人工智能及编程实践》2026 年秋学期课程大作业代码仓库（A 类 R1 垂直领域评测与交互消歧改进）。

选题说明与预实验结果详见：[Text-to-SQL主动消歧选题报告.md](Text-to-SQL主动消歧选题报告.md)。

---

## 一、仓库目录与五人模块分工

```text
├── src/sql_disambig/             # 正式实验核心 Python 包（五人解耦开发）
│   ├── dataset.py                # [成员 A] BIRD Mini-Dev (2025) 加载与 Dev/Test 分层切分
│   ├── simulator.py              # [成员 A] 防 SQL 泄露的 τ-bench 式模拟业务方（Ask-Only 协议）
│   ├── grounder.py               # [成员 B] 外键拓扑与低基数枚举/关键词单元格值探查
│   ├── ast_mutator.py            # [成员 B] 基于 sqlglot 的单字母枚举、去重与比例公式反事实探测
│   ├── shadow_db.py              # [成员 C] 面向大表的抽样内存子库（:memory:）构建器
│   ├── cluster_diff.py           # [成员 C] AST 预去重、试执行结果等价聚类与 4 类 AST 结构差分
│   ├── baselines.py              # [成员 D] Direct / Self-Consistency / 纯文本追问 / Oracle 对照组
│   ├── clarify_agent.py          # [成员 D] 执行驱动主动追问闭环（支持消融开关与多轮预算）
│   ├── executor.py               # [公共] 只读 SQLite 沙箱（带步数超时中止）与官方 EX 判分
│   └── llm_client.py             # [公共] 兼容硅基流动 / DeepSeek / OpenAI / 本地 llama-server 的客户端
├── scripts/
│   ├── download_bird_minidev.py  # 一键拉取 BIRD Mini-Dev (2025) 标注、Schema 与 SQLite 库并生成固定题单
│   ├── run_experiment.py         # [成员 E] 支持断点续跑的五组主实验、三组消融与抽样子库实验调度器
│   └── analyze_results.py        # [成员 E] 汇总 EX、平均追问轮次、口径追回率与修对/改错 (W->R / R->W)
├── disambig_poc/                 # 前期原型验真代码与 BIRD 实测原始问答记录（保留供复核）
├── text_to_sql_pilot/            # 早期 Chinook 静默语义错误基线预实验（保留供复核）
├── Text-to-SQL主动消歧选题报告.md  # 项目定稿选题报告
└── requirements.txt              # Python 依赖清单
```

> 注：`.sqlite` 数据库文件、`.gguf` 本地模型权重与 `.zip` 压缩包已在 `.gitignore` 中排除，不会上传至 GitHub。组员克隆仓库后运行下方数据脚本即可在本地自动拉取。

---

## 二、快速上手（3 步跑通）

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 拉取 BIRD Mini-Dev 数据库并生成固定题单

```bash
# 拉取核心业务数据库（或加 --all 拉取全部 11 个 SQLite 库），并生成 data/splits/{dev_set,test_set}.json
python scripts/download_bird_minidev.py --all
```

### 3. 运行实验与汇总指标

```bash
# 配置云端 API Key（以硅基流动为例，Windows PowerShell）：
$env:SILICONFLOW_API_KEY="sk-你的密钥"

# 在开发集（dev）上先跑 5 道题验证全套 5 组对照（带逐题断点缓存）：
python scripts/run_experiment.py --split dev --limit 5 --model Qwen/Qwen3.5-35B-A3B --run-name dev_smoke

# 输出 Markdown 与 CSV 指标对比表：
python scripts/analyze_results.py results/dev_smoke/records.json
```

---

## 三、消融实验与大表试跑开销测试命令

```bash
# 消融 1：关闭 AST 枚举/公式反事实探测
python scripts/run_experiment.py --split test --arms ours --no-mutator --run-name ablate_no_mutator

# 消融 2：关闭“结果一致零打扰”等价快通门
python scripts/run_experiment.py --split test --arms ours --no-equiv-gate --run-name ablate_no_equiv_gate

# 消融 3：关闭 sqlglot AST 差异摘要
python scripts/run_experiment.py --split test --arms ours --no-ast-diff --run-name ablate_no_ast_diff

# 大表耗时测试：启用内存抽样子库试跑
python scripts/run_experiment.py --split test --arms ours --use-shadow-db --run-name test_shadow_db
```
