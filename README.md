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
│   ├── analyze_results.py        # 汇总 EX、平均追问轮次、口径追回率与修对/改错
│   ├── benchmark_shadow_db.py    # 四库开发题配对计时
│   ├── audit_simulator.py        # 逐轮检查模拟用户回复
│   └── plot_figures.py           # 生成四张 300 DPI 报告图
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

## 三、本地 7B 开发集联调

在 Windows 上将 llama.cpp Vulkan 版的可执行文件及配套库放入 `text_to_sql_pilot/.runtime/bin/`，将 Qwen2.5-Coder-7B-Instruct Q4_K_M 单文件权重放在 `text_to_sql_pilot/.runtime/model.gguf`。本机验证版本为 b5679。运行前准备好 11 个数据库和 `data/raw/schemas_sqlite.json`。

```powershell
python scripts/run_experiment.py --split dev --local-7b --run-name dev_local_7b
python scripts/analyze_results.py results/dev_local_7b/records.json
python scripts/audit_simulator.py results/dev_local_7b
python scripts/benchmark_shadow_db.py
python scripts/plot_figures.py results/dev_local_7b results/shadow_benchmark
```

本地模式从运行目录加载相对路径 `model.gguf`，自动选择本机端口，使用 `-ngl 99 -np 2 -c 20480`、Flash Attention 和 Q8 KV 缓存。两个槽位各有 10,240 token。程序退出会关闭模型进程。相同配置和运行名可按题续跑，修改代码或提示后请用新运行名。五组同跑时，自一致投票的首条样本复用直接生成的零温度 SQL。模型生成的无效 SQL 按失败计分。

联调只用 30 道开发题。每个运行目录包含逐题记录、配置、统计和元数据。审计读取纯文本组和执行引导组的所有追问，记录拦截事件、实际回复中的 SQL 或别名候选、疑似超范围披露及拒答。结合原问题、私有口径和追问复核 `simulator_audit.json` 中的标记。关键词重叠仅供筛查。

四库基准直接使用开发题标准 SQL 和 AST 探测 SQL，无需模型。每条在原库和内存库各试跑三次，单次均值包括连接与取数，建库开销单列。保留率以原库非空探测结果（含标准 SQL）为分母，沿用聚类器对单行全零或空值的判定。冲突一致率按有多个候选的题计算，比较两端是否均出现多个结果簇。统计见 `results/shadow_benchmark/summary.json`。子库完整保留不超过 3,000 行的小表，较大表默认抽 1,500 行，枚举补样和父键补齐可超出该值。最终 EX 始终使用原库。

## 四、配对消融与绘图

```powershell
python scripts/run_experiment.py --split dev --local-7b --arms ours --reuse-hypotheses-from results/dev_local_7b --no-equiv-gate --run-name dev_no_gate
python scripts/run_experiment.py --split dev --local-7b --arms ours --reuse-hypotheses-from results/dev_local_7b --no-ast-diff --run-name dev_no_diff
python scripts/run_experiment.py --split dev --local-7b --arms ours --reuse-hypotheses-from results/dev_local_7b --max-turns 0 --run-name dev_zero_turn
python scripts/plot_figures.py results/dev_local_7b results/dev_no_gate results/dev_no_diff results/dev_zero_turn results/shadow_benchmark
```

候选池复用要求同一模型、题单划分、变异开关和对应题目。关闭变异时需重新生成候选。关闭追问时按原有候选的执行簇排序选择 SQL。绘图首个参数为主实验目录，可追加配对消融目录和一个基准目录。默认输出至主实验的 `figures/`，可用 `--out` 指定目录。中文字体优先使用微软雅黑或黑体。追回率为（本组 EX − 直接生成 EX）除以（完整口径 EX − 直接生成 EX），分母非正时记为未定义。四类歧义按题计数，可多选。

## 五、开发集联调记录

仓库保留必要的汇总 JSON。完整逐题输出、模拟对话、候选池、日志及图片保存在各自机器上。复用候选池或重新画图需要本机的逐题记录。

- `dev_local_7b` 为初始五组联调。30 题中，直接生成、自一致投票、文本追问、执行引导消歧、完整口径分别答对 8、10、9、10、11 题。文本追问组实际追问 0 次。第 687 题直接生成与文本组触发 SQLite 步数上限。
- `dev_zero_turn` 在同一批候选上关闭追问，答对 10 题。启用追问后第 487 题由错变对，第 268 题由对变错。
- 初始审计发现第 1256 题回复含 SQL 空值谓词，第 422、484 题出现口径未提供的答案。冻结版增加了 SQL 谓词和无依据细节拦截。`dev_guard_recheck` 为冻结版对相同候选池的 30 题复跑，逐题 EX 保持一致，22 轮中 11 轮拒答。复核剩余 3 条自动标记，149、234 题使用英文连词 where，149、1486 题回复覆盖了追问要求的口径。自动标记数与人工确认泄露数应分别解读。

```powershell
python scripts/run_experiment.py --split dev --local-7b --arms ours --reuse-hypotheses-from results/dev_local_7b --run-name dev_guard_recheck
python scripts/audit_simulator.py results/dev_guard_recheck
python scripts/analyze_results.py results/dev_guard_recheck/records.json
```

## 六、正式实验命令（冻结后使用）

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
