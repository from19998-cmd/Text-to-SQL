# 基于执行等价聚类与抽象语法树差分的交互式 Text-to-SQL 语义消歧研究

《生成式人工智能及编程实践》2026 年秋学期课程大作业代码仓库（A 类 R1 垂直领域评测与交互消歧改进）。

选题说明与预实验结果详见：[Text-to-SQL主动消歧选题报告.md](Text-to-SQL主动消歧选题报告.md)。

---

## Stage-2 终期 226 题封存集独立盲测与 466 题全集验证

[226 题独立盲测与 466 题合并报告](results/holdout_qwen38_sf_final/FINAL_BLIND_TEST_REPORT.md) · [配对统计与 Holm 校正汇总](results/holdout_qwen38_sf_final/paired_summary.json)

核心消歧、检索与大小写对齐代码冻结于 `e5a6da5` 后，从 496 道合格题目池中提取此前零接触的剩余 226 道题封存为 `data/splits/holdout_set.json`，一次性运行全部 14 组配置并校验 SHA256、直通一致性、无效回复 100% 回退与零 SQL 泄露。终版 `V2.1+RAG+CaseAlign` 在 226 道盲测题上达到 **64.16%（145/226，Macro EX 65.57%，可执行率 100%，追问率 32.30%）**，相对 `Direct`（$p=0.00016$）与同池纯净 `SC`（Holm 校正 $p_{\text{Holm}}=0.00161$）均显著提升；466 题合并全集达 **61.16%（285/466）**。

~~~powershell
python -X utf8 scripts/build_holdout.py
python -X utf8 scripts/run_holdout_blind.py
python -X utf8 scripts/report_holdout.py
~~~

## V2.2 官方数据字典 RAG 与两级协同消歧正交实验

[240 题数据字典正交诊断报告](results/test_qwen38_dict_rag/COMPARISON_DICT_RAG.md) · [配对统计汇总](results/test_qwen38_dict_rag/paired_summary.json)

仅流式提取 BIRD 官方数据库包中的表级静态 `<db_id>/database_description/*.csv`（内置路径硬断言严禁读取任何题目 `evidence` 或参考 `SQL`），按 `db_id` 隔离检索至多 Top-6 条增量高价值字段定义；无匹配时 `dict_context == ""` 零请求直通复用无字典基线。第一级对官方 `value_description` 已明确定义且达成高置信共识的短编码自消歧放行，第二级对剩余意图、阈值边界及多簇分歧执行 `V2.1` + `screen_v21` 交互消歧。

~~~powershell
python -X utf8 scripts/extract_bird_dictionaries.py
python -X utf8 scripts/test_dict_rag.py
python -X utf8 scripts/run_dict_rag.py --split dev
python -X utf8 scripts/run_dict_rag.py --split test
python -X utf8 scripts/plot_dict_rag.py --split test
~~~

## V2.1 纯净 SC 同池实验

[三版本配对报告](results/test_qwen38_v2_1/COMPARISON_V1_V2_V21.md) · [离线预演统计](results/test_qwen38_v2_1/offline_summary.json)

在原 V2 环境中运行。另需本地 test_qwen38_main、test_qwen38_v2、test_v2_ablate_no_equiv_gate、dev_qwen38_v2 的逐题记录及元数据。只读取固定 dev_set.json 与 test_set.json 两份题单。V1 的模拟器仅存交付后文本。原始数据与缓存不随仓库发布。

~~~powershell
python scripts/test_v21.py
python scripts/run_v21.py offline
python scripts/run_v21.py dev
# 审核开发集 simulator_audit.json 与逐题证据后再运行诊断集
python scripts/run_v21.py test
python scripts/compare_v21.py
~~~

每题复用原四条 SC 样本。最高票≤2 时追问，3 比 1 按风险追问，4 票一致仅在定向本地探针产生新非空簇时追问。三票且其他样本无有效结果时放行。高风险涉及短码、阈值、类别、属性键或计算差异。最多查看三个相关字段，每列最多十个值。阈值追问隐藏候选和猜测数值。模拟器按分句核查结构、关键事实、比较方向、相关性与来源或粒度依据。Agent 只看交付回复。无效回复保留纯净 SC。有效回复优先处理平行属性外键或已有候选，再尝试受约束的局部修订。

Text Clarify 沿用先前分析师的提问决定，有追问时用新模拟器，零轮沿用 Direct。所有联网组使用 SJTU 统一限速，消融复用完全相同的请求。重启时使用相同命令。每题记录和请求缓存仅适用于冻结版本，变更规则须使用新的目录。统计脚本重建表格，复核说明另行保留。

## V2 诊断实验

使用 Python 3.12、sqlglot 30.40.0 和交大 qwen3.8-27b。固定题单和数据库按下文准备。在本地 .env 设置 OPENAI_API_KEY，运行时关闭思考，输出上限 4096，两个线程共用每 6.2 秒一次的请求预算。请串行运行两个阶段。

~~~powershell
python scripts/test_v2.py
python scripts/run_v2.py --stage dev
# 复核 results/dev_qwen38_v2/simulator_audit.json 后继续
python scripts/run_v2.py --stage test
~~~

正式阶段依赖本地 results/test_qwen38_main 的 records.json 和 meta.json。逐题核对题号、数据库、难度、题面、口径和参考 SQL，复判 Direct 与 Oracle，用 SC 四条原始采样重投。只有逐题数据齐备才能复现配对分析。原始回复、请求缓存、图表和逐题文件留在本地。相同命令可续跑，修改实验逻辑或提示后请更换运行目录。

- Grounded SC 在数据库接地提示下自然采样四次，首条温度 0，后三条 0.7。Ours 直接使用这四条。按执行签名累计出现次数，优先非空簇，同票取最早样本。全 None 或零行视为空，数值 0 保留。探针只提供解释，票数为零。
- 最高非空自然票数为 3 时放行。4 票仅在筛选出现题外短代号、符号或疑似无字段对应的阈值术语时补充至多两条语义候选，出现新非空结果才追问。2:2、2:1:1、1:1:1:1 以及最高票不超过 2 的缺票情况均追问。全空或全错尝试补充解释后追问。每题最多一轮。
- Text Clarify 零轮复用 Direct。两个追问组共用模拟器，去掉反引号，检查 SQL 结构、与追问的词项或定义关联、原题与私有口径中的数字、引号内容和词项。未通过时回退 Grounded SC。审核是启发式筛查，可能拒绝同义表达，也无法证明关系或方向正确。
- Ours 的 P0 保留默认答案，P1 优先采用唯一有支持的已试候选，P2 接受局部修订，P3 拒绝无依据或超范围改写，P4 在执行失败时回退。sqlglot 要求单处表达式变化，保护其他子树，包括连接、空值、排序、条数限制。此规则会漏掉需要多个关联修改的正确答案。
- 正式阶段自动运行四组配对消融、分析、逐轮审计和绘图。关追问等于 Grounded SC。关保守更新使用 --no-conservative-update，仅重裁有效对话。关等价门仅补跑未追问题。关差分移除 AST 差异摘要。四组均读取主实验初始池。图 4 右侧为历史开发集子库基准。报告可用 python scripts/compare_v2.py 重建。

以下为 V1 历史说明与通用命令。当前调度器默认包含六组，旧版候选池不适用于 V2 同池消融。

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
