# 经营指标 Text-to-SQL 小规模预实验

课程选题暂定为《大语言模型能正确理解经营指标口径吗？基于 Chinook 的 Text-to-SQL 配对评测》。实验用同一批题比较仅给数据库结构与额外给经营口径字典两种提示。主指标为稳健执行正确率，即模型生成的同一条 SQL 在常规数据和两组边界数据上都返回正确结果。

- 数据来自 Chinook v1.4.5 数字媒体商店样例。原数据库有 412 张发票。支付、退款及扰动是实验补充数据，覆盖拆分支付、待处理和失败状态、退款以及跨月入账。
- 4 道基础题覆盖计数、筛选、聚合排序和多表连接。8 道经营题涉及已支付发票、净实收、月度净实收、实收客单价、活跃买家、跨境账单、全额退款和新增买家。
- 首轮 1.5B 模型 24 次推理。复核 7B 模型 16 次推理。模型和题目之外的条件保持一致，每条生成 SQL 原样评分。花费为本地算力，无付费 API 请求。
- 评分比较结果集，题目指定返回顺序时也匹配行顺序。SQL 语法错误、输出截断后不能执行和任一数据版本上结果不符都计为失败，不做人工修复。

读数和逐题示例见 [RESULTS.md](RESULTS.md)。详细设计见 [DESIGN.md](DESIGN.md)，[questions.json](questions.json) 保存题目和标准 SQL，[prompts.json](prompts.json) 保存模型能看到的结构和口径。结果中的 `responses.json` 保存原始回复、结束原因和 token 用量，`scores.csv` 保存逐题评分和标准结果，`summary.json` 保存汇总和输入文件校验值。

## 本地复核

在项目目录用 Python 3.10 或更新版本执行以下命令。两个命令使用包内保存的模型输出和原始数据重新评分，无需模型服务、联网或额外 Python 依赖。

```bash
python pilot.py --grade-only
python pilot.py --grade-only --output results_7b \
  --model Qwen2.5-Coder-7B-Instruct-Q4_K_M \
  --questions S01 S02 S03 S04 K01 K02 K03 K08
```

重新推理时，先用 llama.cpp 启动所选模型并提供本地 `/v1/chat/completions` 接口。沿用相应的模型名称、输出目录与题目列表，去掉 `--grade-only` 即可。默认端点为 `http://127.0.0.1:8091/v1/chat/completions`，可用 `--endpoint` 指定其他本地地址。原实验使用 llama.cpp b5679、4 个并行槽和 8192 总上下文长度。

- [Chinook v1.4.5](https://github.com/lerocha/chinook-database/releases/tag/v1.4.5)
- [Qwen2.5-Coder-1.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/tree/f86cb2c1fa58255f8052cc32aeede1b7482d4361)
- [Qwen2.5-Coder-7B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/tree/13fb94bfda8c8cf22497dc57b78f391a9acb426a)

## 第二阶段复现

在本目录运行以下命令。第一行复核 24 个经营指标标准值，第二行用已保存的 36 份回复重算分数。两者都不需要联网或加载模型。

~~~powershell
python check_gold.py
python stage2.py
~~~

重新推理可使用 Python 3.11 及以上版本运行下列命令，另存输出。脚本校验单文件模型 SHA-256，启动本地服务，推理完成后释放显存。需保留 .runtime 下的 model.gguf 和 bin 文件夹。若已有兼容模型服务，可改用第二行，确保该服务已加载相同权重。两个命令任选其一。

~~~powershell
python run_local.py --output results_repeat
python stage2.py --run --output results_repeat --endpoint http://127.0.0.1:8091/v1/chat/completions
~~~

三组顺序为 schema（A）、schema_and_policy（B）、relevant（C）。详见 [三组实验报告](STAGE2.md) 和 [逐题成绩](results_7b_abc/scores.csv)。分享实验时可排除 .runtime，重新评分只需要 Python 标准库、项目代码、题库、提示、Chinook 数据库和原始输出。

## 14B 与 7B 配对复测

在本目录运行以下命令，使用两轮已保存的原始 SQL 逐题重评，检查 SHA-256 和各组汇总，生成 14B 相对 7B 的稳健得分变化清单。默认保留原始回复。

~~~powershell
python check_gold.py
python stage2.py --size 14b
python compare_models.py
~~~

如需重新生成 14B 回复，使用 Python 3.11 以上和 llama.cpp b5679 Windows Vulkan 版，将 llama-server.exe 及配套库放在 .runtime/bin，下载 [官方单文件 Q4_K_M 权重](https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct-GGUF/blob/d0a692ef765eefbf2fabb130b3cb2e8917e3d225/qwen2.5-coder-14b-instruct-q4_k_m.gguf) 保存为 .runtime/model14.gguf。当前本机已保留依赖。脚本会先校验模型，另存新输出。

~~~powershell
python run_local.py --size 14b --output results_14b_repeat
~~~

7B 与 14B 都使用 4 个并行槽、温度 0、种子 42 和 240 token 输出上限。为适应显存，14B 使用 21 层 GPU 卸载和 3072 总上下文，每槽 768，7B 每槽 2048。14B 单次请求的等待超时改为 900 秒。提示词和评分函数一致。C 组复用生成函数的字典分支，终端可能显示 schema 或 schema_and_policy，请以保存记录的 condition 和实际输入 token 数区分三组。
另见 [7B 与 14B 配对报告](COMPARE.md)。运行 `python extra_k05.py` 可重放独立的部分退款反例。
