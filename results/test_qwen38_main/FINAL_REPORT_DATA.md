# BIRD Mini-Dev 交大模型正式实验

完整方法答对 134/240 题，比直接生成多 12 题，比自一致投票多 3 题，比文本追问多 6 题。三项双侧配对检验的 p 值均大于 0.05，现有样本不足以确认优势具有统计显著性。完整口径组答对 153 题，完整方法追回与直接生成之间 31 题差距中的 12 题。

基于冻结版本 9c8ea70 的算法、规则与提示，使用校内 qwen3.8-27b，关闭思考，统一输出上限 4,096 token，并发 2。按题配对，在完整 SQLite 库按仓库执行器判分。执行器至多取前 2,000 行，按去重结果集比较，忽略顺序。此处 EX 反映本组固定子集和执行规则。

## 五组主对照

| 方法 | 正确题数 | EX | 可执行率 | 平均追问轮次 | 口径缺失追回率 | W→R | R→W | 步数超限 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Direct | 122 | 50.83% | 97.50% | 0.000 | 0.0% | 0 | 0 | 1 |
| SC | 131 | 54.58% | 99.58% | 0.000 | 29.0% | 12 | 3 | 0 |
| Text Clarify | 128 | 53.33% | 98.33% | 0.113 | 19.4% | 12 | 6 | 0 |
| Ours | 134 | 55.83% | 100.00% | 0.808 | 38.7% | 32 | 20 | 0 |
| Oracle | 153 | 63.75% | 96.25% | 0.000 | 100.0% | 43 | 12 | 2 |

W→R 和 R→W 分别表示相对 Direct 修对和改错的题数。追回率以 Oracle 与 Direct 的正确题数差为分母，以本组相对 Direct 的正确题数变化为分子。分母非正时记为未定义。

## 逐题配对检验

| 对照 | 仅 Ours 正确 | 仅对照正确 | EX 差（百分点） | 双侧精确 McNemar p 值 |
| --- | --- | --- | --- | --- |
| Direct | 32 | 20 | +5.00 | 0.126347 |
| SC | 27 | 24 | +1.25 | 0.779768 |
| Text Clarify | 27 | 21 | +2.50 | 0.470879 |

双侧精确检验基于两组判分不一致的题目，报告原始 p 值，三次比较未作多重校正。题目共享数据库，题间可能存在相关性。

## 本地开发与校内正式实验

| 方法 | 本地 7B 开发集（30 题） | 交大 27B 测试集（240 题） |
| --- | --- | --- |
| Direct | 26.67% | 50.83% |
| SC | 33.33% | 54.58% |
| Text Clarify | 30.00% | 53.33% |
| Ours | 33.33% | 55.83% |
| Oracle | 36.67% | 63.75% |

两个阶段的题目、模型、推理平台、输出预算和模拟用户防护版本有差异。跨阶段分数仅用于描述，各方法之间的效果比较以同一阶段的配对结果为准。

## 难度与数据库

| difficulty | 题量 | Direct | SC | Text Clarify | Ours | Oracle |
| --- | --- | --- | --- | --- | --- | --- |
| simple | 80 | 61.25% | 65.00% | 65.00% | 66.25% | 72.50% |
| moderate | 80 | 55.00% | 60.00% | 55.00% | 57.50% | 63.75% |
| challenging | 80 | 36.25% | 38.75% | 40.00% | 43.75% | 55.00% |

| db_id | 题量 | Direct | SC | Text Clarify | Ours | Oracle |
| --- | --- | --- | --- | --- | --- | --- |
| california_schools | 21 | 38.10% | 38.10% | 38.10% | 38.10% | 57.14% |
| card_games | 22 | 45.45% | 54.55% | 50.00% | 59.09% | 72.73% |
| codebase_community | 22 | 54.55% | 63.64% | 50.00% | 63.64% | 59.09% |
| debit_card_specializing | 22 | 59.09% | 63.64% | 63.64% | 59.09% | 50.00% |
| european_football_2 | 22 | 50.00% | 59.09% | 45.45% | 45.45% | 72.73% |
| financial | 21 | 14.29% | 14.29% | 14.29% | 33.33% | 42.86% |
| formula_1 | 22 | 45.45% | 54.55% | 45.45% | 36.36% | 50.00% |
| student_club | 22 | 86.36% | 86.36% | 81.82% | 77.27% | 86.36% |
| superhero | 22 | 72.73% | 77.27% | 72.73% | 86.36% | 90.91% |
| thrombosis_prediction | 22 | 13.64% | 13.64% | 45.45% | 50.00% | 50.00% |
| toxicology | 22 | 77.27% | 72.73% | 77.27% | 63.64% | 68.18% |

相对 Direct，完整方法在三个难度上分别净增 4、2、6 题。数据库间变化方向不同，thrombosis_prediction 净增 8 题，financial 净增 4 题，toxicology 净减 3 题，formula_1 和 student_club 各净减 2 题。每库仅 21 或 22 题，分库结果用于描述本次样本。

## 消融对比

| 配置 | 正确题数 | EX | 相对完整方法（百分点） | 平均追问轮次 | 轮次变化 |
| --- | --- | --- | --- | --- | --- |
| 完整方法 | 134 | 55.83% | +0.00 | 0.808 | +0.000 |
| 关闭变异 | 138 | 57.50% | +1.67 | 0.725 | -0.083 |
| 关闭等价门 | 134 | 55.83% | +0.00 | 1.000 | +0.192 |
| 关闭 AST 差分 | 132 | 55.00% | -0.83 | 0.808 | +0.000 |
| 关闭追问 | 121 | 50.42% | -5.42 | 0.000 | -0.808 |

关变异组独立生成候选，其余三组逐题复用完整方法的初始池。变化按消融组减完整方法计算。图 4 的耗时来自四库开发集基准，单次试跑均值另计建库成本。

以各消融组为起点，启用追问修对 26 题、改错 13 题，净增 13 题。启用等价门修对 5 题、改错 5 题，少追问 46 次。加入 AST 差分修对 8 题、改错 6 题。完整方法相对独立生成的关变异组修对 13 题、改错 17 题，多追问 20 次。关变异组的观测 EX 最高，重新生成候选引入的差异使该结果无法单独归因于变异探针。

## 模拟用户审计

| 方法 | 轮数 | SQL 拦截 | 无依据细节拦截 | 去重拦截 | 拒答 | 拒答率 | 待核查轮数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Text Clarify | 27 | 0 | 0 | 0 | 4 | 14.81% | 6 |
| Ours | 194 | 3 | 24 | 27 | 61 | 31.44% | 13 |
| 合计 | 221 | 3 | 24 | 27 | 65 | 29.41% | 19 |

两种拦截可出现在同一轮。拒答含主动拒答及拦截后的替代回复。审计脚本按关键词、数字和名称筛查，标记需要人工复核。

复核主实验标记的 19 轮，17 个 SQL 或别名候选中出现的是自然语言 where、limit 等表达，未见完整 SQL 或表别名。另两轮涉及第 1169、1257 题，均围绕所问阈值或年龄口径回答。筛查不保证事实正确。第 427、1490 题即出现了与参考口径不一致的模拟回复。

## 逐题案例

以下按 Direct → Ours 判定选择案例，展示原始追问与实际交付的模拟回复。结果簇数按候选执行结果统计，多个提示与候选同时变化，单例无法分离各模块的因果贡献。

### 192 · W→R · 运行中贷款与对账单频率

financial，7 条初始假设形成 6 个执行结果簇。差异标签为 LOGIC_STRUCTURE。

追问原文 “Does "still on running contract" refer to loans with a status of 'A' (paid in advance), or does it include other active statuses like 'B' (paid as scheduled)?”

模拟回复 “No, it does not refer to statuses 'A' or 'B'. "Still on running contract" specifically includes loans with a status of 'C' or 'D'.”

Direct 选用状态 A 和错误的频率字符串。模拟回复明确 C、D 两种运行状态。最终查询也改用了库中实际的逐笔对账单编码 POPLATEK PO OBRATU，两个条件共同对齐。

### 356 · W→R · 无限力量的枚举值

card_games，2 条初始假设形成 2 个执行结果簇。差异标签为 VALUE_OR_THRESHOLD。

追问原文 “Does "infinite power" refer to cards where the power field is explicitly stored as the infinity symbol (∞), or should it include cards with the text "infinite" or other variations?”

模拟回复 “Infinite power refers specifically to cards where the power field is stored as the asterisk symbol (\*).”

Direct 把无限力量翻译成数学符号 ∞。模拟回复解释数据库以星号表示，最终筛选改用 *。

### 775 · W→R · 颜色所指的字段

superhero，4 条初始假设形成 2 个执行结果簇。差异标签为 COLUMN_MAPPING、VALUE_OR_THRESHOLD、FORMULA_OR_AGGREGATION、JOIN_OR_SCOPE。

追问原文 “Does "blue" refer to the superhero's hair color or eye color, and should the percentage be calculated based on the total number of female superheroes or only those with a defined color attribute?”

模拟回复 “"Blue" refers to the superhero's skin color, not hair or eye color. The percentage should be calculated based on the total number of female superheroes, including those without a defined color attribute.”

Direct 按头发颜色统计，追问后改用皮肤颜色。最终使用左连接，参考使用内连接，两者在当前库结果一致。

### 427 · R→W · 卡组语言与单卡语言

card_games，5 条初始假设形成 2 个执行结果簇。差异标签为 COLUMN_MAPPING、JOIN_OR_SCOPE。

追问原文 “When you ask for the languages available in the set, are you referring to the languages in which the set's title is officially translated (set translations), or the languages in which the individual cards within that set are printed (foreign card data)?”

模拟回复 “I am referring to the languages in which the individual cards within that set are printed, not the set title translations.”

Direct 从卡组翻译表读取 ARC 的语言，在当前库命中。模拟用户选择了单卡印刷语言，最终查询转向单卡外文表。私有口径只明确名称和编码，没有充分说明要使用哪张表。

### 847 · R→W · 圈速空值排序

formula_1，3 条初始假设形成 3 个执行结果簇。差异标签为 LOGIC_STRUCTURE。

追问原文 “Should the "best lap time" be determined by the fastest time recorded in the second qualifying session (Q2) specifically, or by the overall fastest time across all qualifying sessions (Q1, Q2, and Q3) for that race?”

模拟回复 “It should be determined by the fastest time recorded specifically in the second qualifying session (Q2).”

Direct 与参考查询都对第二次排位赛时间升序取首行。追问确认了场次，最终 SQL 额外剔除空时间，改变了首行。该差异反映参考 SQL 的空值处理，不能仅据此认定业务解释有误。

### 1490 · R→W · 客户与月度记录的统计粒度

debit_card_specializing，5 条初始假设形成 5 个执行结果簇。差异标签为 COLUMN_MAPPING、VALUE_OR_THRESHOLD、FORMULA_OR_AGGREGATION。

追问原文 “Does "consumed more than 46.73" refer to a single monthly transaction exceeding that amount, or to the customer's total cumulative consumption across all months?”

模拟回复 “It refers to the customer's total cumulative consumption across all months.”

Direct 按月度记录计算超过阈值的占比，与参考一致。模拟用户要求按客户跨月累加，最终 SQL 先按客户汇总并去重，分子与分母粒度都发生变化。

## 运行与复核

网关 GET /models 返回 qwen3.8-27b。3 并发触发限流，原输出预算在开发集出现截断。经确认后统一提高交大接口输出上限，重新进行 5 题冒烟，57 次请求均正常结束。正式实验使用 chat_template_kwargs.enable_thinking=false。主实验中途连接断开，增加断连重试后复用已完成的 101 题。主实验 meta.json 的耗时只覆盖续跑进程。

网关日志按请求尝试计数，包含未完成题目在断点恢复前的调用。主实验出现 2 次长度截断，关变异组 4 次，另两组联网消融为 0 次，关追问复用原池且无模型调用。截断按实际可提取结果评分。执行准确率和截断率的计数单位不同。

消融目录的单组 summary 中没有 Direct 对照，W→R、R→W 默认零值不用于推断。本文消融变化由配对原始记录重算。
