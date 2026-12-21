# 两次定向读出写回的公开 MBPP 闭合函数复验

比较三份固定检查点。原 `gain_weighted_20480` 由纯权重规则压缩，`causal_readout` 在它之上写回旧缩进分岔，`joint_suffix_readout` 进一步写回旧后缀索引分岔。三者均为 **6,933,386,752 个物理参数**。本次只读取冻结实物，原旧 16 题和固定 36 题的分数仍沿用原评测，未用于本轮输入挑选。[原生修复](../../physical_compression_execution_prefix/README.md) · [两次修复的物理组成](../README.md) · [本轮冻结锁](protocol.json)

本地原作者 MBPP 全集固定在修订 `f82046ba5aabbbb427dbfd38a254d26bff08b533`。先取官方作者训练范围 601–974 的 374 道题，再按固定题号散列选 32 道。其中每题都有单一指定的闭合函数和 3 条原作者断言。所有 96 条断言都用原参考程序通过同一个隔离执行器。提示只呈现题面及签名。老修复的 16 道、固定 36 道及四个更早的闭合程序面板按题号、原生提示词元、归一化题面、数字遮盖字符串及归一化八词检测交集，结果均为零，另检查了这个物理模型谱系在实体写盘之前的 11 份元数据。这里的独立性相对现有修复和指定面板，范围为本地公开题库上的新模型验证。[输入选择与明确排除项](protocol.json) · [逐面板独立排重](disjoint_input_audit.json)

原学生、单修复和双修复均在同一张 CUDA7 上用相同的原生 BF16 SDPA、真实 KV 缓存、分层 RoPE、固定左填充 batch 8、贪心和 1,536 生成词元上限。严格通过要求自然 EOS 与程序实际执行通过。保留完整生成词元、真实 EOS ID、规范化 Python AST 和逐题配对得失。主比较为双修复减单修复，另报告两份修复各减原学生。只运行代码，使资源优先用于完整三臂同设备对照。[评分、完整输出和配对实现](../../../../../scripts/eval_olmo3_composed_suffix_public_mbpp.py)

## 同设备真实生成

| 检查点 | 独立执行通过 | 严格通过 | 真实 EOS |
| --- | ---: | ---: | ---: |
| 原 `gain_weighted_20480` | 11/32 | 11/32 | 32/32 |
| 单修复 `causal_readout` | 11/32 | 11/32 | 32/32 |
| 双修复 `joint_suffix_readout` | 11/32 | 11/32 | 32/32 |

三臂通过的是完全相同的 11 道题，所有配对的严格差为 0 个百分点，逐题配对重采样区间也均为［0，0］。完整生成词元连同真实 EOS ID，双修复对原学生一致 32/32，双修复对单修复及单修复对原学生各一致 31/32。对应的可解析程序 AST 一致数分别为 31、30、30。本批公开程序题保留了原学生的通过集合，旧题修复没有带来额外的新题成功。[逐题配对与原始收据](paired.json)

三份实际 BF16 输出头逐位比对表明，单修复相对原学生实际改变 262、286、310 三行，另两个声明可改行 257、394 的 BF16 位保持相同。双修复相对单修复只改 7824 一行，涉及 3,887 个 BF16 坐标。唯一输出不同的 `mbpp-train-940` 在第 150 个生成动作选择了不同的堆调整索引，两种续写都未通过原作者断言。两个竞争词元对应的是在三份物理权重中都保持原位的输出行。[实际改动的行](physical_readout_row_audit.json) · [首分歧记录](paired.json)

## 唯一差异的同批复跑

选定已经出现差异的原八行批次，按原端点顺序在 CUDA7 各重跑一次。只读第 150 个动作的 logit，继续真实自由生成。三臂八行输出连同终止词元完全同值。原学生与双修复分别复现自身第一次 8/8，单修复复现 7/8，差异题在此次复跑回到原学生的输出。三臂共同到达同一个归档前缀时，两种未改动的索引词元 logit 均精确并列 **22.875**，自然选择同一个词元。双修复的目标行 7824 由单修复的 9.4375 提高到 11.5，该点仍低于实际首选。这一批的唯一字面差异没有稳定复现，三臂执行通过集合保持相同。[固定批次复跑收据](single_changed_batch_aa/audit.json)

## 复现主比较

~~~bash
export PYTHONPATH=.:scripts:src HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/eval_olmo3_composed_suffix_public_mbpp.py freeze
.venv/bin/python scripts/eval_olmo3_composed_suffix_public_mbpp.py run
.venv/bin/python scripts/eval_olmo3_composed_suffix_public_mbpp.py compare
~~~
