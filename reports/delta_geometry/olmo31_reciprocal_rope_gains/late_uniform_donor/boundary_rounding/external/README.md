# 边界舍入供体的独立题面和扩展断言复评

两份原生 BF16 权重已完成内部正式全量。本轮外部复评继续使用这两份检查点，既有晚层支持、实写剂量与固定倒数 Q/K 增益均依原冻结实体。没有新增构造词元或改写权重。P1 分两组报告，**旧 64** 道用于复现早先同一题面的 1,024 词元比较，**新 32** 道来自同一公开固定版本、未入旧 P1 评测的 16 个模板，每模板两例，按固定散列挑选。两半合并时仍按 48 个模板配对重采样。[正式新实体和分数](../formal/README.md) · [外部冻结协议（公开摘要）](protocol.public.json)

所有对比同为 1,024 词元上限。原 64 题的两位原教师及两份轨迹父模型复用原先真实相同协议的 768→1,280 原生缓存接续。新两臂从头运行全部 96 题，旧四臂只另跑 32 道新增题。新增题与项目 93 份历史资料中的已登记题目做规范化和数字屏蔽全文查重，结果均无整题重复。批次保持 B16，512 之后原生复制活动 K/V，并在原容量和新容量上同算第 513 动作验证一致。报告原数字、数字正确且真实 EOS 和显式正确且真实 EOS，区间按模板分簇。教师比较每次重采样按同口径重选最强完整教师。[原64题缓存接续](../../../external/cap_sensitivity/README.md) · [新增题面查重](freshness_audit.json) · [外部执行入口](../../../../../../scripts/eval_olmo31_uniform_external.py)

## HumanEval+ 实际扩展执行

沿用原提示及对应生成，只改变扩展断言的判题范围。使用官方参考代码已经执行通过的同一批 158 道；候选同时满足原代码测试与 [HumanEval+ v0.1.10 扩展断言](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10) 才通过。两份新模型由程序隔离执行，原四份对照复用刚封存的同协议扩展结果。

| 模型 | 扩展断言通过 / 158 |
| --- | ---: |
| 单系数加边界舍入供体 | 65 |
| 单系数加边界舍入供体及倒数增益 | 67 |
| 原轨迹供体 | 65 |
| 原轨迹供体及倒数增益 | 66 |
| Code 3.1 | 66 |
| Math 3.1 | 57 |

新的增益实体相对同一新供体 **2 胜、0 负**，差 **+1.27 个百分点［0, +3.16］**；相对最强完整原教师 **3 胜、2 负**，差 **+0.63［−1.90, +3.16］**。相对原轨迹加增益模型是 **1 胜、0 负**，差 **+0.63［0, +1.90］**。扩展了测试行为，继续使用原程序题面。[逐题执行和配对区间](code_scores.json)

## GSM-Symbolic P1，同预算的数值变体

每格依次为“原数字正确 / 原数字正确且真实 EOS”。各列均使用 1,024 词元上限。

| 模型 | 旧 64 道的同集复现 | 新 32 道独立变体 | 合并 96 道 |
| --- | ---: | ---: | ---: |
| 单系数加边界舍入供体 | 44 / 42 | 22 / 20 | 66 / 62 |
| 单系数加边界舍入供体及倒数增益 | **47 / 45** | **24 / 22** | **71 / 67** |
| 原轨迹供体 | 49 / 43 | 21 / 21 | 70 / 64 |
| 原轨迹供体及倒数增益 | 46 / 43 | 25 / 24 | 71 / 67 |
| Code 3.1 | 50 / 47 | 20 / 20 | 70 / 67 |
| Math 3.1 | 34 / 28 | 19 / 17 | 53 / 45 |

主口径是真实 EOS 且原数字正确。新加增益模型在旧 64 道相对自己的供体 **5 胜、2 负**，差 **+4.69 个百分点［−1.56, +10.94］**；在独立新 32 道 **3 胜、1 负**，差 **+6.25［−6.25, +18.75］**。合并 96 道与自己的供体差 **+5.21［−1.04, +11.46］**，与原轨迹加增益实体差 **0.00［−5.21, +5.21］**，与最强完整教师差 **0.00［−6.25, +6.25］**。合并样本的移植交互为 **+2.08［−4.17, +8.33］**。[按模板配对的完整结果](math_scores.json)

独立新 32 道的原数字分相对最强原教师为 **+12.50 个百分点［+3.13, +21.88］**。同一批题的正确并真实 EOS 差为 **+6.25［−6.25, +15.63］**。合并样本中，新模型的原数字优势为 **+1.04［−6.25, +8.33］**，正确并真实 EOS 与最强原教师同分。P1 结果提供了增益在两组题面上的正向点估计，外部真实收束的相对优势仍未确证。[分开计量的原数字、真实 EOS 和显式 EOS](math_scores.json)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/eval_olmo31_uniform_external.py freeze
flock -n /tmp/dry_disutil_20261218/cuda4.lease \
  .venv/bin/python -u scripts/eval_olmo31_uniform_external.py run --device cuda:4 --roles uniform_donor code31 trace_donor
flock -n /tmp/dry_disutil_20261218/cuda6.lease \
  .venv/bin/python -u scripts/eval_olmo31_uniform_external.py run --device cuda:6 --roles uniform_reciprocal math31 trace_reciprocal
.venv/bin/python -u scripts/eval_olmo31_uniform_external.py report-math
.venv/bin/python -u scripts/eval_olmo31_uniform_external.py report-code
```

两条数学队列可并行。原 64 题的四个参照以协议中的原始文件校验值复用，新的生成写入 `results/ifeval_fusion/olmo31_reciprocal_rope_gains/late_uniform_donor/boundary_rounding/external/`。
