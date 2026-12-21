# 同剂量晚层 Math 差量的正式专项比较

在原 **1,319 道 GSM8K + 164 道 HumanEval** 上比较两个新原生 BF16 实体与两个已跑全量的原轨迹供体实体。四者均保留 **7,298,011,136** 参数。只改变第 17–32 层 down 投影的原支持，继承先前轨迹挑选的支持及实际平方剂量。新的深度分配使用全局标量及预锁边界舍入，不增加拟合数据、模型前向或反向。两种加增益实体使用逐位相同的倒数 Q/K 增益从属张量。这个条件可检验同剂量晚层分配如何改变倒数增益的效果。[实造和复用诊断](../../README.md) · [权重剂量](../dose.json) · [正式协议（公开摘要）](protocol.public.json)

新两臂分卡完整运行，保持原提示 ID、输出预算、原生 BF16 分层 RoPE、动态 B24 调度、数字判定和实际程序执行。原轨迹供体和原轨迹供体加增益的整模权重重新哈希，与已有正式结果中的物理回执一致，分别为 `c89e6862fda4535d5ba7d6193c746f3a46b6b14abeb33a857d96ada407b419e9`、`c5e23a678c6f8908ca51197d17cab56d1feef2a9783f7d4b749267bbce36524b`。两位完整教师的原正式输出一并固定。原数据以前在项目用过；本轮正式结果在该协议冻结之后生成。[完整模型和输出指纹（公开摘要）](protocol.public.json) · [原生运行和配对入口](../../../../../../scripts/eval_olmo31_late_uniform_formal.py)

等权专项均分的数学部分分别采用原数字和原数字加真实 EOS，代码部分在两种口径下均采用 HumanEval 原断言执行。每次按题配对重采样，再取两位原教师中的最高专项均分。移植交互定义为“新供体上的倒数增益增量”减去“原轨迹供体上的倒数增益增量”。[指标预锁（公开摘要）](protocol.public.json)

## 全量实测

| 实体 | GSM8K 原数字 / 1,319 | GSM8K 正确且真实 EOS / 1,319 | HumanEval 执行 / 164 |
| --- | ---: | ---: | ---: |
| 原轨迹供体 | 870 | 727 | 76 |
| 原轨迹供体加倒数增益 | 892 | 750 | 79 |
| 同剂量边界舍入供体 | 879 | 726 | 76 |
| 同剂量边界舍入供体加倒数增益 | **886** | **739** | **79** |
| Code 3.1 | 849 | 726 | 77 |
| Math 3.1 | 695 | 529 | 67 |

| 专项等权配对比较 | 原数字与代码，百分点［95% 区间］ | 真实 EOS 与代码，百分点［95% 区间］ |
| --- | ---: | ---: |
| 边界舍入供体加增益，相对最强完整教师 | **+2.01［+0.11, +3.99］** | +1.10［−0.69, +2.97］ |
| 边界舍入供体加增益，相对原轨迹供体加增益 | −0.23［−1.33, +0.91］ | −0.42［−1.45, +0.61］ |
| 倒数增益在边界舍入供体上的效果 | +1.18［−0.26, +2.74］ | +1.41［+0.12, +2.78］ |
| 倒数增益在原轨迹供体上的效果 | +1.75［+0.34, +3.30］ | +1.79［+0.50, +3.19］ |
| 两个增益效果的差，边界舍入减去原轨迹 | −0.57［−2.16, +1.06］ | −0.38［−1.83, +1.03］ |

新模型在原数字口径的正式综合中超过同题最强教师。采用真实 EOS 的综合区间仍包含零。相对新供体，增益在真实 EOS 数学上 **80 胜、67 负**，HumanEval **3 胜、0 负**。相对原轨迹加增益实体，新模型完成数学 **25 胜、36 负**，程序 **1 胜、1 负**。交互区间容纳不同符号，现有正式样本未确证两种深度分配的增益效应有差异。[原始文件指纹、配对区间和终止计数](scores.json)

两新臂各保留完整 1,483 条真实生成，原生 BF16 预检的预填和续步首选均通过。单臂实跑 **1,128.6** 和 **1,151.3** 秒，两张 GPU 并行。此前公共底座通用门槛独立于本专项结果。[正式候选回执、原题和缓存身份（公开摘要）](protocol.public.json)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/eval_olmo31_late_uniform_formal.py freeze
flock -n /tmp/dry_disutil_20261218/cuda4.lease \
  .venv/bin/python -u scripts/eval_olmo31_late_uniform_formal.py run --role uniform_donor --device cuda:4
flock -n /tmp/dry_disutil_20261218/cuda6.lease \
  .venv/bin/python -u scripts/eval_olmo31_late_uniform_formal.py run --role uniform_reciprocal --device cuda:6
.venv/bin/python scripts/eval_olmo31_late_uniform_formal.py report
```

两个生成命令可在对应 GPU 上独立并行。完整生成保存在 `results/ifeval_fusion/olmo31_reciprocal_rope_gains/late_uniform_donor/boundary_rounding/formal/`。
