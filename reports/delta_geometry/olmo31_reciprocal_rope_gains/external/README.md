# 新数值变体与扩展程序断言的等参复评

复评使用已封存的 **7,298,011,136 参数**原生 BF16 倒数增益实体，比较未经额外增益修改的供体融合、完整 Code 3.1 和完整 Math 3.1。检查点、任务选择和计分在新一轮原专项输出落盘之前冻结，评测没有更新模型。模型原盲测用 GSM8K 作者训练划分；本轮改用独立公开的 GSM-Symbolic **P1**。此前曾作动机的 GSM-Symbolic main 及其原始结果不参与新 P1 评分。[外部冻结协议（公开摘要）](protocol.public.json) · [原检查点回执](../formal/checkpoint.json) · [GSM-Symbolic P1 固定版本](https://huggingface.co/datasets/apple/GSM-Symbolic/tree/93b5b3758d9d9841ffe81d6cd2ae2b030685b078/p1)

P1 文件原有 100 个模板、每个模板 50 个数值变体。排除与原 GSM8K 和此前具体题面规范化全文相同的题，排除与历史 main 或本实体盲测题数字屏蔽后全文相同的题，固定散列取 32 个模板、每模板两道符合条件的 P1 变体。另对项目 88 份旧资料做查重，64 道都没有规范化或数字屏蔽后的整题重复。P1 加入附加条件，保留与 GSM8K 的共同来源模板，因此区间按 **32 个原模板**簇配对。四臂从同一分词提示重新真实生成，每题最多 512 词元，以实际 EOS 或达到上限结束。保留原数字、数字正确且真实 EOS、显式正确且真实 EOS 三种口径。逐次重采样重选原 Code/Math 最强教师。[来源指纹、题目、原始模型 SHA、固定提示（公开摘要）](protocol.public.json) · [历史题面查重](freshness_audit.json) · [数据构造论文](https://arxiv.org/html/2410.05229v1)

代码单独使用官方 **HumanEval+ v0.1.10** 新增断言。保持原 HumanEval 的同提示、入口函数、预算和四份已经验证的原始生成。只在 158 个上游参考代码通过完整扩展断言、原提示与入口相同的任务评估；候选必须同时通过原断言与扩展断言。采用原隔离执行器，沿用上轮对测试端 NumPy 数值比较的固定等价改写。代码复评改变的是断言，继续使用原提示；这部分成绩不与 P1 数学合成一个新总分。[HumanEval+ 固定发行](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10) · [原扩展执行和参考校验](../../olmo31_donor_topology_factorial/README.md)

## HumanEval+ 执行

| 实体 | 原断言通过且通过新断言 / 158 | 实际 EOS / 158 |
| --- | ---: | ---: |
| 倒数增益 | 66 | 53 |
| 未衰减供体 | 65 | 50 |
| Code 3.1 | 66 | 48 |
| Math 3.1 | 57 | 65 |

候选相对 Code 3.1 是 **3 胜、3 负**，扩展执行率差相对原最强教师 **0.00 个百分点［−3.16, +3.16］**。相对未衰减供体 **1 胜、0 负**，差 **+0.63［0, +1.90］**。三个对照的逐题实际重判结果与上轮使用相同扩展执行器的已保存结果完全一致。四臂使用原始代码续写，没有用新断言重新生成程序。分母排除一个提示变化实例及五个当前执行器未通过的上游参考。[逐题扩展执行、配对区间、原始输出指纹](code_scores.json)

## GSM-Symbolic P1 实际生成

| 实体 | 原数字正确 / 64 | 数字正确且 EOS / 64 | 显式正确且 EOS / 64 | 实际 EOS / 64 |
| --- | ---: | ---: | ---: | ---: |
| 倒数增益 | 24 | 13 | 12 | 13 |
| 未衰减供体 | 25 | 15 | 13 | 15 |
| Code 3.1 | 23 | 13 | 10 | 15 |
| Math 3.1 | 12 | 3 | 2 | 4 |

| 倒数增益的对照差，百分点 | 原数字正确（95% 区间） | 数字正确且 EOS（95% 区间） | 显式正确且 EOS（95% 区间） |
| --- | ---: | ---: | ---: |
| 最强完整教师 | +1.56［−9.38, +10.94］ | 0.00［−6.25, +6.25］ | +3.13［−4.69, +10.94］ |
| 未衰减供体 | −1.56［−10.94, +9.38］ | −3.13［−10.94, +4.69］ | −1.56［−9.38, +6.25］ |

候选对 Code 3.1 的真实正确 EOS 为 **3 胜、3 负**，对未衰减供体是 **2 胜、4 负**。这批新题没有复现上一轮小盲集的真实完成增益。结合 HumanEval+，外部复评保住了原最强教师的扩展程序通过数，数学与程序的配对结果均未确立对最强教师的优势。[完整分簇区间和原始文件校验值](math_scores.json) · [逐题胜负、输出词元量及原生入口](math_native_audit.json)

四臂共 **256/256** 个完整提示的真实缓存续步 argmax 与原生 SDPA 一致，零回退，续步 logits 相对误差最大 **0.849%**。实际生成的词元在本地分词器和统一评分分词器之间没有别名差异。已保存各臂全部生成的词元和逐题缓存核验结果。[实际解码对照](math_native_audit.json)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
scratch=/tmp/dry_disutil_20261218/olmo31_reciprocal_rope_gains/external
mkdir -p "$scratch"
curl -fLsS 'https://huggingface.co/datasets/apple/GSM-Symbolic/resolve/93b5b3758d9d9841ffe81d6cd2ae2b030685b078/p1/test.jsonl' \
  -o "$scratch/gsm-symbolic-p1.jsonl"
.venv/bin/python scripts/eval_olmo31_reciprocal_external.py freeze
flock -n /tmp/dry_disutil_20261218/cuda4.lease \
  .venv/bin/python -u scripts/eval_olmo31_reciprocal_external.py math --roles reciprocal donor_only --device cuda:4
flock -n /tmp/dry_disutil_20261218/cuda6.lease \
  .venv/bin/python -u scripts/eval_olmo31_reciprocal_external.py math --roles code31 math31 --device cuda:6
.venv/bin/python scripts/eval_olmo31_reciprocal_external.py report-math
.venv/bin/python scripts/eval_olmo31_reciprocal_external.py report-code
```

两个数学命令写入不同文件，可独立并行。代码阶段读取已封存的原生正式结果和匹配原始控制。所有选定训练外题和模型指纹均由 [独立评测入口](../../../../scripts/eval_olmo31_reciprocal_external.py) 校验。
