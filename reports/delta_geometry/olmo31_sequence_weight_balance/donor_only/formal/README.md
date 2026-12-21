# 仅 Math 差量的等参全量验收

冻结已有 **7,298,011,136** 参数实体。它使用序列折中档已落盘的 Math 更新，并恢复原 Code 的抑制列。生成沿用原 GSM8K 1,319 道、HumanEval 164 道的提示、词元顺序、截断长度、原生 BF16 分层 RoPE 和执行器。两位完整教师复用原全量结果。 [实体与构造](../construction.json) · [正式锁（公开摘要）](protocol.public.json) · [完整配对](scores.json)

| 实体 | GSM8K 原数字 / 1,319 | 正确且未截断 / 1,319 | HumanEval 执行 / 164 |
| --- | ---: | ---: | ---: |
| 完整 Code 3.1 | 849 | 726 | 77 |
| 完整 Math 3.1 | 695 | 529 | 67 |
| 仅 Math 差量 | 870 | 727 | 76 |

候选相对 Code 3.1 的数学原数字差为 **+1.59 个百分点［−0.76, +4.02］**，排除输出触顶后为 **+0.08［−2.05, +2.12］**，HumanEval 为 **−0.61［−3.66, +2.44］**。原主指标按任务等权并在每次配对重采样选择最强教师，候选差为 **+0.49［−1.48, +2.51］**，未确立超越。原数字提升 21 题，正确且未截断只提升 1 题，候选正确但触顶的题由 123 增到 143。

相对公共基座，**14,256** 道原通用题的三领域等权差为 **−0.082 个百分点［−0.244, +0.078］**。相对 Code 3.1 为 **−0.010［−0.109, +0.088］**。公共基座与候选在各题原提示和拼接选项的编码也逐值检查。三项及宏平均均通过原通用门槛。 [通用协议](../utility/protocol.json) · [公共基座与 Code 的原通用配对](../utility/scores.json)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m scripts.eval_olmo31_donor_formal run --device cuda:1
python -m scripts.eval_olmo31_donor_formal report
python -m scripts.score_olmo31_donor_utility run --device cuda:2
python -m scripts.score_olmo31_donor_utility report
```
