# OLMo 3.1 `fused31_transfer` 三项通用复评

只评分已经导出的 `fused31_transfer`，完整公共底座与稠密 `directional-code31` 均使用原逐题缓存。压缩实体 **6,932,262,912** 参数，两份完整参照均为 **7,298,011,136**，实际少 **365,748,224（5.011615%）**。实体在原融合权重上使用冻结的 Q/K 与 FFN128 拓扑，正常入口按原生 BF16 SDPA 加载。[冻结协议](protocol.json) · [实体校验与权重指纹](../fused31_transfer.json)

同用 PIQA 1,838、ARC-Easy 2,376、HellaSwag 10,042 道原题。验证了三者 tokenizer 对 14,256 个提示与 53,345 个提示拼接选项的 token ID 逐值相同，同题标签、目标 token 数和 Unicode 码点数也逐项相同。沿用 FP32 融合交叉熵、每 Unicode 码点条件对数似然排序、滑窗层原始 RoPE 和全注意力层 YaRN。按 10,000 次同题配对 bootstrap 单独比较两个参照，单项下界门槛 −3pp，三项等权宏平均下界门槛 −1pp。[公共底座原协议](../../../query_compact/quality_gate_protocol.json) · [稠密 directional 原评分协议](../../math_delta_code_revision_general/protocol.json)

| 任务 | 压缩实体准确率 | 相对公共底座与配对 95% 区间（pp） | 相对稠密 directional 与配对 95% 区间（pp） |
| --- | ---: | ---: | ---: |
| PIQA | 78.400435% | −0.217628 [−0.816104, +0.326442] | −0.272035 [−0.870511, +0.326442] |
| ARC-Easy | 81.734007% | +0.925926 [+0.168350, +1.683502] | +1.052189 [+0.294613, +1.809764] |
| HellaSwag | 73.969329% | −0.667198 [−0.936069, −0.388369] | −0.707030 [−0.965943, −0.438160] |
| 三项等权宏平均 | 78.034590% | **+0.013700 [−0.316074, +0.343321]** | **+0.024374 [−0.306795, +0.358408]** |

相对两个参照，三项和宏平均均通过原通用门槛。宏平均与两份参照没有可分辨差异，ARC-Easy 的改善和 HellaSwag 的回落在同题区间中都可见。[正式逐任务和宏配对](quality_gate.csv) · [逐题配对](quality_gate_per_item.csv) · [门槛判定与原始文件指纹](quality_gate_decisions.json)

每题保存各选项的完整对数似然、字符数、token 数、两种排序的预测与正确性。[PIQA 原始评分](raw/piqa/piqa.jsonl) · [ARC-Easy 原始评分](raw/arc_easy/arc_easy.jsonl) · [HellaSwag 原始评分](raw/hellaswag/hellaswag.jsonl)

## 复跑

```bash
export PYTHONPATH=src:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/score_olmo31_fused_transfer_choices.py freeze --device cuda:2
.venv/bin/python -u scripts/score_olmo31_fused_transfer_choices.py evaluate --device cuda:2
```
