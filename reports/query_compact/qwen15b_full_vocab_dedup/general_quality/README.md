# Qwen2.5-1.5B 全词表去重的三项通用验收

复用项目冻结的 PIQA、ARC-Easy 和 HellaSwag 共 **14,256 题**。教师为完整 Qwen2.5-1.5B，学生为存储 149,805 个物理词表行、恢复 151,936 个逻辑输出的已验实体，参数从 1,543,714,304 降至 1,540,441,088（**0.21203509%**）。两者使用同一 tokenizer、原生 BF16 SDPA 和 Qwen2 RoPE。学生使用常规 Torch 纯权重推理路径。选项以每 Unicode 码点的条件对数似然排名；采用原协议的 10,000 次逐题配对 bootstrap。各任务的 95% 差值区间下界须 ≥ −3pp，三任务等权宏平均的下界须 ≥ −1pp。[冻结协议](protocol.json)

| 任务 | 题数 | 教师 | 去重实体 | 差值与 95% 区间（pp） |
| --- | ---: | ---: | ---: | ---: |
| PIQA | 1,838 | 76.006529% | 76.006529% | 0 [0, 0] |
| ARC-Easy | 2,376 | 71.590909% | 71.590909% | 0 [0, 0] |
| HellaSwag | 10,042 | 68.084047% | 68.094005% | +0.009958 [0, +0.029875] |
| 三任务宏平均 | 14,256 | 71.893828% | 71.897148% | +0.003319 [0, +0.009958] |

四个门槛全部通过。PIQA 和 ARC-Easy 的预测逐题一致；HellaSwag 只有一题从错变对。该题教师排名最高的两个选项每码点对数似然相差 7.70×10⁻⁵，去重模型的相同两项以 6.78×10⁻⁵ 的差距反向排序。未做长度归一化的选择在全部 14,256 题上保持相同。[正式结果](quality_gate.csv) · [逐题预测](quality_gate_per_item.csv) · [门槛判定](quality_gate_decisions.json)

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/score_qwen15b_vocab_general.py freeze
.venv/bin/python -u scripts/score_qwen15b_vocab_general.py evaluate
```
