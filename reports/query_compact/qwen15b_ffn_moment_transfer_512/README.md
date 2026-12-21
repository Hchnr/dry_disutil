# Qwen2.5-1.5B 的 512 训练词元校准对照

复用 [固定宽度的三个零文本对照](../qwen15b_ffn_moment_transfer/README.md)。新增两个学生的每层 FFN 宽度均为 8,576，实际模型参数仍为 **1,494,169,088**，相对教师减参 **3.209481%**。门控、up 和 down 投影使用原 BF16 保留切片。

## 预锁校准输入

使用固定 WikiText-2 Raw v1 训练快照中的 `train-0000`、`train-0001`、`train-0002`、`train-0003`。用该教师的分词器各取开头 128 个 token，组成四条独立序列。合计 512 个不同的文档内位置，包含 224 种不同的词表 ID。构造只从该训练 JSONL 读取正文。两档共享一次形状为 4×128 的教师主干前向，统计每层 down 投影输入的激活，避免两套模型重复读取样本或执行前向。

| 模型 | 通道选择 |
| --- | --- |
| 512 token 纯激活 | 使用真实激活的均方乘下投影列的平方范数，取前 8,576。 |
| 512 token 权重保护 | 先保留完整权重矩分数最高的 85 个通道，再按同一采样激活排序填满剩余位置。85 是原实现保留宽度 1% 向下取整。 |

原完整矩的导出清单保留了通道集合。采用与旧成品匹配的 PyTorch FP32 矩阵乘法精度策略 `high` 重放权重公式，取得保护所用的前 85 个顺序位置，并验证 28 层前 8,576 个通道与旧检查点逐层完全相同。静态诊断中的 `highest` 策略在两档的前 85 个保护位置只重合 392/2,380 个。使用与成品匹配的设置发生在校准前向前。原三个零文本实体和逐文评测直接复用。

实机钩子记录到一次 `[4, 128]` 主干前向，关闭 KV cache，词表头调用 0 次。输出模型的校准收据都记录这次共享前向。2,380 个预定保护位置中，纯激活已保留 2,289 个。保护档因此实际替换 91 个保留位，共涉及 24 层，单层最多 15 个。

[冻结方案、训练快照和逐段哈希](plan.json)、[实际前向收据](calibration_audit.json)、[精度重放核对](prior_replay_precision.json)、[逐层保护位置](guard_diagnostics.csv)

## 开发集实测

使用原生 BF16、SDPA、2K 的 PG-19 与 C4 开发集。候选实体宽度和原检查点一致，五种学生与教师逐文配对。两个开发域相对教师的 PPL 配对 95% 区间上界都不超过 +2% 时，该新档进入原 PG-19/C4 独立留出。

| 开发集 | 教师 PPL | 零文本完整矩 PPL | 纯激活 PPL | 纯激活相对教师及配对 95% 区间 | 权重保护 PPL | 权重保护相对教师及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PG-19，50 篇 / 98,001 token | 14.7311 | 20.9994 | 16.0898 | +9.223% [+8.783%, +9.647%] | 16.0765 | +9.133% [+8.699%, +9.548%] |
| C4，128 篇 / 225,961 token | 14.0417 | 19.3647 | 15.6166 | +11.215% [+10.388%, +12.072%] | 15.6182 | +11.227% [+10.404%, +12.085%] |

| 同宽直接配对 PPL 变化 | PG-19 及 95% 区间 | C4 及 95% 区间 |
| --- | ---: | ---: |
| 纯激活相对零文本完整矩 | −23.380% [−24.878%, −22.060%] | −19.355% [−20.682%, −18.102%] |
| 权重保护相对纯激活 | −0.0826% [−0.1535%, −0.0112%] | +0.0105% [−0.0632%, +0.0971%] |

一批真实训练激活显著缩小了该宽度下零文本完整矩的质量差距。权重保护在 PG-19 的增益小于 0.1%，C4 的配对区间跨零。两种候选均越过两域质量门槛，止步开发。每个新增实体的 84 个 FFN 张量与原权重的保留切片逐元素相同，254 个非 FFN 张量逐元素相同。

[开发评分](development/summary.csv)、[逐篇 NLL](development/per_document.csv)、[直接配对](development/paired.csv)、[开发判定](development/decision.json)、[实体校验](physical_audit.json)

## 复现

[构造校验](preconstruction.sha256)、[评分前收据](development/freeze.json)

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
plan=reports/query_compact/qwen15b_ffn_moment_transfer_512/plan.json
.venv/bin/python scripts/qwen15b_ffn_moment_transfer_512.py --plan "$plan" --device cuda:6
.venv/bin/python scripts/score_qwen15b_ffn_moment_transfer_512.py --plan "$plan" --device cuda:6 development
.venv/bin/python scripts/score_qwen15b_ffn_moment_transfer_512.py --plan "$plan" --device cuda:6 holdout
```
