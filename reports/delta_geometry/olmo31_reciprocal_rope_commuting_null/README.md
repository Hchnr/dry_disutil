# 同剂量、与 RoPE 可交换的增益对照

在原倒数增益触及的 **1,051 个低频平面**上，保持各平面内 Q、K 互为倒数的同幅缩放，使其在实数中保留所有相对距离的 QK 系数。实际 BF16 写回剂量与原倒数干预相差 **+0.000379%**。在已评过的 20 道数学与 12 道程序上，可交换对照改变了 **11 道数学和 1 道程序**的生成，复现了 **1 道仅改变严格格式得分**的数学增益。正确数字且真实 EOS 仍逐题与未衰减供体相同。原倒数干预把其中 **2 道**从 1,024 词元触顶变成正确 EOS，对照里两题仍触顶。 [事后评分和逐题元数据](results.json)

| 模型 | 严格数学 / 20 | 原数字 / 20 | 原数字且真 EOS / 20 | 盒装格式兼容 / 20 | 实际程序执行 / 12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 未衰减供体 | 15 | 18 | 17 | 17 | 4 |
| 同剂量常规衰减 | 14 | 17 | 17 | 16 | 4 |
| 同剂量可交换对照 | 16 | 18 | 17 | 16 | 4 |
| 原倒数增益 | 19 | 19 | 19 | 19 | 4 |

可交换对照改写 `gsm8k-author-train-0206`，实际正确收束状态与原供体一致。同一对照在 `gsm8k-author-train-6265` 丢失了终末盒装格式判定，数字与 EOS 仍正确。`gsm8k-author-train-1750` 与 `gsm8k-author-train-4946` 在原倒数干预后分别用 **675**、**665** 个生成词元写出正确答案并终止。三份同供体权重通过的是同一批 4 道程序。

在原等权数学与代码口径，原倒数增益相对可交换对照的严格得分差为 **+7.5 个百分点 [0, +15.0]**，正确数字加真实 EOS 为 **+5.0 [0, +12.5]**。这份事后对照表明，同剂量 BF16 变换可以改变续写与格式，但本次可交换变换没有复制两道真实完成收益。两项配对区间包含零，这 32 道已用题只提供机制诊断。

## 零样本权重对照

用同一物理 `donor_only` 作锚，只读取原倒数增益包与原生 Q/K 增益。每个实际被原干预改动的 RoPE 平面，按原最大实际平方位移的坐标取符号。给平面两条 Q 轴同乘 (e^a)，两条 K 轴同乘 (e^{-a})。平面内缩放为标量 (S=e^aI)，因此实数中 (S R_delta S^{-1}=R_delta)。这使同一组标准化 Q/K 对任意距离的旋转点积不变。每平面幅度以 BF16 可达平方位移包夹原目标，再按固定顺序选上下档配平整层剂量。构造只读参数，使用零数据和零前向。 [冻结规则（公开摘要）](protocol.public.json)

同一批 **1,051 个低频平面**、**4,204 个实际增益坐标**。实写总平方位移 **144.268979702**，原倒数增益为 **144.268432978**，差 **+0.000379%**。逐层相对偏差最大 **0.01739%**、中位 **0.00119%**。平面剂量绝对误差之和约为原总剂量的 **1.356%**。64 张 Q/K 增益存为 BF16，物理参数仍 **7,298,011,136**。 [落盘回读、物理剂量与 SHA](construction.json)

| 相对距离 | 原倒数增益 BF16 系数变化 | 可交换对照 BF16 系数变化 |
| ---: | ---: | ---: |
| 0 | 0.02807% | 0.02969% |
| 8 | 0.06006% | 0.02981% |
| 32 | 0.21920% | 0.02976% |
| 128 | 0.85676% | 0.02980% |
| 512 | 3.22847% | 0.03485% |
| 1,024 | 5.97476% | 0.04829% |

表为逐层相对 Frobenius 变化中位数，使用各层原训练频率。对照四个乘积在 BF16 写回前的最大相对误差约 **(3.39	imes10^{-17})**。1,024 词元处，实写系数残差中位数比原倒数增益小约 **124 倍**。这里比较的是标准化 Q/K 坐标上的系数，实测生成还包含 BF16 归一化乘增益、旋转和注意力的有限精度。 [逐层系数数据](construction.json) · [原始倒数实验](../olmo31_reciprocal_rope_gains/README.md)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/olmo31_commuting_rope_gain_null.py freeze
flock -n /tmp/dry_disutil_20261218/cuda2.lease .venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
import torch
from scripts import olmo31_commuting_rope_gain_null as study

study.RAW = Path(mkdtemp(prefix="drydistill-rope-commuting-null-"))
study.RESULT = study.RAW / "results.json"
study.run(torch.device("cuda:2"))
print(study.RESULT)
PY
```

| 文件或凭据 | SHA-256 |
| --- | --- |
| 协议 | `7461c6ae1e93ed4d41232e9407f5bd6167174cda436dfea00ec9b2d825d94a15` |
| 构造回执 | `2f7269b9958467d7099c18e01ff103dc3c47cb52f684d943cfc4592957ef4002` |
| 物理增益文件 | `de9f181a5a042833a76056d0a51a90e5ae9fae41785cb4ce7e7e48321d51f417` |
| 逐题原始生成 | `ad3e1ee186fbcab47b67b266153477270e9eb1979de2b7d8c28bb5c48fecb8e1` |
| 事后评分 | `b66930e48386a0f0cb453ebe93619408eeba8b242c7041873e81d9e5eb737291` |

[评测和构造脚本](../../../scripts/olmo31_commuting_rope_gain_null.py)
