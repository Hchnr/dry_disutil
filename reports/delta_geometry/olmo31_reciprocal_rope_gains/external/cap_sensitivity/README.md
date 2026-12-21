# P1 数学答复的 512 到 1,024 词元上限敏感性

上一轮新 P1 数值变体上，倒数增益模型在 512 上限内真正 EOS 且正确 **13/64**，未衰减供体为 **15/64**。这次事后敏感性检验只把同一 64 道题的输出上限放宽到 1,024 个词元。主比较为同一原生 BF16 倒数增益模型与精确未衰减供体，两份权重和原题设置继续固定。主指标沿用正确数字与真实 EOS，按 32 个原模板分簇配对，另报原数字和显式正确 EOS。[冻结敏感性方案](protocol.json) · [原 512 词元复评](../README.md)

## 接续与数值同一性

每组保留原顺序、**16** 行批量和 **768** 的原缓存容量，原模型先按原生 SDPA 读取真实题面，之后使用原 BF16 缓存解码。逐词元验证历史输出；提前自然结束的行仍在同一生成位置结束。直到第 512 个生成词元被选出，原本触顶行的缓存都保持原形状。此时只复制活动行已经写入的 K/V，复制后逐位核对，再分别用容量 768 和 1,280 的两个缓存对同一第 512 词元做一次原生步进。第 **513** 个动作在两边一致才让 1,280 容量继续生成。这保证主结论来自已核历史的接续，首个超出旧预算的动作也经过相同键值与不同容量的对照。早期 EOS 行保持停止，模型自然 EOS 和新上限继续使用原评分规则。[缓存迁移和配对实现](../../../../../scripts/replay_olmo31_p1_cap.py)

## 主比较

| 指标 | 倒数增益 512 → 1,024 | 未衰减供体 512 → 1,024 | 1,024 时倒数增益减去供体，百分点（95% 区间） |
| --- | ---: | ---: | ---: |
| 原数字正确 | 24 → 46 / 64 | 25 → 49 / 64 | −4.69［−14.06, +4.69］ |
| **数字正确且真实 EOS** | **13 → 43 / 64** | **15 → 43 / 64** | **0.00［−6.25, +6.25］** |
| 显式正确且 EOS | 12 → 38 / 64 | 13 → 35 / 64 | +4.69［−4.69, +14.06］ |

延长后两臂都多完成大量正确答案，候选多 **30** 道、未衰减供体多 **28** 道。以真实正确 EOS 比较，候选与供体的差由旧预算下 **−3.13** 个百分点变成 **0.00**，增量之差 **+3.13［−6.25, +12.50］**。原来未自然结束的 51 / 49 道中，31 / 29 道随后真实 EOS，其中 30 / 28 道数字正确。旧上限明显压制两个模型的完成率。放宽后两者在主指标上同分，配对区间仍容纳相对改善和退化。[主比较逐模板配对](scores_primary.json)

两臂各 **64/64** 条历史词元完全相同，原有 **13/13** 和 **15/15** 个早期 EOS 都在原位置。全部 **51 / 49** 个活动缓存通过逐位校验和第 513 动作对照。每臂实跑约 199 秒，GPU 张量峰值约 **29.92 GiB**。实际输出延续的是原来的 token 历史和缓存，每臂保留逐题结果和首个超限动作。[原始结果 SHA 与计量](scores_primary.json)

## 同上限的两位原教师

| 实体 | 原数字正确 512 → 1,024 | 数字正确且 EOS 512 → 1,024 | 显式正确且 EOS 512 → 1,024 |
| --- | ---: | ---: | ---: |
| 倒数增益 | 24 → 46 | 13 → 43 | 12 → 38 |
| 未衰减供体 | 25 → 49 | 15 → 43 | 13 → 35 |
| Code 3.1 | 23 → 50 | 13 → 47 | 10 → 42 |
| Math 3.1 | 12 → 34 | 3 → 28 | 2 → 26 |

每项以 64 题为分母。以同为 1,024 词元的结果比较，候选相对每次分簇重采样的最强原教师，数字正确且真实 EOS 差 **−6.25 个百分点［−14.06, +1.56］**。原数字差 **−6.25［−17.19, +3.13］**，显式正确且 EOS 差 **−6.25［−17.19, +3.13］**。Code 3.1 的正确 EOS 从 13 增至 47，达到组内最高。四臂合计 **256/256** 个 512 历史前缀逐词元一致，**47/47** 个旧早期 EOS 仍在同一位置，**209/209** 个触顶槽通过逐位原生缓存检查及两种容量下首个新增动作一致检查。[四臂统一预算结果与实际生成 SHA](scores_all.json)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/replay_olmo31_p1_cap.py freeze
flock -n /tmp/dry_disutil_20261218/cuda4.lease \
  .venv/bin/python -u scripts/replay_olmo31_p1_cap.py run --role reciprocal --device cuda:4
flock -n /tmp/dry_disutil_20261218/cuda6.lease \
  .venv/bin/python -u scripts/replay_olmo31_p1_cap.py run --role donor_only --device cuda:6
.venv/bin/python scripts/replay_olmo31_p1_cap.py report
flock -n /tmp/dry_disutil_20261218/cuda4.lease \
  .venv/bin/python -u scripts/replay_olmo31_p1_cap.py run --role code31 --device cuda:4
flock -n /tmp/dry_disutil_20261218/cuda6.lease \
  .venv/bin/python -u scripts/replay_olmo31_p1_cap.py run --role math31 --device cuda:6
.venv/bin/python scripts/replay_olmo31_p1_cap.py report --include-teachers
```

原始词元、EOS 位置和缓存接缝动作保存在 `results/ifeval_fusion/olmo31_reciprocal_rope_gains/external/cap_sensitivity/`。
