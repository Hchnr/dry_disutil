# 固定掩码 0.75 供体的外部复评

使用已经完成原专项的固定掩码 0.75 BF16 实体。权重 SHA 为 `33a0a644ffb511bdca87fbd74449644527c1d79aed9050283760bba8be8ad512`。评测前冻结外部 96 道 P1 数值变体、158 道 HumanEval+、相同提示及旧对照原始记录的校验值。此次复评新增构造词元、拟合和模型改写均为零。旧轨迹、边界舍入矩阵与两位教师保持原有对照身份。P1 的 96 道题与之前一轮外部报告相同，用于比较同参配方的外部表现。HumanEval+ 沿用原程序题面的模型生成，增量证据来自更广的执行断言。[外部锁（公开摘要）](protocol.public.json) · [固定 0.75 实体](../fixed_masked.json) · [同源对照](../../boundary_rounding/external/README.md)

## HumanEval+ 实际执行

固定掩码 0.75 通过 **67/158** 道。原边界舍入加倒数增益同样通过 67 道，同题差 **0.00 个百分点 [−1.90, +1.90]**。最强完整原教师 Code 3.1 通过 66 道，差 **+0.63 [−2.53, +3.80]**。Math 3.1 通过 57 道。相对自己的参照系原边界舍入纯供体 65 道，差 **+1.27 [0, +3.16]**。执行使用同一批参考实现本身已通过的原断言与扩展断言。[逐题执行和配对区间](code_scores.json)

## GSM-Symbolic P1 数值变体

原生 BF16 贪心固定上限 1,024 词元。96 道均用原生预填首词元初始化，普通缓存与 Flash 缓存路径在下一词元检查中一致。80 条活动轨迹在切换缓存容量时核对下一步动作一致。以下两个数依次是“原数字正确 / 正确且真实 EOS”。[分组结果与原始文件哈希](math_scores.json)

| 模型 | 原 64 道同集复现 | 另 32 道模板变体 | 合并 96 道 |
| --- | ---: | ---: | ---: |
| 固定掩码 0.75，含 Q/K 增益 | 49 / 45 | 22 / 22 | 71 / 67 |
| 边界舍入供体，含 Q/K 增益 | 47 / 45 | 24 / 22 | 71 / 67 |
| 边界舍入纯供体 | 44 / 42 | 22 / 20 | 66 / 62 |
| 原轨迹供体，含 Q/K 增益 | 46 / 43 | 25 / 24 | 71 / 67 |
| Code 3.1 | 50 / 47 | 20 / 20 | 70 / 67 |
| Math 3.1 | 34 / 28 | 19 / 17 | 53 / 45 |

合并 48 个模板配对重采样时，固定掩码相对最强原教师的原数字差 **+1.04 个百分点 [−7.29, +8.33]**，正确加真实 EOS 差 **0.00 [−7.29, +7.29]**。相对边界舍入加增益的真实 EOS 差 **0.00 [−4.17, +4.17]**。更严格的显式答案且真实 EOS 为 **62/96**，边界舍入加增益 **59/96**、Code 3.1 **60/96**。对最强教师的差 **+2.08 [−7.29, +11.46]**。固定掩码与边界舍入两份融合实体在两个外部主口径上同分，严格完成和代码执行的配对区间仍包含零。[按模板配对的分项](math_scores.json)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
runner=scripts/eval_olmo31_fixed_scalar_external.py
.venv/bin/python "$runner" freeze
flock -n /tmp/dry_disutil_20261218/cuda6.lease .venv/bin/python -u "$runner" math --device cuda:6
.venv/bin/python "$runner" report-math
.venv/bin/python "$runner" report-code
```

数学 96 道原生运行约 293 秒。断言运行复用相同冻结的程序续写。逐题生成保存在 `results/ifeval_fusion/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/external/`。
