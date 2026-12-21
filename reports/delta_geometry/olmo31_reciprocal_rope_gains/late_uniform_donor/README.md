# 晚层 Math 差量的单系数、同剂量对照

检验倒数 Q/K 增益的效果是否依赖先前通过轨迹选出的 Math 差量深度分配。原仅供体模型只改变第 17–32 层 FFN 的 down 投影，并排除原先冻结的每层 128 列。其两组实际浮点合并系数分别为 **0.67343** 和 **0.75000**。此前的均匀档同时衰减 Code 列、向全 32 层写入 Math 差量，并在 BF16 舍入阈值做逐坐标补点。本次固定原仅供体模型的层与列支持，用统一系数形成独立对照。[原轨迹选择与三个构造臂](../../olmo31_sequence_weight_balance/README.md) · [原仅供体实体](../../olmo31_sequence_weight_balance/donor_only/construction.json) · [本轮冻结条件（公开摘要）](protocol.public.json)

首次在共同支持上直接写回 $\operatorname{BF16}(W_{\mathrm{Code}}+\lambda(W_{\mathrm{Math}}-W_{\mathrm{Code}}))$。一个系数的目标为原仅供体模型的实际 BF16 平方位移 **2.18105047**。预锁搜索得到最近实测端点 **2.06689774**，相对偏低 **5.23%**，超过 **0.25%** 的物理容差，未导出或评分。随后另行冻结一个舍入边界对照，在同一全局标量搜索的相邻两个 BF16 端点之间，只对确实跃迁的坐标按固定随机排列选取上端点，匹配实际总剂量。该版本有明确的逐坐标边界舍入规则。另一新实体在此基础上逐位复用原倒数 Q/K 增益包。四臂分别为原依据轨迹分配的仅供体、原仅供体加倒数增益、单系数仅供体、单系数仅供体加倒数增益，均为 **7,298,011,136** 个参数。支持和目标剂量继承了原实验；原实验两次构造共重放 256,392 个输入位置、162 次主干前向。本轮系数只由权重距离确定，构造没有新增校准词元、模型前向或反向。[原实际拟合](../../olmo31_sequence_weight_balance/fit.json) · [首次物理剂量失败](strict_failure.json) · [后续舍入预锁（公开摘要）](boundary_rounding/protocol.public.json) · [舍入版本入口](../../../../scripts/olmo31_late_uniform_rounding.py)

沿用上一轮倒数增益的 20 道 GSM 与 12 道真实执行程序，同一提示、数学 1,024 和代码 384 个词元的原锁预算及 BF16 解码。原两臂结果按 SHA 复用，新两臂从各自落盘检查点自由生成。主要数学口径为原数字正确加实际 EOS，辅报原数字和显式 EOS。代码用原执行协议。用原配对重采样分别计算各父模型内的倒数增益作用及差分。本轮所测为已使用的机制诊断集。[诊断原结果](../README.md) · [题目和原输出指纹（公开摘要）](protocol.public.json)

## 实体剂量

新的冻结舍入对照使用相邻全局标量 **0.749996066** 和 **0.749996424**，实写平方剂量从 **2.066897739** 跳到 **2.347867356**。固定种子在 **33,871,254** 个确实跃迁的系数中选 **13,760,372** 个取上端点，两者之间的实写剂量为 **2.181050470806**，与已测追踪供体目标 **2.181050470193** 的相对误差为 **2.81×10⁻¹⁰**。两个新检查点均为原生 BF16，355 张张量全量逐项重读。递加的倒数增益由既有增益包给定，FFN 权重直接复用新供体实体。[实际剂量](boundary_rounding/dose.json) · [仅供体实体](boundary_rounding/uniform_donor.json) · [加固定增益实体](boundary_rounding/uniform_reciprocal.json)

独立重读落盘的两路 Math 差量，整体方向余弦为 **0.98841**。非零坐标并集为 362,607,533 个，其中 **320,869,972** 个在两臂逐位相同。第 17–24 层占 16 个晚层总能量的比例由原轨迹选择的 **45.98%** 改为新对照的 **50.07%**。同总剂量的深度重分配与边界舍入同时进入新对照，对配对行为差异应按这两项实际改动解释。[独立权重几何核验](boundary_rounding/weight_geometry.json)

## 四臂配对结果

| 实体 | 数学原数字 / 20 | 数字正确且真实 EOS / 20 | 显式正确且 EOS / 20 | 程序执行 / 12 |
| --- | ---: | ---: | ---: | ---: |
| 原轨迹选择的供体 | 18 | 17 | 15 | 4 |
| 原轨迹选择的供体加固定增益 | 19 | 19 | 19 | 4 |
| 同剂量单标量加边界舍入供体 | 17 | 17 | 16 | 4 |
| 同剂量单标量加边界舍入供体及固定增益 | 19 | 19 | 17 | 4 |
| Code 3.1 | 16 | 16 | 15 | 4 |
| Math 3.1 | 14 | 14 | 12 | 3 |

两个父模型的主口径逐题相同，叠加固定增益后的两个实体也逐题相同。两路增益都将原本触顶的 `gsm8k-author-train-1750` 与 `gsm8k-author-train-4946` 变为正确真实 EOS，并保持完全相同的程序通过集合。倒数增益在两种父模型上的任务等权效果均为 **+5.0 个百分点［0, +12.5］**，两者的效果差为 **0.0［0, 0］**。新对照加固定增益相对最强原教师仍为 **+7.5［0, +15.0］**。零宽度差分区间来自本批逐题指标相同，外部题面效应仍待检验。[固定诊断逐项配对区间与结果 SHA](boundary_rounding/scores.json)

新旧裸父有 13 道数学和 1 道程序的词元不同，新旧加增益实体有 6 道数学的词元不同，程序实际生成逐题相同。显式 EOS 中，新加增益实体的两道落差都是正确数字以行内 LaTeX 盒装格式表达，且均真实 EOS。两份新实体各 **32/32** 个原生缓存续步检查通过，无回退。已反复观察的这批题显示，保留先前选出的晚层支持及剂量后，原轨迹选择的深度系数可由上述同剂量构造替换，复现主要正确收束与执行分。原剂量的先验依赖以及新增边界舍入仍是这一结论的条件。

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
scratch=/tmp/dry_disutil_20261218/olmo31_reciprocal_rope_gains/late_uniform_donor
mkdir -p "$scratch"
.venv/bin/python scripts/olmo31_late_uniform_donor.py freeze
flock -n /tmp/dry_disutil_20261218/cuda4.lease \
  .venv/bin/python -u scripts/olmo31_late_uniform_donor.py build --device cuda:4 > "$scratch/build.log" 2>&1
flock -n /tmp/dry_disutil_20261218/cuda4.lease \
  .venv/bin/python -u scripts/olmo31_late_uniform_rounding.py build --device cuda:4
flock -n /tmp/dry_disutil_20261218/cuda6.lease \
  .venv/bin/python -u scripts/olmo31_late_uniform_rounding.py run --role uniform_donor --device cuda:6
flock -n /tmp/dry_disutil_20261218/cuda4.lease \
  .venv/bin/python -u scripts/olmo31_late_uniform_rounding.py run --role uniform_reciprocal --device cuda:4
.venv/bin/python -u scripts/olmo31_late_uniform_rounding.py report
```

第一条物理构造命令在预锁匹配容差处停止并保留日志，随后使用独立预锁的舍入对照构造。两条生成命令可在对应 GPU 上并行。原始接续保存在 `results/ifeval_fusion/olmo31_reciprocal_rope_gains/late_uniform_donor/boundary_rounding/`。
