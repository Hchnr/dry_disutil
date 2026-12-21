# OLMo 3 32B 4.045168% 的固定宽度条件成组对照

上一份分层均衡的 **4.045168%** 实体通过 C4 开发，PG-19 相对教师的 PPL 配对区间上界为 **+2.16327%**。与 3.313229% 旧宽度锚点同篇比较，PG-19 有 **46/50** 篇、C4 有 **120/128** 篇的 NLL 上升。PG-19 逐篇的词元平均 NLL 差中位数为 **+0.00351 nat**。对旧实体逐一去掉一篇 PG-19 后重复原配对 bootstrap，上界落在 **+2.06091%–+2.20051%**，50 次均超过 **+2%**。这次冻结同一个 **30,929,622,016** 参数预算、全部 64 个 FFN 逐层宽度和 **1.703%** Q/K 锚点，检验在新增删减时显式计入已删除通道的联合输出扰动。[分层均衡压力档](32b_ffn_balanced_pressure.md) · [3.313229% 锚点](32b_ffn_diagonal_controls.md) · [预注册设计](32b_ffn_conditional_group_freeze.json)

每层固定保留旧宽度锚点的所有删除通道。待追加的通道池按原双目标单通道代价排序，容量为该层固定新增数的 **3 倍**。从权重得到每层输入的逐坐标均值和方差，在此基础上解析近似 SwiGLU 的通道交叉二阶矩。通道交叉矩包含均值乘积和门、up 路径线性化后的共享输入项。再乘以这两个通道的下投影经 post-FFN RMS 导数变换后的内积，估计一对删除通道的局部输出交互。

新增集合的优化代价以旧双目标单通道代价为对角项，再加新增通道与固定已删通道的交互，以及新增集合内每个不同通道对的交互。该式沿用先前成组方法的半独立、半成组权重，从已固定锚点开始按最小边际代价稳定贪心。在某层贪心集合的同一解析代价不低于原集合时，该层回用原集合。构造消耗 **0** 个校准词元、**0** 次语言模型前向、**0** 次反向。最终只测试一个物理掩码。[条件成组构造](../../scripts/olmo32b_ffn_conditional_group.py)

实体评分沿用原生 GQA、逐层 RoPE、BF16 双卡分片和原冻结开发样本。两个开发集相对教师的 PPL 配对 95% 区间上界都不超过 **+2%** 时，才按原规则评分三个语言留出。[原版 32B 协议](32b_freeze_layer_rope.json)

## 权重掩码和解析代价

用同一套原双目标风险逐位重算 3.313229% 锚点和 4.045168% 标量对照，两个掩码均完全匹配。成组档完整保留 **33,792** 个旧锚点删除通道，在新增的 **15,360** 个删除通道中替换 **1,252** 个，占 **8.15%**。按每 16 层计，替换数为 **251 / 151 / 326 / 524**。两个 4.045168% 实体共用 **47,900/49,152** 个删除通道，全部物理宽度逐层相同。

固定宽度下，解析条件代价在 64 层均下降，相对下降幅度的中位数为 **0.58984%**。最明显的相对变化在第 1 层，为 **52.98%**，该层原条件代价为 **1.1951×10⁻⁶**。第 64 层替换 **62** 个新增删除通道，其同层条件代价下降 **3.35086%**。这些数字衡量权重近似的局部扰动，整模效果由下游 PPL 对照判断。[冻结评分协议](32b_ffn_conditional_group_scoring_freeze.json)

## 冻结开发集结果

| 开发集 | 条件成组相对教师的 PPL 变化［配对 95% 区间］ | 相对 4.045168% 同宽标量档 | 相对 3.313229% 旧宽度锚点 |
| --- | ---: | ---: | ---: |
| PG-19，50 篇 | +1.85317% ［+1.57553%, +2.15292%］ | −0.00067% ［−0.03686%, +0.03320%］ | +0.44489% ［+0.33789%, +0.55473%］ |
| C4，128 篇 | +1.35196% ［+1.23422%, +1.47672%］ | −0.00423% ［−0.02985%, +0.02141%］ | +0.37956% ［+0.32319%, +0.43961%］ |

相对同预算、同逐层宽度的标量档，两域实际 PPL 变化均小于 **0.005%**，配对区间均跨零。PG-19 上界较上一档降低 **0.01035** 个百分点，仍超过冻结门槛。C4 通过，条件成组档未获留出准入。这个干预在原权重代理上改进了通道组合，在两项整模开发上仍处于原同宽档的波动范围。相对最早的 4.045168% 压力档，PG-19 和 C4 PPL 分别下降 **0.15456%** 和 **0.15983%**，幅度与之前固定分层修复接近。[完整配对结果与上一档逐一留一诊断](32b_ffn_conditional_group_results.json) · [178 篇逐篇 NLL](32b_ffn_conditional_group_development_per_document.csv)

严格重载 **30,929,622,016** 个 BF16 参数。全部 **256** 个 Q/K 张量逐值匹配原锚点，**192** 个 gate、up、down 张量的缩窄形状通过检查。[64 层物理宽度和代理代价](32b_ffn_conditional_group_layers.csv)

后续在同一实体掩码和全部物理宽度上，用 **3,072** 个训练词元拟合新增删除的 FFN 残差并折叠至保留列。对未折叠实体的两域配对 PPL 变化为 **−0.00634%** 和 **+0.00005%**，PG-19 教师上界仍为 **+2.14743%**。[小样本 FFN 残差折叠](32b_ffn_residual_fold.md)

## 复现

沿用官方源文件、Q/K 锚点和两个已经物理评分的 FFN 对照。构造读取同一权重，原生评分入口在两开发集通过后才顺序检查固定留出。

```bash
project="$PWD"
run_dir=/tmp/dry_disutil_20261218/olmo32b
out="$run_dir/ffn_conditional_group"
base="$run_dir/gqa_bounded_axes/bounded_axes/overlay/overlay.json"
base_result="$project/reports/query_compact/32b_gqa_bounded_axes_results.json"
cd "$run_dir/frozen_layer_rope/workspace"
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1

"$project/.venv/bin/python" "$project/scripts/olmo32b_ffn_conditional_group.py" \
  --source "$run_dir/source" --base-overlay "$base" --base-result "$base_result" \
  --reference "$run_dir/ffn_diagonal/freeze.json" --anchor "$run_dir/ffn_diagonal_controls" \
  --previous "$run_dir/ffn_balanced_pressure" --output "$out"

"$project/.venv/bin/python" "$project/scripts/score_olmo32b_ffn.py" \
  --source "$run_dir/source" --development "$run_dir/frozen_layer_rope" \
  --holdout "$run_dir/holdout_layer_rope" --base-overlay "$base" --base-result "$base_result" \
  --output "$out" --profile "$out/profile.json" --mask "$out/mask.safetensors"
```
