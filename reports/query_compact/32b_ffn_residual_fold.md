# OLMo 3 32B 4.045168% 的小样本 FFN 残差折叠

上一份同宽条件成组实体在 PG-19 开发集的相对教师 PPL 上界为 **+2.15292%**，低于早期均衡压力档，仍超过原定 **+2%** 门槛。它在换删 **1,252** 个通道后几乎复现了均衡档的整模 PPL。这次保留上一个实体的 **30,929,622,016** 个参数、全部 64 层宽度、全部 **49,152** 个 FFN 删除通道和 Q/K 锚点，在原保留 FFN 下投影列中折叠一个小的输出残差。修复只针对相对 3.313229% 旧宽度锚点新增删除的 **15,360** 个通道。[条件成组对照](32b_ffn_conditional_group.md) · [3.313229% 锚点](32b_ffn_diagonal_controls.md) · [冻结构造](32b_ffn_residual_fold_freeze.json)

从官方固定 revision 的 WikiText-2 `train` 选八个不同文本组，每组用固定哈希确定一段 **512** 词元。六段共 **3,072** 个词元用于拟合，另外两段共 **1,024** 个词元只记录拟合后的局部误差。唯一输入词元总数为 **4,096**。两组文本都来自训练分片，整模评分使用原 PG-19/C4 开发和独立留出。构造只执行一次未修复学生的原生批量前向，反向更新次数为零。[固定 WikiText-2 训练来源](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet) · [逐段 token 位置及哈希](32b_ffn_residual_fold_freeze.json)

冻结后，用同一 tokenizer 对八个片段和原 **50 篇 PG-19、128 篇 C4 开发文档**做连续 64 词元的精确重叠检查，结果为零。该检查只记录重叠证据，片段顺序和拟合过程由此前冻结文件决定。

对于每个新增被删的 SwiGLU 通道，用该层当时的学生输入和教师的原 gate、up 行恢复其局部激活。对每个拟合目标，选择与其训练激活绝对余弦最近的 **4** 个保留通道，以单位范数坐标解 **0.10** 岭正则的线性组合。将预测系数乘以教师原下投影列，以 **0.5** 强度累加至保留列，并在转换为 BF16 前将每列的总更新约束在其原范数的 **10%** 内。所有层都在同一未修复学生轨迹上拟合。候选只改原有 `down_proj` 权重，完整保留既有图结构和物理张量尺寸。[残差折叠脚本](../../scripts/olmo32b_ffn_residual_fold.py)

只评分这一份冻结修复实体。原 PG-19 和 C4 两个开发集相对教师的配对 95% PPL 区间上界都不超过 **+2%**，才进入原三个语言留出。[原 32B 评分协议](32b_freeze_layer_rope.json)

## 局部残差恢复与实体审计

单次前向覆盖 64 层全部 **15,360** 个新增删除通道，最终写入 **49,804** 个发生实际 BF16 改变的保留列。按层计算下投影更新的相对范数，中位数 **0.965%**，最高 **1.590%**。物理逐张量核验确认 **256** 个 Q/K 张量与 **128** 个 gate/up 张量逐值相同，只改了 **64** 个原尺寸的下投影矩阵。[逐层 BF16 审计和局部误差](32b_ffn_residual_fold_diagnostics.json) · [冻结评分协议](32b_ffn_residual_fold_scoring_freeze.json)

| 局部诊断 | 归一前平方误差降幅 | RMS 后平方误差降幅 | RMS 后误差改善层数 |
| --- | ---: | ---: | ---: |
| 3,072 个拟合词元 | 15.856% | 12.687% | 64 / 64 |
| 1,024 个未参与拟合的训练分片探针词元 | 4.768% | 1.323% | 34 / 64 |

表中先对每层的平方误差求和，再算 64 层合计的相对降幅。局部目标来自同一未修复学生轨迹上保留输出与新增删除输出之和。未参与拟合的探针在 RMS 后的逐层改善中位数为 **0.0446%**。后续整模评分测量折叠权重经过所有层传播后的 PPL。

## 冻结开发集结果

| 开发集 | 折叠档相对教师的 PPL 变化［配对 95% 区间］ | 相对未折叠同掩码实体 | 相对 3.313229% 旧宽度锚点 |
| --- | ---: | ---: | ---: |
| PG-19，50 篇 | +1.84671% ［+1.56846%, +2.14743%］ | −0.00634% ［−0.02576%, +0.01420%］ | +0.43853% ［+0.32724%, +0.54969%］ |
| C4，128 篇 | +1.35201% ［+1.23517%, +1.47607%］ | +0.00005% ［−0.00871%, +0.00896%］ | +0.37960% ［+0.32412%, +0.43981%］ |

折叠后的实体严格重载了 **30,929,622,016** 个 BF16 参数。两域与未折叠实体的直接配对区间均跨零。PG-19 相对教师的上界只降低 **0.00549** 个百分点至 **+2.14743%**，仍超过原门槛。C4 通过，折叠档未获留出准入。训练分片内的局部拟合改善在未参与拟合的探针上缩小，在整模开发中没有可辨的 PPL 改善。这个结果限定于固定 3,072 词元拟合、单次学生轨迹和四个保留通道的岭折叠。[正式配对、重叠检查和实体审计](32b_ffn_residual_fold_results.json) · [178 篇逐篇 NLL](32b_ffn_residual_fold_development_per_document.csv)

同参数的结构交换恢复 **4,608** 个 FFN 通道并删除 **13,824** 个 Q 行。其两域 PPL 分别比本折叠档低 **0.09356%** 和 **0.11011%**，PG-19 相对教师的区间上界为 **+2.03564%**。[Q 和 FFN 等参交换](32b_q_ffn_exchange.md)

## 复现

使用同一 WikiText-2 训练缓存、原正式源检查点和已经评测的 4.045168% 条件成组实体。构造后的 `overlay.json` 记录折叠前实体和逐张量核验哈希，原评分入口严格按该实体重载。

```bash
project="$PWD"
run_dir=/tmp/dry_disutil_20261218/olmo32b
out="$run_dir/ffn_residual_fold"
base="$run_dir/gqa_bounded_axes/bounded_axes/overlay/overlay.json"
base_result="$project/reports/query_compact/32b_gqa_bounded_axes_results.json"
cd "$run_dir/frozen_layer_rope/workspace"
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1

"$project/.venv/bin/python" "$project/scripts/olmo32b_ffn_residual_fold.py" \
  --source "$run_dir/source" --base-overlay "$base" --base-result "$base_result" \
  --reference "$run_dir/ffn_diagonal/freeze.json" --anchor "$run_dir/ffn_diagonal_controls" \
  --previous "$run_dir/ffn_conditional_group" --output "$out"

"$project/.venv/bin/python" "$project/scripts/score_olmo32b_ffn.py" \
  --source "$run_dir/source" --development "$run_dir/frozen_layer_rope" \
  --holdout "$run_dir/holdout_layer_rope" --base-overlay "$base" --base-result "$base_result" \
  --output "$out" --profile "$out/profile.json" --mask "$out/mask.safetensors"
```
