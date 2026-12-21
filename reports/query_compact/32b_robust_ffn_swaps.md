# OLMo 3 32B 固定宽度的稳健 FFN 换位

上一轮用 6 篇训练文档的整模梯度重新分配 **4.045168%** 预算，两组选择文档的代理风险均下降约 **96.6%**，另两篇未参与选择的文档上反而上升 **72.6%**，PG-19 和 C4 的实际 PPL 相对同参对照也上升。本轮保持原 Gram 实体的所有 Q/K 权重、每层 FFN 宽度和总参数量，只验证少量 FFN 换位能否在新文档上稳定降低风险。[上一轮整模预算对照](32b_end_to_end_budget.md) · [固定 Gram 先验](32b_q_ffn_gram.md)

## 固定规则和样本

从同一 WikiText-2 训练分区按新固定哈希规则选 **12** 篇文档，排除上一轮所有 **8** 篇拟合和观测文档。每篇固定抽 **256** 词元，前八篇用于选换位，后四篇只检验。每篇用原 **3.313229%** BF16 实体做一次下一词元前向，计算两组固定符号对整词表交叉熵的梯度。记录每个 FFN 通道在所有位置共同变化时的有符号导数。

每一层只允许恢复原 Gram 实体相对 3.313229% 锚点额外省略的通道，同时删除相同数量的原保留通道。最多换 **8** 对且最多原追加删减的 **1/16**，两个方向各预选 **16** 个候选。边际风险对比一个拟恢复和一个拟删除通道的导数平方。整层风险对比整层新增删减通道的有符号导数和的平方，兼顾同层通道的同向或反向效应。一次换位需在八篇中至少 **7** 篇边际风险下降、至少 **6** 篇整层风险下降。用固定种子做 **256** 次按文档配对自助重采样，要求两项改善的 **5%** 分位数都大于零。

实际导出的门槛在看到数据前固定。四篇独立训练观测文档上，两项风险的汇总值均需至少下降 **1%**，且两项各至少 **3/4** 篇方向一致。满足后才构造实物，并执行原冻结开发和独立评分。这一步的训练观测指标检查梯度筛选能否外推到其他文档，原 PPL 门槛继续用于评价实际部署学生。[冻结方案及文档标识](32b_robust_ffn_swaps_freeze.json) · [实现](../../scripts/olmo32b_robust_ffn_swaps.py)

## 样本外探针

固定规则在 **57** 层共选出 **151** 对换位。八篇选择文档的边际风险下降 **4.06%**，整层风险下降 **16.20%**。四篇未参与选择的文档中，汇总边际风险下降 **2.55%**，**4/4** 篇改善。汇总整层风险下降 **2.22%**，**3/4** 篇改善，第四篇的整层风险上升 **8.29%**。两项通过预定实物构造门槛。

逐对观察时，151 对换位中有 **106** 对在至少三篇探针文档上边际风险降低，其中 **52** 对四篇均降低。风险收益仍有文档差异，固定的小范围换位保留了大部分原掩码。[逐篇探针](32b_robust_ffn_swaps_document_probe.csv) · [逐对换位和拟合符号核验](32b_robust_ffn_swaps_swaps.csv) · [原探针凭据](32b_robust_ffn_swaps_probe.json)

## 实体与开发集结果

逐层核验了 Q/K 权重、Q/K 掩码、FFN 宽度和原锚点的 FFN 删除集合。实际重载为 **30,929,622,016** 个 BF16 参数，实体清单 SHA-256 为 `e9c2ef13f09eca63eef3450102c9bd0541c4cef55144c8057b427c3ba4394533`。

| 开发集 | 相对教师 PPL［配对 95% 区间］ | 相对同参 Gram 实体 PPL［配对 95% 区间］ | 门槛 |
| --- | ---: | ---: | --- |
| PG-19，50 篇 | +1.728742% ［+1.466565%，+2.015833%］ | +0.011986% ［−0.009919%，+0.034543%］ | 未通过 |
| C4，128 篇 | +1.241041% ［+1.128282%，+1.358819%］ | +0.024601% ［+0.005389%，+0.050383%］ | 通过 |

相对固定 Gram 实体，PG-19 有 **23/50** 篇的 NLL 更低，平均 PPL 的配对区间跨零。C4 有 **55/128** 篇 NLL 更低，平均 PPL 小幅上升，配对区间整体高于零。限制换位范围后，训练探针的改进能推广到另四篇训练分区文档的梯度指标，但未推广到两个原开发域的 PPL。PG-19 的相对教师区间上界超过门槛，按原协议停在开发阶段。[原生评分冻结](32b_robust_ffn_swaps_scoring_freeze.json) · [正式结果](32b_robust_ffn_swaps_results.json) · [178 篇逐篇 NLL](32b_robust_ffn_swaps_development_per_document.csv)

## 复现

```bash
project="$PWD"
run_dir=/tmp/dry_disutil_20261218/olmo32b
out="$run_dir/robust_ffn_swaps"
base="$run_dir/gqa_bounded_axes/bounded_axes/overlay/overlay.json"
base_result="$project/reports/query_compact/32b_gqa_bounded_axes_results.json"
cd "$run_dir/frozen_layer_rope/workspace"
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1

"$project/.venv/bin/python" "$project/scripts/olmo32b_robust_ffn_swaps.py" \
  --source "$run_dir/source" --base-overlay "$base" --base-result "$base_result" \
  --reference "$run_dir/ffn_diagonal/freeze.json" --previous "$run_dir/q_ffn_gram" \
  --anchor "$run_dir/ffn_diagonal_controls" --output "$out"

"$project/.venv/bin/python" "$project/scripts/score_olmo32b_ffn.py" \
  --source "$run_dir/source" --development "$run_dir/frozen_layer_rope" \
  --holdout "$run_dir/holdout_layer_rope" --base-overlay "$base" --base-result "$base_result" \
  --output "$out" --profile "$out/profile.json" --mask "$out/mask.safetensors"
```
