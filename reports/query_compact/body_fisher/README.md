# 用一段文本选择 OLMo 3 7B 的 Q/K 平面

第一批固定 **6.0000303%** 减参、相同的 **6,860,128,256** 个实体参数。正文 Fisher 档在 PG-19 开发集的 PPL 增幅为 +2.722%，C4 为 +1.362%。两域配对区间上界都不超过 +2% 才通过预定门槛。第一批 6% 档仍受 PG-19 限制。 [开发原始分数](development.csv) · [同参数配对差](paired.csv)

## 固定预算与信号

校准固定为 WikiText-2 训练集预存的 train-0000 第一段。512 档读取前 512 token，128 档的排序只依赖前 128 token。批量比较共用一次 512 token 的因果教师前向，单独构造 128 档时可截断为 128 token。教师保持评估模式并冻结参数。没有反向、优化步骤或学生微调。开发评分使用 PG-19 验证集 50 篇和 C4 第一分片 128 篇，两域均按 2,048 token 上下文与文档配对重采样评估。

所有学生先采用已冻结的低 gain 坐标规则，再按预算删去剩余的完整 RoPE 平面。相同预算下，RMS 补偿统一为每个投影 9 行且包含对角补偿，变宽加载、分层 RoPE 和 FFN 宽度均一致。零文本 Cross6 使用同一整数选择器重建，掩码与物理参考逐坐标一致。 [Cross6 与分母孤立试验](../layered6.md) · [长窗正文扰动归因](../stein_softmax/README.md)

- **激活。** 按旋转平面聚合归一化后的 Q/K 激活平方和。全局层保留 YaRN 的尺度。RACE 使用同类信号，本对照采用统一的整模参数预算和 RMS 补偿。 [RACE 原论文](https://arxiv.org/html/2610.28385v1)
- **正文 Fisher。** 用教师注意力概率 $p$ 和单平面删减分数 $\delta z$ 计算 $\operatorname{Var}_p(\delta z)$。评分扰动只作用于首位置与自身之间的历史正文。该量是 softmax 局部 KL 的二阶项。RAP 则对 K 权重反向计算端到端经验 Fisher 再按平面汇总。 [RAP 原论文 §4.1](https://arxiv.org/html/2602.02599v4#S4.SS1)
- **正文 Value。** 计算 $\mathbb E_p[(v-\mathbb E_p[v])\delta z]$，用同一头的输出投影和教师分支上的 RMSNorm Jacobian 计算其平方范数。两个解析量均对查询平均，逐平面评分。
- **权重先验混合。** 将正文 Fisher 与 Value 归一化质量相对 Cross6 先验的倍率分别限制在 $[1/16,16]$，再乘以两者倍率各自的四次根。128 和 512 档分别使用各自前缀的统计。

## 第一批开发结果

| 排序 | 校准 token | PG-19 PPL 增幅及 95% 区间 | C4 PPL 增幅及 95% 区间 |
| --- | ---: | --- | --- |
| 零文本 Cross6 | 0 | +5.516% [+5.127%, +5.911%] | +3.135% [+2.756%, +3.705%] |
| 激活 | 512 | +3.912% [+3.611%, +4.214%] | +1.199% [+0.899%, +1.666%] |
| 正文 Fisher | 512 | +2.722% [+2.431%, +3.030%] | +1.362% [+1.006%, +1.938%] |
| 正文 Value | 512 | +23.025% [+20.535%, +25.725%] | +16.234% [+14.622%, +17.901%] |
| 权重先验混合 | 512 | +3.492% [+3.210%, +3.775%] | +1.690% [+1.387%, +2.167%] |
| 权重先验混合 | 128 | +3.739% [+3.447%, +4.035%] | +2.114% [+1.803%, +2.604%] |

Value 排序在第 3、4、5 层分别比 Cross6 多删除 2,277、2,813、2,297 行，两个域的 PPL 均明显上升。真实分支的绝对导数尺度在这次比较中不足以在层间正确分配预算。Fisher 与激活排序对旧掩码的 Jaccard 重叠均约 0.766，PG-19 的差异仍有约一个百分点。单 H100 上，一轮教师前向及三个解析评分共耗时 2.31 秒，先验重建另耗 8.24 秒。物理导出与评分单列。 [逐层删除量](layers.csv)

## 第二批开发对照

第二批方案在第一批开发结果后固定。exact512 用一次完整平面删除的闭式局部 KL 替换正文 Fisher 的二阶近似。

$$
\operatorname{KL}(p\Vert p')=\log\sum_j p_j\exp(-\delta z_j)+\sum_jp_j\delta z_j.
$$

exactall512 将首位置与自身也纳入删减扰动。fisheract512 将归一化的正文 Fisher 与激活分数分别取 0.75 和 0.25 次方后相乘。三者沿用同一个 512 token 片段和 6% 参数预算。另将第一批 Fisher512 分数直接用于 5.5000138% 和 5.6999867% 两个较小的固定预算，复用已有的校准分数。

| 排序 | 实体减参 | PG-19 PPL 增幅及 95% 区间 | C4 PPL 增幅及 95% 区间 |
| --- | ---: | --- | --- |
| 精确正文 KL | 6.000% | +2.712% [+2.423%, +3.017%] | +1.364% [+1.009%, +1.940%] |
| 精确全位置 KL | 6.000% | +3.251% [+2.929%, +3.581%] | +1.415% [+1.046%, +2.023%] |
| 正文 Fisher 与激活混合 | 6.000% | +3.126% [+2.850%, +3.410%] | +1.329% [+0.980%, +1.887%] |
| 零文本 Cross5p5 | 5.500% | +3.895% [+3.608%, +4.184%] | +1.909% [+1.634%, +2.323%] |
| 正文 Fisher | 5.500% | +2.209% [+1.947%, +2.486%] | +0.985% [+0.707%, +1.442%] |
| 正文 Fisher | 5.700% | +2.402% [+2.130%, +2.687%] | +1.150% [+0.844%, +1.654%] |

在 6% 同参数下，正文 Fisher 相对 Cross6 分别降低 PG-19、C4 PPL **2.648%**（配对区间 −2.986% 至 −2.280%）与 **1.719%**（−1.891% 至 −1.539%）。相对激活排序，PG-19 降低 **1.145%**（−1.383% 至 −0.890%），C4 上升 **0.161%**（+0.030% 至 +0.318%）。数据支持两种准则的域差异。5.5% 时，正文 Fisher 相对相同参数量的零文本 Cross5p5 分别降低两域 PPL 1.623% 和 0.907%，两者配对区间均低于零。

有限精确 KL 在两域相对正文 Fisher 的配对差都低于 0.01%，区间含零。把首位与自身纳入精确 KL 则增加 PG-19 PPL 0.515%（+0.448% 至 +0.586%）。单次平面删除的二阶近似在这次排序里已足够，评分位置的取舍更有影响。全部档位的 PG-19 区间上界仍超过 +2%。本轮按预定规则没有提名学生，也没有读取 PG-19 测试集或 C4 独立第二分片。 [冻结的开发判定](development_freeze.json)

## 复跑

~~~bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
root=/tmp/dry_disutil_20261218
python scripts/query_body_fisher.py --device cuda:3 --output "$root/query_body_fisher"
python scripts/query_body_fisher.py --device cuda:3 --output "$root/query_body_fisher_finite" \
  --variants exact512 exactall512 fisheract512
for group in 55:97996 57:101559; do
  label=${group%%:*}
  rows=${group#*:}
  out="$root/query_body_fisher_$label"
  mkdir -p "$out"
  cp "$root/query_body_fisher"/{calibration.json,plane_scores.safetensors} "$out/"
  python scripts/query_body_fisher.py --device cuda:3 --output "$out" --net-rows "$rows" \
    --variants fisher512 --reuse-scores
done
models=(teacher=data/models/olmo-base
        "cross6=$root/query_layered_frontier/cross6"
        "cross5p5=$root/query_layered_frontier/cross5p5"
        "fisher55=$root/query_body_fisher_55/fisher512"
        "fisher57=$root/query_body_fisher_57/fisher512")
for name in activation512 fisher512 value512 hybrid512 hybrid128; do
  models+=("$name=$root/query_body_fisher/$name")
done
for name in exact512 exactall512 fisheract512; do
  models+=("$name=$root/query_body_fisher_finite/$name")
done
for pair in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
  task=${pair%%:*}
  data=${pair#*:}
  python scripts/compression_nll.py --olmo-layer-rope --fused --device cuda:3 \
    --context 2048 --tokens-per-batch 16384 --logits-chunk 4096 --task "$task" \
    --data "$data" --output "results/query_body_fisher/$task" --models "${models[@]}"
done
python scripts/report_query_body_fisher.py --freeze
~~~

[第一批校准指纹](calibration.json) · [第二批校准指纹](calibration_finite.json) · [源文件和构造输入 SHA256](sources.sha256)
