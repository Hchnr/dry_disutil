# RACE 与 RAP 排序在 OLMo 3 7B 上的同预算对照

在 **5.0116% 减参**和相同 RMS 补偿下，RAP 排序适配与冻结的零样本方案在 PG-19 和 C4 开发集上相近。RACE 排序适配在 C4 更好，在 PG-19 更差。RAP 使用了 2,048 个校准 token、4 次前向和 4 次反向，冻结方案只使用教师权重。[汇总数据](development.csv) · [对冻结方案的直接配对比较](paired_to_frozen.csv)

## 开发集结果

括号为相对完整教师的 PPL 变化及按文档配对重采样得到的 95% 区间。每个学生均有 **6,932,262,912** 个独立参数。

| 方法 | PG-19 验证 · 50 篇 | C4 验证 · 128 篇 |
| --- | ---: | ---: |
| 完整教师 | 12.1822 | 12.0170 |
| 冻结零样本方案 | 12.3811（+1.63%，[+1.43%, +1.84%]） | 12.1436（+1.05%，[+0.85%, +1.35%]） |
| RACE 排序适配 | 12.4533（+2.23%，[+2.00%, +2.45%]） | 12.0865（+0.58%，[+0.42%, +0.82%]） |
| RAP v4 排序适配 | 12.3815（+1.64%，[+1.46%, +1.82%]） | 12.1297（+0.94%，[+0.69%, +1.30%]） |
| 各向同性权重打分 | 28.7278（+135.82%，[+123.51%, +148.72%]） | 22.4303（+86.65%，[+79.16%, +94.45%]） |

直接比较 RACE 与冻结方案时，PG-19 PPL 变化为 **+0.583%** [+0.395%, +0.781%]，C4 为 **−0.470%** [−0.561%, −0.384%]。RAP 的变化分别为 **+0.003%** [−0.194%, +0.209%] 与 **−0.114%** [−0.256%, +0.052%]。这些结论限于固定的开发样本和校准预算。[逐篇 NLL](per_document.csv)

在这批校准文本上，RACE 附加裁掉的平面合计涉及 1.57% 的全模型 Q/K 激活能量，冻结方案为 2.22%。RAP 附加裁掉的平面合计涉及 2.88% 的根 Fisher 总量，冻结方案为 4.86%。两个校准排序都保留了更多自己直接估计的量。两套开发集的 PPL 排序不同。这里的比例只统计在共同增益掩码之外新增裁掉的平面。[逐层掩码审计](mask_audit.json)

## 共同约束与论文适配

四个学生均从同一 OLMo 3 7B 基座构造。FFN 宽度保持 11,008，只改 Q/K。共同掩码先删绝对增益低于 \(10^{-3}\) 的投影行，其余删除按完整旋转平面进行。对于原本至少有 8 个活跃平面的头，统一保留至少 8 个。各方法共删 89,870 行，每个 Q/K 投影加 8 个 PCA 行和 1 个对角能量行，实际净删 **89,294 行、365,748,224 参数**。所有模型使用同一个严格加载入口、BF16、2,048 token 上下文、原 softmax 缩放，以及滑动层标准 RoPE、全局层 YaRN。[协议、检查点与校准哈希](manifest.json)

- **RACE 排序适配**采用论文算法 1 的每平面 Q、K 激活平方和。测量落在实际 Q/K RMSNorm 输出处，按全局层的 YaRN 缩放平方换算平面能量。旋转保持二维平面范数，原论文附录也给出旋转前测量的等价性。实验保留 OLMo 的原 RMS 维度和共同分母补偿，对照范围限于 Q/K 排序。[RACE 算法 1 与附录 A.7](https://arxiv.org/html/2610.28385v1)
- **RAP v4 排序适配**按论文式 (5)–(6)，用逐段平均 next-token CE 对 K 投影权重求梯度，逐元素累积四段梯度平方，再取均方根并按输入维和两个平面坐标求和。两种论文排序都在共同增益掩码下按额外删除行的成本分配全局预算。RAP 原论文另有逐层头等宽分配、V 裁剪和 LoRA 蒸馏，这些环节未纳入本实验。[RAP v4 `4.1–4.4](https://arxiv.org/html/2602.02599v4)
- **校准**取同一个固定 WikiText 训练文件的前四条样本，每条前 512 token，共 **2,048 个输入 token、2,044 个 next-token 标签**。实现共用四次教师前向，四次反向只为 RAP 评分服务，未更新教师或学生参数。RACE 单独计算只需要四次前向。冻结与各向同性两种权重方案均为零样本。
- 未找到可独立核验并运行的作者公开代码版本。RAP v4 论文说明投稿附带补充源码，本次未取得可验证的公开压缩包。结果标为论文排序在本项目共同预算和 RMS 实现下的适配。[RAP 官方项目页](https://sands.kaust.edu.sa/publications/xin2026cache/) · [RAP v4 附录 E](https://arxiv.org/html/2602.02599v4#A5)

## 复跑

从仓库根目录运行。PG-19 和 C4 均使用开发集，校准读取单独的 WikiText 训练集。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
reference_dir=/tmp/dry_disutil_20261218/qk_projection_reference
frozen_dir=artifacts/query_compact_frontier/plane_moment_qk_only_5_r9
teacher_dir=data/models/olmo-base

.venv/bin/python scripts/query_plane_frontier.py --source "$teacher_dir" \
  --output "$reference_dir/isotropic" --device cuda:0 --net-rows 89294 --rank 9

.venv/bin/python scripts/query_pair_reference.py --source "$teacher_dir" \
  --frozen "$frozen_dir" --output "$reference_dir" --device cuda:1

for item in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
  task=${item%%:*}
  data=${item#*:}
  .venv/bin/python scripts/compression_nll.py --device cuda:1 --fused --olmo-layer-rope \
    --context 2048 --tokens-per-batch 16384 --logits-chunk 4096 \
    --task "$task" --data "$data" --output "results/query_compact_qk_reference/$task" \
    --models teacher="$teacher_dir" frozen="$frozen_dir" isotropic="$reference_dir/isotropic" \
             race="$reference_dir/race" rap="$reference_dir/rap"
done
```
