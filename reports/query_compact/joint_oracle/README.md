# 6% 联合裁剪的误差来自哪些权重

在 OLMo 3 7B 的同一份冻结学生上，逐项恢复原教师组件。原学生减少约 5.4% 的 Q/K 参数和 0.6% 的 FFN 参数。三个恢复实验都会重新引入参数，沿用原 PG-19、C4 开发集。[预先定义的干预](plan.json) · [评分协议和原始数据指纹](scoring.json)

| 构造 | 实际参数数 | PG-19 PPL 相对教师，95% 配对区间 | C4 PPL 相对教师，95% 配对区间 |
| --- | ---: | ---: | ---: |
| 教师 | 7,298,011,136 | 参照 | 参照 |
| Q/K 与 FFN 联合裁剪 | 6,860,128,256 | +1.707% [1.519%, 1.900%] | +1.291% [1.031%, 1.723%] |
| 恢复原 RMS 分母，保持增益掩码和裁剪后的 FFN | 7,254,216,704 | +1.718% [1.522%, 1.920%] | +1.277% [1.007%, 1.725%] |
| 仅保留 Q/K 裁剪 | 6,903,922,688 | +1.266% [1.097%, 1.436%] | +0.836% [0.591%, 1.241%] |
| 仅保留 FFN 裁剪 | 7,254,216,704 | +0.436% [0.354%, 0.517%] | +0.445% [0.396%, 0.494%] |

恢复教师原样计算的 Q/K RMS 分母，相对同一份联合学生，PG-19 与 C4 分别变化 **+0.0110% [−0.0197%, +0.0413%]** 和 **−0.0136% [−0.0339%, +0.0101%]**。固定相同的教师 RMS 分母和同一份裁剪后 FFN，仅将被裁坐标对应的 Q/K 归一化增益置零，PPL 在 PG-19、C4 上分别增加 **1.276%**、**0.829%**。继续精修分母在这份学生上的收益空间有限，主要损失来自被移除的 Q/K 坐标。

逐文档在 NLL 上计算两种裁剪的交互项，再转换成 PPL 比率。PG-19 和 C4 的交互分别为 **−0.0011% [−0.0308%, +0.0277%]** 和 **+0.0069% [−0.0075%, +0.0213%]**。在这两个固定比例和开发集上，单独裁剪的损失相加接近联合损失。把总减参分配到哪一块仍需测量每块的边际代价，FFN 升到 1% 的同参对照已经出现双域退化。[配对分解](contrasts.csv) · [逐篇 NLL](per_document.csv) · [约 1% FFN 档](../ffn_robust_budget/shift50/README.md)

按教师困惑度对开发集事后分组，C4 困惑度最低的 32 篇在仅裁 Q/K 时增加 **1.269%**，其余 96 篇增加 **0.690%**。仅裁 FFN 时，相应的变化为 **0.399%** 和 **0.460%**。PG-19 的两个组在仅裁 Q/K 时都约增加 1.266%。原学生在 C4 最大退化网页多出 401.638 nats，仅裁 Q/K 时仍多 375.687 nats，仅裁 FFN 时多 24.107 nats，恢复精确分母后多 416.010 nats。分组和网页结果用于描述误差位置。[开发集分组](teacher_ppl_groups.csv) · [逐篇 NLL](per_document.csv)

## 复跑

从仓库根目录运行。按计划加载同一个学生，先恢复稠密投影以保留原 RMS 分母，再恢复教师的 Q/K 增益，最后装回原学生的 Q/K 模块并恢复教师 FFN。三个干预均以原分层 RoPE 评分。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
student=/tmp/dry_disutil_20261218/query_history_cross_ffn_shift54/historycorrffn2048
for entry in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
  task=${entry%%:*}
  .venv/bin/python scripts/query_joint_oracle.py --student "$student" \
    --plan reports/query_compact/joint_oracle/plan.json --task "$task" \
    --data "${entry#*:}" --output "results/query_joint_oracle/$task" --device cuda:3
done
.venv/bin/python scripts/report_query_joint_oracle.py
```
