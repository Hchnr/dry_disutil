# 正文注意力保真与 Q/K 平面排序

在 8 篇固定的 PG-19 开发文本上，比较第 2,048 个查询位置在各层各头中最受关注的 8 个正文位置。6% 减参时，512 token 的正文 Fisher 排序比 RACE 多保留 **0.52 个百分点**的 Top 8 位置和 **0.32 个百分点**的 Top 8 教师概率质量。RACE 的整分布 KL 更低。两种排序的方法差异由不同指标显现，整分布 KL 单独没有解释 PG-19 上的 PPL 排名。 [原始逐层记录](routing.csv) · [按文档配对和四档长度汇总](summary.csv) · [冻结语料和掩码](protocol.json)

| Q/K 掩码 | 减参 | 2K 正文 Top 8 重合率 | 原 Top 8 概率质量保留 | 2K 全分布 KL | PG-19 开发 PPL 相对教师 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结权重矩 | 5.012% | 97.69% | 98.81% | 0.00961 | +1.63% |
| Cross6 | 6.000% | 95.70% | 97.81% | 0.02453 | +5.52% |
| 跨平面权重矩 | 6.000% | 95.50% | 97.67% | 0.02556 | +6.86% |
| RACE 排序适配 | 6.000% | 96.72% | 98.38% | 0.00730 | +3.75% |
| 正文 Fisher512 | 6.000% | 97.24% | 98.70% | 0.01206 | +2.72% |

文本按固定 SHA-256 排序选取，使用 PG-19 开发书籍的长文本版本，每篇只做一次教师前向。用每层教师真实输入、Q/K 归一化分母及分层 RoPE，只将删减坐标的增益置零。由此可以隔离掩码的直接误差。正文集合排除每个可见窗口的首位置和查询自身。Top 8 概率质量为两侧 Top 8 交集中教师概率之和，除以教师原 Top 8 中的概率总和。对查询位置 128、512、1,024、2,048 分别记录各层结果，按篇重采样 10,000 次。512 token 校准使用 WikiText-2 的另一套训练文本，8 篇诊断书籍不参与掩码构造。表末列来自另行完整运行的实体学生。 [RACE 的完整得分](../race_rap_reference6/README.md) · [正文 Fisher 的完整得分](../body_fisher/README.md)

Fisher 相对 RACE 的 Top 8 重合率差值的配对 95% 区间为 **[+0.37, +0.68] 个百分点**，教师概率质量的差值区间为 **[+0.23, +0.41] 个百分点**。这个诊断只覆盖上述查询位置与真实教师输入。学生独立生成时，上游改变量也会影响注意力。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
scratch=/tmp/dry_disutil_20261218
python scripts/query_routing_audit.py --device cuda:6 --output results/query_routing_audit \
  --models moment501=artifacts/query_compact_frontier/plane_moment_qk_only_5_r9 \
  "cross6=$scratch/query_layered_frontier/cross6" "joint6=$scratch/query_correlated_frontier/joint" \
  "race6=$scratch/qk_projection_reference6/race" "fisher512=$scratch/query_body_fisher/fisher512"
```
