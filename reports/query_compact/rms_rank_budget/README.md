# 同参 6% 学生的 Q/K 分母补偿行数对照

从封存的 5.4% Q/K 加 0.6% FFN 学生出发，仅重新分配 576 个 RMS 分母补偿行。候选仍为 **6,860,128,256 个参数**。295 个完整张量及每个 Q/K 投影的保留行逐字节一致，60 个投影的补偿行数改变。按层和按 Q/K 分配后，Q 有 210 行、K 有 366 行，原模型各有 288 行。第 1 层从 Q/K 各 9 行分到 1/15 行。所有行数包括对角补偿行。[构造前规则](plan.json) · [评分前冻结清单](freeze.json) · [逐层行数及物理审计](decision.json)

用同一篇 WikiText-2 训练文的前 2,048 个词元重新测量教师激活，新增一次前向、零次反向。本实验没有新增唯一校准词元。候选仍以原投影的低秩方向补偿平方能量。减少补偿行时取原投影记录的方向前缀，增加时在旧方向的正交补内加行，随后重算对角残差。保持原掩码及原 RMS 分母的注意力得分设为 $s$。候选使查询和键的归一化乘子分别改变 $\delta_q$ 和 $\delta_k$，用 $s(\delta_q+\delta_k)$ 的 softmax 概率加权方差衡量一阶扰动，包含 Q/K 交叉项。分层 RoPE、因果和滑动窗口均与教师相同。逐层计算两侧秩的每种组合，再以动态规划满足原有的总行数。[构造代码](../../../scripts/query_rms_rank_budget.py) · [Fisher 公式与预算求解对照](../../../tests/test_query_rms_rank_budget.py)

训练片段上，按层加总的 Fisher 代价从 **0.0193793 降到 0.0155546**，下降 **19.74%**。完整学生的两组开发集评分与原档接近。

| 开发集 | 候选 PPL | 相对教师 PPL 变化，95% 配对区间 | 相对原学生 PPL 变化，95% 配对区间 |
| --- | ---: | ---: | ---: |
| PG-19，50 篇 | 12.39254 | +1.7264% [1.5318%, 1.9288%] | +0.0190% [−0.0018%, +0.0400%] |
| C4，128 篇 | 12.17203 | +1.2900% [1.0275%, 1.7232%] | −0.0011% [−0.0101%, +0.0077%] |

预先锁定的晋级规则要求至少一个域相对原学生的配对区间完全低于零。本轮未进入独立留出评测。首层和校准片段上的结果说明补偿需求在 Q、K 间不均匀。以当前目标重分配整模补偿行，没有观察到开发集困惑度的可靠改善。[完整比较](development.csv) · [逐篇负对数似然](per_document.csv)

## 复跑

从仓库根目录运行。两个开发任务的 `teacher` 和 `historycorrffn2048` 可沿用 5.4% 档同名日志，评分器会核对已有日志的协议和模型指纹。原开发数据分别在 `data/pg19` 和 `data/compression_cross_domain`。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
root=/tmp/dry_disutil_20261218
anchor="$root/query_history_cross_ffn_shift54/historycorrffn2048"
out="$root/query_rms_rank_budget"
.venv/bin/python scripts/query_rms_rank_budget.py --anchor "$anchor" \
  --plan reports/query_compact/rms_rank_budget/plan.json --output "$out" --device cuda:3
for entry in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
  task=${entry%%:*}
  .venv/bin/python scripts/compression_nll.py --fused --olmo-layer-rope --task "$task" \
    --data "${entry#*:}" --context 2048 --tokens-per-batch 16384 --logits-chunk 4096 \
    --device cuda:3 --output "results/query_rms_rank_budget/$task" \
    --models teacher=data/models/olmo-base historycorrffn2048="$anchor" rms_rank="$out/student"
done
.venv/bin/python scripts/report_query_rms_rank_budget.py --anchor "$anchor" \
  --student "$out/student" --results results/query_rms_rank_budget
```
