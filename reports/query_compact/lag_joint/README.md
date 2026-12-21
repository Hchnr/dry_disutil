# 6% 同预算 Q/K 剪枝的分距离精确交换

从已有的 6% TailRankFisher512 实体档出发，只构造一份参数完全相同的候选。教师有 7,298,011,136 个参数，两个学生均为 **6,860,128,256** 个参数。每个注意力头的净投影行数保持一致，RMS 分母补偿仍为每个投影 rank9（含对角项），全模型其余投影和 FFN 保持原宽。 [原 6% 评分设计](../routing_frontier.md) · [预锁试验](plan.json)

## 同时生效的掩码怎样改变单平面代价

原始单平面打分在充分保留的教师 attention logits 上度量单次删除。在接近 6% 的密集删除区间，本轮直接在 **已经同时应用种子掩码** 的 attention logits 上，比较同一头恢复一个平面、再移除另一个平面的联合效果。局部回放保留教师原 Q/K 的 RMS 分母，通过 BF16 下正确的分层 RoPE 得到每个旋转平面对注意力分数的贡献。这样可以审计相对距离及已删平面的影响，暂时不叠加补偿近似和上游误差传播。

两次前向都使用同一训练篇 train-0000 的同一段 512 tokens。已有种子使用一次，本轮增量重新捕获一次，512 个唯一 token 共计算两次。没有使用其他校准片段、反向或优化步骤。额外前向只使用最后 128 个查询。候选用偶数查询的一阶局部 KL 梯度排序，对每类相同物理行数、相同双方仍有效标记的平面，分别取最有利的三组恢复与删除。实际交换通过精确 KL 计算，在偶数和奇数查询上都改善才接受。奇数查询与拟合查询来自同文相邻位置，只用于约束构造。

KL 衡量正文条件分布，其中正文整体、64 token 内正文、64 token 外正文的权重固定为 0.50、0.25、0.25。限制每个头最多一组交换，并限制每次交换给两侧原投影带来的相对平方行能量变化。共有 **174 个头接受交换**，共恢复 **644** 行并换删 **644** 行。在这段校准文本上，平均局部 KL 在偶数查询下降 **4.03%**，奇数查询下降 **3.46%**。主要交换集中在后段层；第 24、27、28、31 层各有 14 个头更新。H100 上额外前向与打分耗时 **17.27 秒**，峰值已分配显存 **14.84 GB**（含教师），未计物理导出和评分。 [校准与构造指纹](calibration.json) · [逐头交换及 KL](swaps.json)

## 开发结果

与原档采用相同的 PG-19 开发集 50 篇、C4 第一分片 128 篇和 2,048 token 评分窗口。评测实际重载物理权重。两域 PPL 比值按文档配对重采样 10,000 次，质量门槛是两域的 95% 区间上界均不超过 +2%。

| 同为 6.00003% 减参 | PG-19 PPL 增幅及 95% 区间 | C4 PPL 增幅及 95% 区间 |
| --- | --- | --- |
| 零文本 Cross6 | +5.516% [+5.127%, +5.911%] | +3.135% [+2.756%, +3.705%] |
| 512 token 尾查询 Fisher／间隔 | +2.053% [+1.813%, +2.313%] | +1.647% [+1.241%, +2.318%] |
| 加近远距离精确 KL 交换 | +2.108% [+1.861%, +2.371%] | +1.612% [+1.210%, +2.281%] |

逐篇直接对比种子时，PG-19 PPL 上升 **0.054%**（95% 配对区间 +0.015% 至 +0.100%），C4 下降 **0.035%**（−0.056% 至 −0.015%）。同一校准文章上的局部 KL 下降没有转化成两域共同改善。局部评分使用教师隐藏态及其原 RMS 分母，真实学生还会累积上游偏差和分母近似误差。当前对照未识别两项各自贡献。新候选的两个开发区间上界都超过 +2%，未用于任何独立确认集。 [开发分数](development.csv) · [直接配对差](paired.csv) · [冻结判定](development_freeze.json)

## 复跑

~~~bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
root=/tmp/dry_disutil_20261218
python scripts/query_lag_joint.py --device cuda:6 --output "$root/query_lag_joint6"
models=(teacher=data/models/olmo-base
        "cross6=$root/query_layered_frontier/cross6"
        "tailrankfisher512=$root/query_calibration_context/tailrankfisher512"
        "lagjoint512=$root/query_lag_joint6/lagjoint512")
for pair in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
  task=${pair%%:*}
  data=${pair#*:}
  python scripts/compression_nll.py --olmo-layer-rope --fused --device cuda:6 \
    --context 2048 --tokens-per-batch 16384 --logits-chunk 4096 --task "$task" \
    --data "$data" --output "results/query_lag_joint6/$task" --models "${models[@]}"
done
python scripts/report_query_lag_joint.py
~~~

[评分脚本、数据与构造文件 SHA256](sources.sha256)
