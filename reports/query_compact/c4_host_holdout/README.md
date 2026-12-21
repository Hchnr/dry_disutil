# 512 个新 C4 网页的 6% 减参复评

比较两个此前封存的 OLMo 3 7B 学生。两者都少 **437,882,880 个参数（6.00003%）**，沿用同一批 2,048 个唯一校准词元和相同的跨平面项规则。后一个学生把约 0.2 个百分点的减参从 Q/K 移到 FFN，恢复 **914 个 RoPE 平面**，并多裁掉 **1,188 个 FFN 通道**。先按原两域开发门槛确认并封存，随后才运行这项复评。[分配和标准留出结果](../ffn_robust_budget/shift54/README.md) · [本轮冻结协议与模型 SHA256](freeze.json)

新样本来自固定官方 C4 英文验证集此前未用于本项目评分的第三、第四分片，每片选 256 篇。排除前两轮已选的 256 个规范化主机名及一模一样的评分摘录，新样本内部也保持一主机一篇。每篇保留 8,192 字符，使用同一 2K 评分和分层 RoPE，配对区间仍按网页重采样。取样盐、分片哈希和网页选取方式在评分前固定。[取样与去重实现](../../../scripts/prepare_c4_host_holdout.py)

| 学生 | 相对教师的 PPL 增幅 | 95% 配对区间 |
| --- | ---: | ---: |
| Q/K 5.6% 加 FFN 0.4% | +1.381% | +1.156% 至 +1.650% |
| Q/K 5.4% 加 FFN 0.6% | +1.338% | +1.129% 至 +1.587% |

两个 6% 学生在这一新 C4 样本上均达到 +2% 区间上界门槛。同一批网页上，5.4% Q/K 版本相对 5.6% 版本的 PPL 下降 **0.0421%**，95% 配对区间为 **−0.0689% 至 −0.0183%**。这一独立同参对照支持继续把一小部分减参预算从 Q/K 移到 FFN。两个版本在先前固定的 PG-19 2K、C4 第二分片和 PG-19 8K 留出协议上仍有超过 +2% 的统计上界。[汇总与区间](scores.csv) · [逐篇 NLL](per_document.csv) · [标准留出](../ffn_robust_budget/shift54/README.md)

## 复现

从仓库根目录运行 `PYTHONPATH=src .venv/bin/python scripts/prepare_c4_host_holdout.py`，并用 `scripts/report_c4_host_holdout.py freeze` 校验模型、开发记录和新样本。调用 `scripts/compression_nll.py`，固定 `--task wiki_c4_confirmation --data data/query_c4_host_holdout --fused --olmo-layer-rope --context 2048 --tokens-per-batch 16384 --logits-chunk 4096`，以冻结文件的 `models` 为参数、教师排在第一位，输出到 `results/query_c4_host_holdout/`。最后运行 `scripts/report_c4_host_holdout.py report`。
