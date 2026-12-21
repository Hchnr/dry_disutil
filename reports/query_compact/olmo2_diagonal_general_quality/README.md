# 端到端对角传播的 4.033% 档通过通用质量门槛

检查点以同一 OLMo 2 7B 教师权重构造，只传播逐坐标均值和方差，沿用有界 Q/K 裁剪，每层 FFN 直接删去 256 个通道。构造使用零校准词元、零模型前向和反向。严格装载的学生保留 **7,004,286,976** 个参数，比教师少 **294,330,368** 个。此前同一检查点已通过独立 PG-19 和 C4 两项 2K 复评。[对角矩算法、独立语言建模与计时](../olmo2_ffn_diagonal_propagation/README.md)

复用先前完整矩 4.033% 档的全部题目、WikiText-2 文档和原教师得分。所有测试使用原生 OLMo 2 RoPE、BF16、相同分词器与候选字符归一化似然。门槛沿用 WikiText-2 PPL 增幅上界不超过 +5%，三项等权准确率区间下界不低于 −1 个百分点，单项准确率区间下界不低于 −3 个百分点。[冻结协议](protocol.json) · [完整矩通用对照](../olmo2_general_quality/README.md)

| 完整集合 | 样本数 | 教师 | 对角矩学生 | 配对变化及 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| WikiText-2 PPL | 60 | 6.0237 | 6.1720 | +2.463% [+1.872%, +3.173%] |
| PIQA 准确率 | 1,838 | 81.07% | 80.85% | −0.218 个百分点 [−0.871, +0.381] |
| ARC-Easy 准确率 | 2,376 | 82.79% | 82.49% | −0.295 个百分点 [−1.010, +0.379] |
| HellaSwag 准确率 | 10,042 | 80.73% | 80.58% | −0.149 个百分点 [−0.408, +0.100] |
| 三项等权准确率 | 14,256 | 81.53% | 81.31% | −0.221 个百分点 [−0.542, +0.098] |

各项均达到预先规定的门槛。已有完整矩与对角矩的同预算直接切片对照，同时提供了配对开发 PPL 和匹配的通道排序计时。排序计时不含加载、导出与推理。[本轮判定](quality_gate_decisions.json) · [逐题及逐文档数据](quality_gate_per_item.csv) · [同宽质量对照](../olmo2_ffn_full_nofold_control/README.md)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
.venv/bin/python scripts/score_olmo2_diagonal_quality.py evaluate --device cuda:0
```

要重新生成协议，用 `freeze` 和 `evaluate` 指向同一组新的 `--report`、`--results` 目录。`freeze` 会复制先前已验收的教师逐题得分。
