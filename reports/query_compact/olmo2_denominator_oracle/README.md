# OLMo 2 7B 的 5.01% 跨代裁剪为何退化

OLMo 2 7B 的零校准权重矩档，实际减参约 **5.01%**。其 PG-19、C4 开发集困惑度分别比原教师高 **39.42%、25.75%**。为定位误差，从同一原始稠密教师读取投影，应用原学生的 Q/K 归一化增益掩码。与学生相同的 Q/K 方向从注意力得分中移除，原教师完整投影仍用于 RMS 分母。其余权重、原生 RoPE、BF16 和输入固定。该干预只做开发集机制诊断。[原跨代实验](../rope_gain_families.md) · [固定模型及数据指纹](provenance.json)

| 开发集 | 实体学生相对教师 | 精确 RMS 分母相对教师 | 精确 RMS 分母相对实体学生 |
| --- | ---: | ---: | ---: |
| PG-19，50 篇 | +39.42% [35.62%, 43.14%] | +35.26% [31.63%, 38.82%] | −2.98% [−3.20%, −2.76%] |
| C4，128 篇 | +25.75% [23.63%, 27.90%] | +22.81% [20.91%, 24.78%] | −2.34% [−2.50%, −2.17%] |

恢复教师分母有可测收益，两域仍保留了大部分退化。当前这份 5.01% 权重矩映射的主要误差来自选择删除的坐标。保守低增益规则和扩展裁剪排序的跨代能力需要分别验证。[同篇配对](contrasts.csv) · [逐篇 NLL](per_document.csv)

从仓库根目录用 `PYTHONPATH=src .venv/bin/python scripts/olmo2_plane_denominator_oracle.py` 复跑。传入 `--moment /tmp/dry_disutil_20261218/olmo2_7b/moment`，用 `--task wiki_pg19_validation --data data/pg19` 或 `--task wiki_c4_validation --data data/compression_cross_domain`，并为每个任务指定独立的 `--output` 目录。[诊断代码](../../../scripts/olmo2_plane_denominator_oracle.py)
