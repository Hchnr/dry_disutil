# dry_disutil

**能否直接从教师模型的权重算出一个更小或更强的模型？**

DryDistill 研究尽量不依赖样本的大模型蒸馏。输入是一份或多份教师检查点和目标网络结构，输出是一份可以独立推理的稠密学生权重。先测构造时不读取样本、不做训练的方案，再用少量校准文本定位误差来源。

[实测结论](docs/design/v0.0.1_kickoff/conclusion.md) · [执行记录](docs/design/v0.0.1_kickoff/record_20261217.md) · [复跑说明](docs/design/v0.0.1_kickoff/reproduce.md) · [全部结果表](reports/)

## 两个目标

| 方向 | 学生模型 | 验收方式 |
| --- | --- | --- |
| 单教师压缩 S | 用更少的参数保留教师的能力 | 对照原教师，检查语言建模质量、通用任务均分与最差单项退化 |
| 多教师融合 F | 在单个教师的参数量内吸收互补能力 | 数学和代码综合分超过表现最好的完整教师，同时保留公共底座的通用能力 |

## 从统计共性开始

先固定分词器、结构、输入和位置，比较权重分布、同编号通道相关性、共享输入下的模块响应。用 Qwen2.5-0.5B 基座与指令版研究后训练的变化，用 OLMo 3 7B 的数学与代码教师检验专长差异，再用 PolyPythias 分别改变初始化和训练数据顺序。跨组只比较统计趋势。

- **已观察到的共性与反例**。Qwen 的同编号通道高度相关，门控和上下投影权重也接近，但从权重出发的高斯近似难以找到真正高能的通道。[逐层图](reports/qwen/statistics.svg)和[首位置诊断](reports/qwen/drift.md)展示了聚合统计容易遮蔽的差异。
- **独立初始化对照**。Pythia 两组模型的 FFN 上投影权重标准差相近。改变初始化后，同编号激活相关与随机打乱相当。固定初始化只变数据顺序时，同编号仍有优势。[查看分层对照](reports/pythia_alignment.svg)。
- **单教师压缩**。22 个学生均未通过保效验收。主档实测减参 10.03%，三项通用任务均分从 60.12% 降到 42.83%。只用 16,384 个校准 token 选择配对后，均分回升至 54.60%。[结果表](reports/s_vs_qwen.csv)列出任务分数、困惑度、区间和部署测量。
- **等参数融合**。OLMo 两位教师的同编号通道激活相关中位数为 0.997，352,256 组没有一次交换符合收益条件。主方案的通用均分保持在 77.39%，数学和代码综合分为 32.60%，低于最佳教师的 43.79%。把数学上限从 512 提到 2,048 个 token 后，主方案和最佳教师分别为 41.01% 和 53.04%。数学截断仍多，结果只适用于本轮提示和生成预算。[正式成绩](reports/f_quality.svg)和[长度对照](reports/length_formal.csv)分开报告。联合压缩未满足[启动条件](reports/olmo/gate.json)。

## 复核实验结论

已有 NumPy 的环境可从仓库根目录复算配对置信区间和质量判定，无需下载权重或运行 GPU。输入为[按题和文档对齐的得分](reports/paired/)，不包含题文和生成内容。

```bash
PYTHONPATH=src python scripts/review_scores.py
```

## 快速开始

在已有兼容 CUDA 与 PyTorch 的 Python 环境，从仓库根目录运行。单元测试使用微型模型，无需下载真实检查点。

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
```

只构造 Qwen 的纯权重学生，不需要评测语料。

```bash
python scripts/fetch_models.py qwen
python -m drydistill.single_export --stage dry --device cuda:0
```

主档实验检查点位于 `artifacts/s/4096_weight_weight/`。可用 Transformers 的 `AutoModelForCausalLM.from_pretrained` 加载。映射记录、参数量和权重摘要在同目录的 `mapping.json`。校准选配版位于 `artifacts/s/4096_cal_weight32/`，OLMo 融合主方案位于 `artifacts/f/allocate/`。两条主方案都未满足保效或增强条件，检查点仅用于研究。完整构造和评测步骤见[复跑说明](docs/design/v0.0.1_kickoff/reproduce.md)。

## 仓库导航

| 路径 | 用途 |
| --- | --- |
| [configs](configs/) | 模型提交号、语料版本、校准预算、评分协议和随机种子 |
| [src/drydistill](src/drydistill/) | 权重与激活统计、通道替代、压缩、融合、生成和统计验收 |
| [scripts](scripts/) 与 [tests](tests/) | 下载、批量执行、重放检查、报告生成和回归测试 |
| [reports](reports/) | 便于复核的逐层统计、曲线、对照实验、成本与来源摘要 |
| `data/`、`artifacts/`、`results/` | 本地原始输入、学生检查点和逐题记录，体积较大，已排除在 Git 之外 |

设计背景见[项目目标](docs/design/v0.0.1_kickoff/goal.md)、[相关工作与 SwiGLU 推导](docs/design/v0.0.1_kickoff/related_work.md)、[第二份调研](docs/design/v0.0.1_kickoff/related_work2.md)与[首轮计划](docs/design/v0.0.1_kickoff/plan.md)。后续先在相同分词器下放宽结构约束，再研究不同分词器之间的迁移。
