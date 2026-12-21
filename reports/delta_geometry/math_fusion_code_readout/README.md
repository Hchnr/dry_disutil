# 定向融合保留了哪些程序，能否用词元读出补回缺口

以此前在 GSM8K 和 GSM1k 提高算术分数的同参定向融合为起点。原 HumanEval 中，定向实体新增 4 道、丢失 5 道原 Code 通过题。本轮先找真实通过执行的 Code 续写，只接受同一题定向学生未通过的配对，计划以配对的词元优势构造稀疏输出权重更新。保护基于融合学生已通过的程序和正确算术状态。输出头未和输入词嵌入共享参数。拟合使用联合的词元对线性方程和保护状态的正交补。等位移的不保护档采用相同构造状态与目标。[旧全量结果](../math_delta_path.md) · [冻结样本、构造和晋级规则（公开摘要）](protocol.public.json) · [拟合入口](../../../scripts/math_fusion_code_readout.py)

MBPP 的官方验证和测试池大多已用于更早的实验。本轮从此前未用的作者训练 ID 中另划构造、开发和保留组，题面做精确、数字掩码及连续八词查重。正式 GSM8K 和 HumanEval 题继续只用于排除。构造组包含 64 道 MBPP 和 18 道算术。程序采用说明和一个公开示例，执行官方断言。两臂在 64 道程序中，定向学生通过 **27 道**，原 Code 通过 **25 道**，其通过题是学生通过题的严格子集。学生还答对 **12/18** 道算术。原定向模型和 Code 本轮分别处理 **5,262 和 3,321** 个提示词元，发出 **14,721 和 7,557** 个生成词元。没有原 Code 独有的通过轨迹，因此当前方案没有写回权重。读取了 **988** 个保护状态，累计回放 **9,405** 个输入词元。[无实体拟合判定](fit.json) · 定向生成原文（本地文件 `results/ifeval_fusion/math_fusion_code_readout/trace_anchor.json`） · 原 Code 生成原文（本地文件 `results/ifeval_fusion/math_fusion_code_readout/trace_code.json`）

在其中能用原实现独立通过执行的 **48 道**程序上，另给原函数签名。定向学生通过数从 **23 到 27**，原 Code 从 **21 到 26**。两种格式下原 Code 独有通过均为 **0**。两臂各用 **2,840** 个额外提示词元，分别生成 **2,412、2,748** 个词元。这个格式干预仍未提供可用于读出拟合的程序差异。[签名协议（公开摘要）](signed_protocol.public.json) · [同题对照](signed_scores.json)

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.math_fusion_code_readout freeze
.venv/bin/python -m scripts.math_fusion_code_readout trace anchor --device cuda:1
.venv/bin/python -m scripts.math_fusion_code_readout trace code --device cuda:1
.venv/bin/python -m scripts.math_fusion_code_readout fit --device cuda:1
.venv/bin/python -m scripts.math_fusion_code_signed freeze
.venv/bin/python -m scripts.math_fusion_code_signed anchor --device cuda:1
.venv/bin/python -m scripts.math_fusion_code_signed code --device cuda:1
.venv/bin/python -m scripts.math_fusion_code_signed report
```
