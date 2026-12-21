# 固定系数融合的 MATH-500 与 LBPP 复评

对已经完成 GSM8K 和 HumanEval 的 **0.75 固定掩码融合**、完整 Code 3.1 和完整 Math 3.1 进行同题复评。三份模型各有 **7,298,011,136** 个参数。融合权重与原评测使用的是同一份 BF16 文件。新评测题目及生成、计分和比较规则均在模型运行前冻结。[等参构造与原评测](../README.md) · [冻结协议（公开摘要）](protocol.public.json)

## 结果

| 模型 | MATH-500 原数字正确 | MATH-500 显式正确且实际结束 | LBPP 全部断言通过 | 两项严格等权 |
| --- | ---: | ---: | ---: | ---: |
| Code 3.1 | 81/93 | 70/93 | **14/101** | 44.57% |
| Math 3.1 | 77/93 | **73/93** | 11/101 | 44.69% |
| 固定掩码融合 | **84/93** | **73/93** | **14/101** | **46.18%** |

两项严格等权相对每次重采样的最强单教师为 **+1.49 个百分点［−4.26, +4.80］**，相对每项各自最好的教师等权为 **0.00［−4.80, +3.68］**。数学采用原数字计分时，对最强单教师的等权差为 **+1.61［−1.03, +4.26］**。两种计分的合并区间都包含零。[配对区间、逐题得分和轨迹校验值](scores.json)

相对 Math 3.1，融合在严格数学上新对 8 道、丢失 8 道。相对 Code 3.1，融合在代码上新通过 1 道、丢失 1 道。事后计数的两教师正确题并集为 **82/93** 和 **18/101**，比融合总正确数分别多 9 道数学和 4 道代码。

## 题目和评分

- **数学**采用原 PRM800K 的 MATH-500。仅取作者金标为一个整数或十进小数、且与原参考解答最后一个数字方框相符的题。全源共 500 道，其中 231 道遇到历史或组内题目重叠，176 道未满足标量金标规则，冻结 **93 道**。难度 1、2、5 分别为 **32、60、1** 道。这组结果主要覆盖初级标量题。原 64 道教师互补性评测题已经在历史池内。[MATH-500 固定发布](https://github.com/openai/prm800k/blob/7ecc794703b2877f63226f2477a49b34f9b25163/prm800k/math_splits/test.jsonl) · [此前独立的教师互补性实验](../../../../math500_teacher_complementarity/README.md)
- **代码**采用 LBPP Python 固定发布的测试划分。排除一个数据集 canary 后有 161 道。仅取单个公开入口、原作者实现能在现有隔离环境跑过全部测试的题，冻结 **101 道**。题面保留作者说明，预填该入口的 Python 函数签名并去掉类型注解。测试 setup 和断言在实际生成后执行。setup 的候选模块导入由同一执行命名空间提供，断言本身保持作者发布内容。排除 11 道历史或组内重叠、49 道接口或参考执行不符合条件的题。[LBPP 论文](https://aclanthology.org/2024.findings-emnlp.772/) · [Python 固定发布](https://huggingface.co/datasets/CohereLabs/lbpp/tree/054f32b5c7a168003d230e34288f689955fd9866/python)

从固定的 Parquet 独立重建了 101 个代码提示和全部 **553 个测试片段、588 条断言**。同批前缀的三份分词器逐题得到相同词元，未使用保留别名。没有发现公开说明直接匹配完整测试、完整断言或同函数同字面参数调用。独立重跑的作者参考实现全部通过。[独立出题与执行审计](lbpp_protocol_audit.json)

查重覆盖冻结时的项目规约、题库和其他注册材料，比较规范化整题、替换数字后的整题和连续八词。原 MBPP 测试集与项目旧材料精确重合 386 道，其余多有词序列重叠。两道通过文本排查的 MBPP 题未通过原计划的接口和参考程序筛选，因此切换到 LBPP。项目历史不覆盖各教师的预训练数据。[原 MBPP 固定发布](https://raw.githubusercontent.com/google-research/google-research/f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/mbpp.jsonl)

三臂使用一致的提示词元序列、BF16、原生分层 RoPE 和贪心解码。数学上限 **1,536** 词元，代码 **512**。数学主要计最后一个显式标量答案正确且模型实际输出终止词元。代码主要计全部原作者测试执行通过。两项等权。按题独立配对重采样 **10,000** 次，每次都重新取最强完整单教师的等权分数。原项目数字回退、分领域最强教师和两教师逐题正确并集另报。[执行和评分入口](../../../../../../scripts/eval_olmo31_fusion_independent_domains.py)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
runner=scripts/eval_olmo31_fusion_independent_domains.py
.venv/bin/python "$runner" freeze
.venv/bin/python "$runner" run --role fixed_masked --device cuda:0
.venv/bin/python "$runner" run --role code31 --device cuda:1
.venv/bin/python "$runner" run --role math31 --device cuda:3
.venv/bin/python "$runner" report
```
