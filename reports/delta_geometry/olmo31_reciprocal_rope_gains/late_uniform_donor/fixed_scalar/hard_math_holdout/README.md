# 固定系数融合在 MATH 难度 4–5 的独立复评

固定系数 **0.75** 的掩码融合，与完整 Code 3.1、Math 3.1 比较。三份 BF16 模型均为 **7,298,011,136** 参数，与上一轮 MATH-500 和 LBPP 使用的检查点相同。上一轮的 93 道数学题中有 92 道难度为 1–2，这次在同一原始基准的完整测试划分中补测难度 4–5。[检查点构造](../README.md) · [前一轮独立结果](../independent_domains/README.md)

## 结果

| 模型 | 难度 4 严格正确 | 难度 5 严格正确 | 显式正确且实际结束 | 显式正确，含触顶输出 |
| --- | ---: | ---: | ---: | ---: |
| Code 3.1 | **43/64** | **30/64** | **73/128** | **74/128** |
| Math 3.1 | 34/64 | 18/64 | 52/128 | 57/128 |
| 固定掩码融合 | 42/64 | **30/64** | 72/128 | 73/128 |

融合的严格数学相对最强教师差 **−0.78 个百分点［−7.03, +5.47］**。放宽实际结束条件后点差与区间相同。与上一轮已冻结的 LBPP 代码结果等权汇总后，相对最强单教师差 **−0.39［−3.91, +3.13］**。[同题得分、配对区间及原生生成哈希](scores.json)

三臂的实际终止数分别为融合 **76/128**、Code **75/128**、Math **52/128**。严格数学中，两教师均对 **49** 道，Code 独有 **24** 道，Math 独有 **3** 道，并集合计 **76** 道。融合吸收了 Math 独有的 **1/3** 道，也解出 **7 道两位教师均未解出的题**。相对 Code，融合新增 8 道、丢失 9 道。[三模型逐题指标](scores.json)

## 评测范围

核验完整测试划分的 7 个主题、**5,000** 道题。对原作者解答的最后一个方框，只接受可精确表示为有理数的答案。以固定散列顺序在难度 4、5 各取 **64** 道，共 **128** 道，其中整数 **101** 道，非整数有理数 **27** 道。仅两份作者解答有多个方框，两个方框的数值分别一致。所有 **500** 道 PRM800K MATH-500 题都进入排除集，另核对项目既有题目、数字遮盖后的整题和连续八词。题目去重范围限于项目记录与已指定题库，完整教师的预训练文本不可核对。[MATH 作者仓库](https://github.com/hendrycks/math) · [七主题固定发布](https://huggingface.co/datasets/EleutherAI/hendrycks_math/tree/21a5633873b6a120296cce3e2df9d5550074f4a3) · [冻结题目、输入和文件哈希（公开摘要）](protocol.public.json)

三份模型使用逐题相同的输入词元、BF16、分层 RoPE、贪心、批量 **12** 和 **2,048** 个生成词元上限。主要指标要求最后一次明确声明的有理数精确正确，并在预算内实际输出终止词元。显式答案的正确率、两教师逐题正确并集和难度分项另报。还将新数学严格得分与此前已经评分的 LBPP 等权汇总，作为旁证。配对区间在每次重采样时重新取最强教师。参考解答和答案只进入评分，不拼接到模型提示。[生成和精确答案评分](../../../../../../scripts/eval_olmo31_fusion_hard_math.py) · [LBPP 固定评测与结果](../independent_domains/scores.json)

冻结困难题协议后，单独用新评分器重读上一轮的原生生成。保留相同的真实终止条件，允许明示的行内答案和 TeX 外层包装后，原 93 道的融合、Code、Math 分别从 **73、70、73** 变为 **81、77、73**。这一评分敏感性分析复用原生成，和 LBPP 等权时相对最强完整教师为 **+2.15 个百分点［−1.03, +5.33］**。困难题结果使用新协议，上一报告中的原指标仍可复算。[同轨迹复评和受影响题号](previous_subset_scoring_audit.json)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
runner=scripts/eval_olmo31_fusion_hard_math.py
.venv/bin/python "$runner" freeze
.venv/bin/python "$runner" run --role fixed_masked --device cuda:0
.venv/bin/python "$runner" run --role code31 --device cuda:1
.venv/bin/python "$runner" run --role math31 --device cuda:2
.venv/bin/python "$runner" report
```
