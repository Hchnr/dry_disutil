# 预算重分配学生的原全量生成

评估物理减少 **5.011615%** 参数的 FFN128 组合实体，实际参数 **6,932,262,912**。实体来自旧 Code 与 Math 3.1 的已冻结定向规则。本轮从同一个稠密实体读权重重新分配 Q/K 和 FFN 预算，新增构造词元、教师前向和反向均为 0。上一组 160 道题决定只把两份已冻结预算学生中的 128 通道档送入原全量；原全量的逐题分数未用于调权重或选预算。 [预算与候选选择](../README.md) · [原题、配置和已存基线摘要（公开摘要）](protocol.public.json)

完整实测 **1,319 道 GSM8K** 和 **164 道 HumanEval**，同一原生 BF16 分层 RoPE、Flash Decoder、24 批量、固定 896 缓存，数学和代码生成上限分别为 512 和 384。全部提示词元 ID 与旧测试逐项一致。使用原数字提取规则和程序实际执行判分。旧 Code、Math 3.1 与 Code 3.1 的正式输出，以及未压缩定向融合的正式输出均复核了原生成设置和输出摘要。Code 3.1 为更新版本的独立参考，学生构造的代码源来自旧版。 [原始得分与重采样](scores.json) · 本次完整生成（本地文件 `results/ifeval_fusion/math_delta_path_qk_ffn_budget/formal_ffn128.json`）

| 模型 | GSM8K 原数字 / 1,319 | 未截断正确 / 1,319 | HumanEval 执行 / 164 | 原数字与执行等权 |
|---|---:|---:|---:|---:|
| 旧 Code | 712 | 471 | 74 | 49.551% |
| Math 3.1 | 695 | 529 | 67 | 46.773% |
| 未压缩定向融合 | 769 | 607 | 73 | 51.407% |
| FFN128 重分配 | **796** | **660** | **77** | **53.650%** |
| 更新版 Code 3.1 | 849 | 726 | 77 | 55.659% |

以原数字及程序执行等权，相对每次重采样中最高的来源教师，压缩学生的差是 **+4.10 个百分点［+1.40, +6.73］**。要求算术在预算内正确结束时，综合优势为 **+8.01［+5.15, +9.92］**。相对未压缩定向融合，原综合提高 **+2.24［+0.15, +4.41］**；GSM8K 新对 166 道、丢失 139 道，HumanEval 新过 6 道、丢失 2 道。与更新版 Code 3.1 相比，原综合为 **−2.01［−4.94, +0.85］**，数学原数字少 53 道，HumanEval 都通过 77 道，两个执行集合各有 9 道独有通过。

在原项目的 WikiText-2、PIQA、ARC-Easy、HellaSwag 验收中，这个更小实体相对稠密定向融合全部通过。通用三项对公共底座的交叉核对也通过，样本为 14,256 道及同词元编码的 53,345 个候选。等权差 **−0.180 个百分点［−0.502, +0.140］**，各单项区间下界均高于 −3 个百分点。 [主效用验收](../utility/quality_gate.csv) · [公共底座逐项核对](../utility/public_base_scores.json)

使用默认结构化加载和原生 Flash Decoder 时，共享 H100 上两条 B1 前缀的 64 步固定续写请求相对稠密分别慢 **45.26%［39.21, 53.54］** 和 **43.52%［31.24, 50.91］**。相对同参全 Q/K 档分别变化 **+0.20%** 和 **+0.75%**，两区间均跨零。FFN128 的实测请求峰值显存分别比稠密少约 **0.56 GiB**。 [三臂真实前缀、九轮配对和显存](../../math_delta_path_qk_ffn_native_runtime/README.md)

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.eval_rebalanced_fusion_formal freeze
.venv/bin/python -m scripts.eval_rebalanced_fusion_formal run --device cuda:2
.venv/bin/python -m scripts.eval_rebalanced_fusion_formal report
.venv/bin/python -m scripts.report_rebalanced_public_base
```
