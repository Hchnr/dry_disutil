# MATH-500 中两位 OLMo 3.1 教师的长预算互补性

对官方 MATH-500 中预先固定的 **64 道题**，分别用原 Code 3.1 与 Math 3.1 生成一次。两位教师保留完整权重，共用提示、分词器普通编号与生成协议。计算在相同题目上的独有正确、共同正确，以及事后逐题任选一个正确答案的上限。该上限使用已知金标，衡量可供利用的答案空间。[冻结协议（公开摘要）](plan.public.json) · [OpenAI 官方 500 题发布](https://github.com/openai/prm800k/blob/7ecc794703b2877f63226f2477a49b34f9b25163/prm800k/math_splits/test.jsonl) · [原论文](https://arxiv.org/abs/2305.20050)

## 两位教师的逐题互补

| 预算与计分 | Code 正确 | Math 正确 | 共同正确 | Code 独有 | Math 独有 | 两教师并集 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 前缀，原数字 | 14 | 4 | 3 | 11 | 1 | 15 |
| 512 前缀，EOS 且原数字正确 | 4 | 1 | 1 | 3 | 0 | 4 |
| 512 前缀，最后显式数值正确 | 3 | 1 | 1 | 2 | 0 | 3 |
| 512 前缀，EOS 且最后显式数值正确 | 3 | 1 | 1 | 2 | 0 | 3 |
| 1,536，原数字 | 35 | 33 | 25 | 10 | 8 | 43 |
| 1,536，EOS 且原数字正确 | 32 | 26 | 24 | 8 | 2 | 34 |
| 1,536，最后显式数值正确 | 27 | 25 | 20 | 7 | 5 | 32 |
| 1,536，EOS 且最后显式数值正确 | 27 | 25 | 20 | 7 | 5 | 32 |

延长预算后，两位教师各新增 24 道 EOS 且显式正确。原数字的两教师并集比最强教师高 **12.50 个百分点［95% 配对区间 +4.69, +17.19］**；要求真实 EOS 后，原数字并集只高 **3.13［0, +7.81］**。Code 有 32 道真实 EOS，Math 有 26 道，两位教师各自的 EOS 都被原数字评分判为正确。这个子集的互补在长轨迹中出现，其中有一部分依赖触顶时的末数字回退。[逐题评分、交集和配对区间](scores.json) · Code 原生轨迹（本地文件 `results/ifeval_fusion/math500_teacher_complementarity/trajectory_code31.json`） · Math 原生轨迹（本地文件 `results/ifeval_fusion/math500_teacher_complementarity/trajectory_math31.json`）

## 无金标回退实际拿回了什么

在看到输出前追加冻结一个回退规则。先用 Code，只要真实 EOS 且最后显式数值可解析就接受，否则再用 Math。1,536 档有 **37/64** 道调用 Math，其中 5 道符合回退接收条件。严格显式 EOS 的正确数从 **27 增到 32**，其余 32 道弃权。按归档轨迹计算，生成词元由 78,566 增到 132,240，为单跑 Code 的 **1.683 倍**。512 代理多用了 **1.960 倍**生成词元，严格正确数仍为 3。[回退规则](routing_plan.json) · [回退覆盖、区间与词元成本](routing_scores.json)

逐条核查长预算的 5 道回退成功，其中 **3 道 Code 已经正确结束**，但分别因行内 `final answer` 或 `\boxed{…}\)` 的 TeX 闭式而未获严格格式认可。剩余 **2 道**是 Code 触顶且原数字错误、Math 自然结束并答对，题号为 `test/algebra/2159.json` 和 `test/intermediate_algebra/834.json`。预算拉长后确有可利用的互补，当前回退的 5 道严格增益里，真正挽回的解题失败是这 2 道。结论限于两位教师、固定规则和这 64 道纯标量题。[逐题评分记录](scores.json) · [回退统计实现](../../../scripts/report_math500_teacher_router.py)

## 取样与评分

固定原数据提交 `7ecc794703b2877f63226f2477a49b34f9b25163`，JSONL 与官方 Git LFS SHA-256 一致。只取难度 3–5、作者金标为单个整数或十进小数、且与作者解答最后一个纯数字方框一致的题。对 15,199 个历史规范化问题作全文和连续八词排查，包括 GSM8K、GSM1k、SVAMP、ASDiv 和项目既往注册题。224 道符合固定条件，按上游题目 ID 与冻结盐一起取哈希排序前 64 道，难度 3/4/5 分别 22/26/16 道。教师是否在预训练资料里接触过公开基准未知。本次数字只描述该纯标量子集。[题目 ID、来源哈希和排除统计（公开摘要）](plan.public.json)

两位教师在同型 H100 上按原分层 RoPE、BF16、贪心、批量 12、1920 缓存运行，最长生成 1,536 词元。只有 EOS 或预算耗尽才结束，即使中途出现答案标记也继续。512 口径直接截取同一条长轨迹的前 512 个原生词元，属于短预算代理。一题只有在预算内真实观察到 EOS 才计自然结束。原数字沿用项目的标准数字评分，允许在无显式答案时回退到末尾数字。严格显式口径要求最后一次明确答案声明为精确相等的整数或小数，括号或分数后缀等混合表达式不当成单个数字。EOS 且显式正确同时要求两项成立。原正式 GSM8K、HumanEval 的评分继续沿用各自的协议。[复用的原生生成](../../../src/drydistill/olmo_decode.py) · [复用的数字评分](../../../src/drydistill/generation.py) · [本次评测入口](../../../scripts/audit_math500_teacher_complementarity.py)

## 复跑

```bash
export PYTHONPATH=src:.
export HF_HUB_OFFLINE=1
curl -fLsS 'https://media.githubusercontent.com/media/openai/prm800k/7ecc794703b2877f63226f2477a49b34f9b25163/prm800k/math_splits/test.jsonl' \
  -o data/diagnostics/math500_prm800k_7ecc794.jsonl
.venv/bin/python scripts/audit_math500_teacher_complementarity.py freeze
flock -n /tmp/dry_disutil_20261218/cuda2.lease .venv/bin/python scripts/audit_math500_teacher_complementarity.py evaluate --role code31 --device cuda:2
flock -n /tmp/dry_disutil_20261218/cuda3.lease .venv/bin/python scripts/audit_math500_teacher_complementarity.py evaluate --role math31 --device cuda:3
.venv/bin/python scripts/audit_math500_teacher_complementarity.py score
.venv/bin/python scripts/report_math500_teacher_router.py
```
