# 十词元推理开头与层移植后的数学作答

复用 OLMo 3 7B 的 Code、IF 及已冻结的第 9–16 层完整移植检查点。模型参数、分词、GSM8K 题文、分层 RoPE、BF16 贪心解码和答案判分相同。原始提示外，预先固定两个同为 **10 个词元**的回答开头。中性开头是 `Here is my response to the mathematical question.`，推理开头是 `Let's work through the calculations.\nFirst,`。两者均无题目信息及答案，从原 512-token 预算中扣除固定开头，判分只读取模型自己生成的后续内容。[协议和候选来源](protocols.json)

| 模型 | 原始提示，诊断 32 题 | 中性开头，诊断 32 题 | 推理开头，诊断 32 题 |
| --- | ---: | ---: | ---: |
| Code | 18 | 11 | 28 |
| IF | 9 | 9 | 26 |
| 第 9–16 层完整移植 | 12 | 10 | 27 |

原始提示下的三组文本全部逐题复现旧诊断。完整移植的生成词元中位数为 4，中性开头后仍为 4，推理开头后为 89.5。推理开头相对原始提示的正确率配对差为 **+46.88 个百分点** [31.25, 65.63]，相对等长中性开头为 **+53.13 个百分点** [37.50, 68.75]。[诊断逐组](scores.csv) · [同题配对](paired.csv)

## 不重叠的 128 道 GSM8K 复查

固定上述开头及三套权重，以问题 ID 的 SHA256 顺序从 GSM8K 测试文件抽取 128 题，核查与诊断 32 题的规范化题文重叠为零。本轮是数学单项复查，完整移植的原有代码与 IFEval 诊断协议继续用于融合判定。[固定选题 ID](protocols.json) · [第一轮完整移植](../layer_graft.md)

| 模型 | 原始提示正确数 | 中性开头正确数 | 推理开头正确数 | 推理开头后生成词元中位数 |
| --- | ---: | ---: | ---: | ---: |
| Code | 75/128 | 29/128 | 112/128 | 135 |
| IF | 30/128 | 24/128 | 110/128 | 84.5 |
| 第 9–16 层完整移植 | 43/128 | 30/128 | 112/128 | 97 |

完整移植档相对原始提示提升 **+53.91 个百分点** [44.53, 63.28]，相对等长中性开头提升 **+64.06 个百分点** [55.47, 72.66]。三者统一使用推理开头后，移植档相对 Code 的差为 **0.00 个百分点** [−5.47, +5.47]，相对 IF 为 **+1.56 个百分点** [−2.34, +6.25]。这些结果表明，移植模型在原始提示下的短回答可受很小的输入干预而改变，尤其对照了同样长度的中性前缀。完整移植的等参数融合仍需满足数学、可执行代码和指令能力的联合指标。[成绩、长度与输出摘要](scores.csv) · [配对区间](paired.csv)

## 复现

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
.venv/bin/python scripts/graft_math_prefill.py --output results/ifeval_fusion/graft_math_prefill --device cuda:7
.venv/bin/python scripts/graft_math_prefill.py --confirm-math \
  --output results/ifeval_fusion/graft_math_prefill_transfer --device cuda:7
.venv/bin/python scripts/report_graft_math_prefill.py --replication results/ifeval_fusion/graft_math_prefill_transfer
```
