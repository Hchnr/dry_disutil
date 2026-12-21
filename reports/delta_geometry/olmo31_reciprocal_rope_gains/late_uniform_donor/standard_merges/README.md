# OLMo 3.1 的 Task Arithmetic 与 TIES 全模型对照

固定公开基座 Olmo-3-1025-7B、Olmo-3.1-7B-RL-Zero-Code 与 Olmo-3.1-7B-RL-Zero-Math 三份快照。两位教师的官方模型卡都列出同一基座。每份构造保持单教师 **7,298,011,136** 参数、Code 3.1 的原生配置与分词器，完整导出 BF16 张量。 [权重与算法冻结](design.json) · [Code 模型卡](https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Code) · [Math 模型卡](https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Math)

Task Arithmetic 用系数 **1.0** 将两种完整任务向量加回共享基座。TIES 分别保留两个完整向量经绝对值全局排序的前 **20%**，根据和选符号，对同号非零增量取均值，以系数 **1.0** 写回基座。系数和比例沿用项目里的固定参照规则，构造与取参均不访问任务数据。这个试验提供固定配方的可复验对照。[Task Arithmetic](https://arxiv.org/abs/2212.04089) · [TIES-Merging](https://arxiv.org/abs/2306.01708) · [全模型构造与配对脚本](../../../../../scripts/eval_olmo31_standard_merges.py)

## 完整同题测量

| 实体 | GSM8K 原数字 / 1,319 | 数字正确且真实 EOS / 1,319 | HumanEval 实际执行 / 164 | 原专项相对最强教师，百分点 |
| --- | ---: | ---: | ---: | ---: |
| Task Arithmetic | 556 | 337 | 74 | −12.02［−14.91, −9.12］ |
| TIES | 732 | 559 | 76 | −4.74［−7.41, −2.08］ |
| 固定 0.75 并保留原列 | 900 | 751 | 79 | +2.54［+0.30, +4.83］ |

固定 0.75 的原列候选相对较强 TIES 的等权差为 **+7.28［+5.31, +9.33］**，严格真实 EOS 的等权差为 **+8.19［+6.29, +10.21］**。本地两臂采用预锁的单一全模型配方，比较没有按任务搜索 Task Arithmetic 或 TIES 的系数。全模型合并与晚层定向合并均使用相同 BF16 结构、提示、生成上限和断言。这些结果限定于所列检查点与配方。 [基线物理回执](task.json) · [全局裁剪回执](ties.json) · [冻结生成协议（公开摘要）](formal_protocol.public.json) · [全套置信区间](scores.json) · [同题直接比较](fixed_vs_standard.json)
