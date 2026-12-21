# Qwen2.5-1.5B 的共享词表保留行去重

官方 Qwen2.5-1.5B 的 tied 词表矩阵有 151,936 行，原分词器所有可产生的 ID 连续覆盖 0–151,664，包含全部特殊 ID。剩余 **271 行**是原模型输出分母的一部分。它们的行范数只有极小差异（0.41424951–0.41425031），而且在 BF16 原始位模式上只含 **19 种独立权重行**。出现最多的一行重复 48 次。以单份共享矩阵计，保存 19 个原型和 271 条索引即可减少 **387,072 个物理参数**，从 1,543,714,304 降到 **1,543,327,232（0.02507407%）**。构造使用 0 个校准 token、0 次教师前向和 0 次反向。其余 337 个权重张量逐值相同。[冻结构造与行索引](plan.json) · [实存权重指纹](construction.json)

| 两种部署共享同一份权重文件 | 逻辑词表 |
| --- | --- |
| `logical` | 通过索引恢复全部 151,936 个输入 ID 和输出列，每个重复项分别参与 softmax，保留原分母。 |
| `omit` | 只输出每个原型一次，softmax 的尾部概率权重随重复项减少。输入文本的可编码词表相同。 |

原生探针逐值核对全部 271 个保留输入 embedding。在两个 17 token 提示上，包含尾部 ID 的探针也逐值复现完整原始 logits，最大差为 0，两个提示的 16 步自由贪心序列都与教师相同。`logical` 仍恢复全部逻辑输出列，这里只计储存参数，不评价端到端时延。[原生探针](native_probe.json)

## 评测

同官方 tokenizer、原生 BF16 SDPA、2,048 token 窗口。固定 PG-19 50 篇和 C4 128 篇开发文档逐文档配对，开发和独立均以相对教师 PPL 的 95% 配对区间上界 ≤ +2% 为门槛。独立使用原固定 PG-19 test 100 篇、C4 shard 2 的 128 篇，并新跑完整 Qwen 教师。两个实体在开发均达门槛。[开发 PPL](development/summary.csv) · [开发逐篇 NLL](development/per_document.csv) · [开发判定](development/decision.json)

| 阶段与语料 | 篇数 / 目标 token | 教师与 `logical` 的 PPL | `logical` 相对教师 | `omit` 相对教师 |
| --- | ---: | ---: | ---: | ---: |
| 开发 PG-19 | 50 / 98,001 | 14.7310923942 | 0% [0%, 0%] | −1.65821×10⁻⁶% |
| 开发 C4 | 128 / 225,961 | 14.0417492189 | 0% [0%, 0%] | −2.32129×10⁻⁶% |
| 独立 PG-19 | 100 / 199,603 | 14.5690767300 | 0% [0%, 0%] | −1.70283×10⁻⁶% |
| 独立 C4 | 128 / 228,083 | 14.2258475142 | 0% [0%, 0%] | −2.53426×10⁻⁶% |

全逻辑恢复的 406 篇 NLL 全部逐值等于教师。省略重复输出的独立配对 95% 区间是 PG-19 [−1.92622×10⁻⁶%, −1.48474×10⁻⁶%]、C4 [−3.72216×10⁻⁶%, −1.78164×10⁻⁶%]。轻微下降来自删除了原 softmax 分母中的概率质量，所测文本的 token ID 和权重未改变。两种部署都通过独立留出。这个实验覆盖精确共享的尾部权重，较大的 V/O 映射已在开发判定为阴性。[独立 PPL](independent/summary.csv) · [独立逐篇 NLL](independent/per_document.csv) · [独立等参配对](independent/paired_same_budget.csv) · [独立判定](independent/decision.json) · [V/O 对照](../qwen15b_gqa_value/README.md)

## 复跑

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u scripts/score_qwen15b_tied_tail.py \
  --report reports/query_compact/qwen15b_tied_tail \
  --work /tmp/dry_disutil_20261218/qwen15b_tied_tail --device cuda:6
```
