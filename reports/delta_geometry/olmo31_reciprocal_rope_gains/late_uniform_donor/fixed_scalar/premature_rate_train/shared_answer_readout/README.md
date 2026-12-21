# 同一数值答案前缀上的结束决策

将四道已经确认会被 Code 3.1 提前答错的题送进 Code 3.1、Math 3.1 和固定 0.75 融合模型。每道题保留完全相同的原提示和原错误续写，另做一个只把原答案数字换成正确数字的反事实版本。三份权重使用相同词元、分层 RoPE、原生 FlashAttention 单步和同一批形状。正确数字用于这项控制实验，未用于生成或独立任务评分。[冻结输入、模型与判据（公开摘要）](protocol.public.json)

以最高 EOS logit 减最高非 EOS logit 衡量结束余量。正值表示选择 EOS，负值表示继续。

| 题目 | Code 3.1 错 / 对 | Math 3.1 错 / 对 | 固定融合 错 / 对 |
| --- | ---: | ---: | ---: |
| 1115 | +2.453 / +2.352 | −2.969 / −3.086 | +2.621 / +2.547 |
| 3649 | +2.279 / +1.875 | −2.328 / −2.963 | +2.259 / +1.852 |
| 7421 | +1.273 / +1.281 | −3.734 / −3.750 | +1.332 / +1.375 |
| 1767 | +1.561 / +1.477 | −3.680 / −3.199 | +1.605 / +1.499 |

Code 复现全部四个原始 EOS 决策及同一个最佳非终止词元，竞争余量与原生档案相差至多 0.036。共同批形状下的完整 BF16 词表并未逐位复现旧批。三份权重在原生缓存与 SDPA 抽检的首选词元一致。[三臂余量、选词与哈希](contrasts.json) · [旧三题原队列逐位验证](../archived_author_train/README.md)

Math 对四个错答案和四个对答案都继续写，八次均从原位置选择双换行。固定融合在强制沿 Code 的简答前缀时，八次均立即结束。三位模型读取**尚未开始生成**的同一原提示时，Code 四题都首选 `Answer`，固定融合四题都首选 `Okay`，Math 两题首选 `Okay`、两题首选 `!`。这说明共享前缀上可以观察到不同的结束策略，Math 的结束余量本身无法提供这四对正确性标签。[Code 逐位置输出](code31.json) · [Math 逐位置输出](math31.json) · [固定融合逐位置输出](fixed_masked.json)

## 写入 EOS 行需要多大位移

检查同一个向量加到两个既有 EOS 行的情况。在线性读出中，它会在任一固定隐藏态上给两行同时增加相同的 logit。四组 Code 错误及正确答案隐藏态余弦为 **0.975–0.998**。若要求保持正确替换答案的 EOS logit 原值，再将最难区分的 1115 错误版本翻到 `−0.125` 以下，单这一个约束就要求首要 EOS 行至少变化原 L2 范数的 **31.63%**。这是由柯西—施瓦茨给出的单对下界。把另外三对及 25 条正确的自然结束状态都作为精确保留约束，直接求解得到两个 BF16 行的相对位移 **34.58% / 56.11%**。[逐对几何和投影结果](readout_separation.json)

若把约束放宽为保留 EOS 胜负，两个行的 BF16 相对位移降到 **5.48% / 8.89%**。这在固定特征的回放上可翻转四个错误版本，并保留四个正确替换版本。未用于拟合的真实正确结束状态有一处被翻走。逐题留一时，四个留出错误版本有三个会被翻转，其中两个的正确替换版本也被一并翻走。这个结果只评价同一隐藏态上的线性读出和 BF16 落点，没有证据表明只改 EOS 行能在独立题目的全轨迹上识别算术对错。[选择保护与逐题留一](readout_separation.json)

## 首词元与首次 EOS 的直接干预

同一冻结 Code 3.1 检查点各做四次成组原生复跑。原样的一臂逐题复现四个旧档案中的全部生成词元与真实 EOS。入口臂只把首次选中的 `Answer` 换成固定融合原生首选的 `Okay`。Code 自己的第二选择在四题上也都是 `Okay`，这一臂生成词元逐题相同。EOS 臂保留原来全部错误词元，仅把首次 EOS 换成最高的非 EOS 词元。干预后的所有步都用原 Code 权重接续。各臂共享固定批形状、原提示、缓存、分层 RoPE 和 1,536 词元预算。两次预检错误地把 `topk` 首项当作 `argmax`，在干预之前中止。正式复跑使用和原生解码器相同的 `argmax`，四臂首个完整 BF16 词表均同题逐位一致。[冻结复跑和源锁（公开摘要）](entry_vs_eos/argmax_protocol.public.json) · [四臂逐词记录（公开摘要）](entry_vs_eos/scores.public.json)

| 原始错误题 | 自然原样 | 只换入口后正确 EOS | 只换首次 EOS 后的结果 |
| --- | --- | --- | --- |
| 1115 | 6 词元错误 EOS | 449 词元 | 1,408 词元正确 EOS |
| 3649 | 5 词元错误 EOS | 469 词元 | 1,536 词元触顶 |
| 7421 | 4 词元错误 EOS | 1,023 词元 | 1,068 词元 EOS，未解析到终稿 |
| 1767 | 4 词元错误 EOS | 611 词元 | 690 词元正确 EOS |

按 **1,024** 词元预算，原样、只换入口、只换首次 EOS 的严格成功分别为 **0/4、4/4、1/4**。EOS 臂到 **1,536** 词元有 **2/4**。这个对照定位出一种更早且可救回的决策，四个病例都是先前选出的已知失败题。入口臂的干预只用于归因，学生实物从正常推理自主选词的效果由另外冻结的 128 道新题衡量。[真实停点与分数（公开摘要）](entry_vs_eos/scores.public.json) · [独立评估协议](../blind128/README.md)

## 复算

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -m scripts.probe_olmo31_premature_answer_readout freeze
for role in code31 math31 fixed_masked; do
  .venv/bin/python -m scripts.probe_olmo31_premature_answer_readout run "$role" cuda:0
done
.venv/bin/python -m scripts.probe_olmo31_premature_answer_readout report
.venv/bin/python -m scripts.measure_olmo31_premature_readout_separation
.venv/bin/python -m scripts.audit_olmo31_answer_entry_vs_eos freeze
.venv/bin/python -m scripts.audit_olmo31_answer_entry_vs_eos run cuda:0
```
