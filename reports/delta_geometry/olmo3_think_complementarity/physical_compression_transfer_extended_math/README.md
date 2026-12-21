# OLMo 3 7B 物理压缩的数学续写长度诊断

沿用原 16 道已暴露数学题、原提示和完整融合母体、继承 Q/K 支持、重选 Q/K 支持三个固定权重包。母体有 7,298,011,136 个 BF16 参数，两份学生均有 6,849,500,672 个。三个执行均用批量 8、原生 eager Decoder、分层 RoPE、贪心逐词生成和原 EOS 判定。本轮把续写上限从 2,048 加到 3,584 个词元。最长提示仍为 142，分配的缓存长度从 2,304 改为 3,840。仅评这组数学题，权重和原提示保持冻结。 [原物理包与短预算结果](../physical_compression_transfer/README.md) · [冻结协议（公开摘要）](protocol.public.json)

每道题将本次完整生成轨迹与归档的短预算轨迹逐词比较。原来必须因触顶结束且全部 2,048 个输出词元与长轨迹前缀一致，长轨迹最终正确并自然 EOS，才记为延长救回严格答案。分别统计旧轨迹已产出正确值但缺 EOS，以及旧轨迹未获得正确值、延长后才得到正确值。另列原先自然结束后保持完全一致的轨迹及任何前缀分歧。评分使用原终答案解析规则，严格正确仍需 EOS。 [独立生成和配对入口](../../../../scripts/olmo3_compression_extended_math.py)

## 严格答案与停因

48 条轨迹都完整匹配各自归档的短预算前缀。旧预算下自然 EOS 的 25 条响应在长预算下复现了全部词元及 EOS 停因。两种缓存分配下没有观测到短轨迹前缀分歧。 [逐题前缀与停因](paired_length.json)

| 实物 | 短预算严格 / 16 | 长预算严格 / 16 | 原触顶沿同一前缀严格救回 | 其中原无正确值 / 原已正确但缺 EOS | 长预算仍触顶 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 完整融合母体 | 10 | 16 | 6 | 6 / 0 | 0 |
| 继承原 Q/K 支持 | 7 | 15 | 8 | 7 / 1 | 1 |
| 按融合权重重选 Q/K | 8 | 14 | 6 | 4 / 2 | 2 |

长预算下三臂的正确值数都等于各自的严格正确数。仍触顶的均未得到正确值。继承支持臂触顶在数论 0426，重选支持臂触顶在数论 0789、0803。两份压缩实物分别有 8 题和 6 题仅靠延长原轨迹就达到严格通过；在这组已暴露题上，继承支持与母体的严格差距由 3 题缩至 1 题，重选支持与母体的差距仍为 2 题。 [母体真实轨迹摘要](dense_parent_receipt.json) · [继承支持真实轨迹摘要](transferred_support_receipt.json) · [重选支持真实轨迹摘要](rewritten_qk_receipt.json)

## 生成长度

中位数和总数按真实输出词元计算。第一组是全部 16 题，包含还在长预算触顶的输出。第二组固定为三臂共同严格通过的 13 题。最后两列先在每道共同题上计算相对母体的差值或比值，再取中位数。 [13 道共同通过题的逐题长度](length_cost.json)

| 实物 | 全部 16 题长度中位数 | 全部 16 题总词元 | 共同 13 题长度中位数 | 同题长度差中位数 | 同题相对长度变化中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 完整融合母体 | 1,654 | 32,726 | 1,504 | 0 | 0.000% |
| 继承原 Q/K 支持 | 2,326 | 34,979 | 1,734 | −20 | −1.838% |
| 按融合权重重选 Q/K | 1,927 | 34,574 | 1,653 | +9 | +0.503% |

在全部 16 题上，继承和重选分别比母体多生成 2,253 和 1,848 个词元，其中 1,670 和 1,762 个来自共同通过集合之外的 3 道题。共同通过题的逐题差中位数接近零，继承有 7 道比母体短、6 道更长，重选有 6 道较短、7 道更长。该结论限于这组已暴露的长度诊断，未用于权重选择或留出评测。

## 复现

从仓库根目录运行，使用原固定物理包。脚本分别锁定 GPU3、5、6，三条生成命令可以并行。

```bash
export PYTHONPATH=.:scripts:src HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/olmo3_compression_extended_math.py freeze
.venv/bin/python scripts/olmo3_compression_extended_math.py evaluate --role dense_parent
.venv/bin/python scripts/olmo3_compression_extended_math.py evaluate --role transferred_support
.venv/bin/python scripts/olmo3_compression_extended_math.py evaluate --role rewritten_qk
.venv/bin/python scripts/olmo3_compression_extended_math.py compare
```
