# 从多题真实首动作救回到一张原生查询投影

上一轮把 Math 3.1 的第 16 块残差放进 Code 3.1 的同前缀末位置，唯一新增的数学正确在原 Code 缓存下只给同一首词元也能复现。该首词元与两教师原先各自选择的词元均不同。这次先寻找多道互相独立的因果证据，再检验这些动作能否在完整 stock Code 3.1 权重中自主出现。原 40 道首次分岔评测题与其中唯一救回的题均排除。 [上一轮同首动作对照](../olmo31_first_fork_state_patch/README.md) · [新题与因果门槛（公开摘要）](plan.public.json)

## 构造前的因果门槛

从归档非正式比较取 Math 严格正确、Code 原数字错误且存在早期分岔的独立题。对共同前缀最后位置使用固定的第 24 块 Math 残差，仅读取混合计算的贪心首词元。随后两条接续都使用纯 Code 权重和同一原 Code 缓存，一条从原首动作继续，另一条使用这个替代动作。门槛要求至少三道不同题在原 Code 回放原数字错误时，替代动作使 Code 自己给出显式正确答案和 EOS。前缀包含的词元也计入 1,024 词元上限。

九道归档题原动作接续严格正确 **1/9**，替代动作严格正确 **6/9**。**5 道**符合冻结因果门槛，每道都是原轨迹 EOS 错答变为 EOS 正确。五道中四道从 `Answer` 换到 `Okay`，其中两道的 `Okay` 是与 Math 自然首词元不同的第三种动作。第六道首动作发生变化的题，两条分支均触及预算且答错。这些结果来自筛选过的归档题，作为构造支持。 [因果门槛、原生预检及逐题记录](causal_gate.json)

## 预先冻结的权重写回

拟合对象为完整 Code 3.1 的 `model.layers.24.self_attn.q_proj.weight` 一张 4,096×4,096 的 BF16 矩阵，保留全部 **7,298,011,136 参数**和 stock 推理入口。对每个因果正例的共同前缀，在该层最后位置对成功动作减原动作的全词表输出分差计算一个局部 VJP。使用实际通过执行的 Code 程序及成功自然结束的数学续写中的查询输入构造保护空间。对经过投影的输入与局部梯度的外积解双空间岭回归，固定 Frobenius 范数上限 0.85。对照循环错配相同的输出侧梯度，保留所有输入与保护规则，匹配实际 BF16 平方位移。训练阶段可访问 Math 残差和档案，实体自由生成走原 Code 入口。

冻结的原生回放门槛要求实体在至少两道因果正例上自主选出曾使任务恢复的替代动作，且多于同剂量对照。之后才运行全新 24 道 GSM8K 官方训练划分题和 16 道新编、参考已执行的程序题。数学以 1,024 词元内显式正确且真实 EOS 为严格主分，程序执行真实断言。正式测试题只用于去重，源教师的公共题训练重叠未知。[写回规则](materialization_protocol.json) · [实现](../../../scripts/olmo31_first_fork_query_materialize.py)

## 原生 BF16 写回证据

五条因果正例上，原始 Code **0/5**、定向查询 **4/5**、等剂量错配 **3/5** 自主选出救回时的首词元。以替代动作减原动作为分差，三臂均值分别为 **−0.4469、−0.1281、−0.3047 logit**。两份实体的实际 BF16 平方位移分别为 0.153191702 和 0.153191416，相对差 **1.87×10⁻⁶**。两份检查点各 355 张实写张量逐位复核，唯一允许变化的是第 25 块查询投影。该回放确认写回能改变构造题的原生首选，随后盲测评价对新题的作用。[五道真实分差和剂量](fit.json) · [定向实体](restore.json) · [对照实体](uniform.json)

因果筛查用 9 条共同前缀、962 个前缀词元，两臂均由 Code 接续，分别实发 4,102 和 5,669 个新增词元。拟合用 192 个代码和数学保护位置，保护矩阵秩为 192。只在五个前缀末位置计算查询输出的 VJP，捕获、拟合和实际 BF16 回放合计读取 8,365 个输入词元。构造阶段 Math 只提供锁定前缀的残差。[筛查与拟合成本](causal_gate.json)

从成品权重直接读取，第 25 块查询投影有 16,777,216 个坐标。定向和对照真实 BF16 改变分别为 3,864,514 和 4,081,627 个坐标，最大单元素变化分别是 0.01245 和 0.01234。两份变化向量的余弦为 **0.5865**，非零支持交并比为 **56.54%**。同剂量对照覆盖了部分相同权重，保留了可辨的方向差异。[落盘后差量](weight_delta_audit.json)

## 40 道独立自由生成

| 实体 | 数学原数字正确 / 24 | 显式正确且 EOS / 24 | 程序执行通过 / 16 | 严格两域等权 |
| --- | ---: | ---: | ---: | ---: |
| Code 3.1 | 24 | 23 | 2 | 54.17% |
| Math 3.1 | 23 | 22 | 2 | 52.08% |
| 定向查询 | 24 | 23 | 2 | 54.17% |
| 等剂量错配 | 24 | 23 | 2 | 54.17% |

定向、错配和原 Code 在 **40/40** 道题上的严格通过判定相同。定向相对每次重采样中的最强教师为 **0.00 个百分点［−4.17, 0.00］**，相对同剂量对照为 **0.00［0.00, 0.00］**，因此未晋级。定向相对原 Code 仍改变了 13 道数学和 1 道程序的完整轨迹。四个在实际权重回放中翻转的构造题都从 `Answer` 转到 `Okay`，而原 Code 的 24 道新数学已有 23 道以 `Okay` 起始，剩下的一道以 `Answer` 起始并在 4 个词元后正确 EOS。两实体与原 Code 的 40 道首词元也逐题相同。本轮支持构造题上的原生写回效应，独立生成没有复现首动作变化。[冻结比较、逐题输出指纹和区间](scores.json) · [逐题计分和终止](per_item.csv)

另用 100 道新数学题独立筛查该起始模式。9 道按原 Code B1 首词元入组的题上，原 Code 严格答对 1 道，定向与同剂量控制各答对 3 道。该结果支持存在可救回的条件子集，两个权重方向的差异仍没有带来可证的额外正确。[覆盖筛查与条件生成](coverage/README.md)

## 复现入口

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_CACHE_PATH=/tmp/dry_disutil_20261218/olmo31_first_fork_query_edit/cuda_cache
mkdir -p "$CUDA_CACHE_PATH"
.venv/bin/python scripts/olmo31_first_fork_query_gate.py freeze
.venv/bin/python scripts/olmo31_first_fork_query_materialize.py freeze
flock -n /tmp/dry_disutil_20261218/cuda5.lease \
  .venv/bin/python -u scripts/olmo31_first_fork_query_gate.py gate
flock -n /tmp/dry_disutil_20261218/cuda5.lease zsh -c '
 .venv/bin/python -u scripts/olmo31_first_fork_query_materialize.py fit &&
 .venv/bin/python -u scripts/olmo31_first_fork_query_materialize.py export &&
 for role in restore uniform code31 math31; do
  .venv/bin/python -u scripts/olmo31_first_fork_query_materialize.py blind --role "$role" || exit $?
 done &&
 .venv/bin/python -u scripts/olmo31_first_fork_query_materialize.py score'
```
