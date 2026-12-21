# 只用末层 RMS 增益迁移正文数字选择

完整 Code 3.1 为锚。预定的两档实体只允许改原 `model.norm.weight` 一张 4,096 维的 BF16 参数，原词嵌入、输出投影、所有 Q/K/V/O 和 FFN 矩阵沿用 Code 3.1。物理预算是 **7,298,011,136 参数**，推理使用原生入口。在上一轮中，单独校正停止词元的局部概率未能恢复自由生成轨迹。这次关注正文数字选择，并保留语言与实际程序上的原生候选间隔作为拟合约束。[停止校正反例](../olmo_code_if_stopping_guard/README.md) · [本轮冻结（公开摘要）](plan.public.json)

## 构造与隔离

从既有两教师非正式比较中抽取 Math 3.1 自然结束且正确、Code 3.1 原数字错误的同题轨迹，筛掉末 24 与首 16 个续写词元，在正文内按固定位置取十进制整数词元。逐前缀用两位原生教师实算。只有 Code 更偏好另一个数字且 Math 明确偏好实际生成的原数字时，才把这对词元进入拟合或对应的局部复核。冻结 6 条拟合数学轨迹和 3 条回放数学轨迹，按同一规则分别另取 12 条与 6 条实际程序执行通过轨迹、2 段与 1 段 WikiText-2 训练文本。代码与普通文本用原 Code 头部两个最可能词元的 logit 差作为局部保护。

设归一后的最后残差状态为 $u$，原输出头的两行差为 $w_a-w_b$。末层 gain 在浮点代理中对 logit 差的作用是 $(u\odot(w_a-w_b))\mathbin{\cdot}\Delta g$。先将这些数学特征投影到保护特征的正交补，以两教师数字间隔的差为目标，做固定岭闭式拟合。候选控制重排同一批目标数值，保留相同输入、候选词元对及保护空间，匹配实存 BF16 平方位移。BF16 写回操作使用原模型的浮点归一、BF16 中间状态与 BF16 全词表输出重新验证。归一参数调节存在公开先例，本轮限定为最后一个向量，并用已验证轨迹上的两个真实数字选择做显式约束。[实现](../../../scripts/olmo31_numeric_gain_transfer.py) · [LN-tuning](https://arxiv.org/abs/2211.08682) · [LayerNorm 迁移](https://arxiv.org/abs/2403.20284)

盲测固定 24 道此前未使用的 GSM8K 官方训练划分题和 16 道新编、参考代码已通过执行的程序题。对照两位原教师、定向和置换等剂量四臂。数学最多生成 1,024 词元，严格分要求显式数字正确且 EOS，原数字判分单列。程序执行统一使用原断言判分。正式 GSM8K、HumanEval 只作排除，教师预训练公开题重叠未知。[固定样本及配对判据（公开摘要）](plan.public.json)

## 首次真实构造筛查

从四个源检查点直接读取最终 RMS 权重，Code 3.1、旧 Code、Math 3.1 和公共底座的 **4,096 个 BF16 元素逐位相同**。本轮的目标是从两位模型的行为差异求一个新的可迁移方向。

同一批数学轨迹上，96 个候选拟合位置和 48 个候选回放位置都未同时满足预设的两教师数字分歧条件。门槛最低要求拟合与回放各 8 个支持位置，本次实际为 **0/96、0/48**。Code 完成 30 次序列前向，Math 完成 9 次，合计 15,128 个输入词元。复用归档续写，新增教师自由生成及反向为零。未写回任何权重，40 道盲测仍保持封存。[每条轨迹的真实支持数](fit.json)

独立复算把条件拆开。144 处中，Math 原生**全词表**首选都复现归档的正确数字，Code 原生**数字子词表**的首选也在 **144/144** 处相同。整题表现有差异，但在给入 Math 的同一段前文后，两教师在这些特定数字位置上没有可用于该构造的分歧。

另在 256 条归档数学配对里筛查 Code 原数字错误的题，只提取可以完整解析且右侧数字已结束的独立整数等式。保守规则只找到一个符合的自然错误状态。Code 自由生成把 `125−25−75+20` 算成 `35`，真值是 `45`。在这一原始前缀上，`45` 相对 `35` 的实际 logit 差，Code 为 **−0.443**，Math 为 **−0.641**，两位模型都偏向 `35`。该复算共 20 次原生序列前向、14,162 个输入词元。这个结果限于所筛的前缀与数字事件。[原生边际复算和四教师权重核验](support_audit.json)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_CACHE_PATH=/tmp/dry_disutil_20261218/olmo31_numeric_gain_transfer/cuda_cache
mkdir -p "$CUDA_CACHE_PATH"
.venv/bin/python scripts/olmo31_numeric_gain_transfer.py freeze
flock -n /tmp/dry_disutil_20261218/cuda5.lease \
  .venv/bin/python -u scripts/olmo31_numeric_gain_transfer.py fit
flock -n /tmp/dry_disutil_20261218/cuda5.lease \
  .venv/bin/python -u scripts/audit_olmo31_numeric_gain_support.py
```
