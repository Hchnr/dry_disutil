# 有数学状态约束的低秩代码读出折叠

固定等参融合 `fixed_masked` 和原 Code 3.1。对同一批作者代码前缀取两者最后一层归一化后的隐藏态，在现有配置上用闭式回归估计从融合作用到 Code 表示的差量。读出只写回原 `lm_head.weight`，所有主干权重沿用原实体，保留 **7,298,011,136** 参数。[原固定融合](../README.md) · [冻结构造与评分（公开摘要）](protocol.public.json)

在拟合数学状态的完整样本子空间的正交补上估计输入方向。将代码目标差量截为秩 **8**，使用平均对角线的四分之一作岭正则，按系数 **0.5** 将校正乘入现有输出矩阵，最后写回 BF16。此前稀疏读出试验要求原 Code 单独执行通过的自然轨迹，构造集中在分歧位置的词元行。本轮直接使用两份模型在同一作者参考续写上的全读出状态，采样和数学保护在模型输出之前固定。[早先稀疏读出试验](../../../../math_fusion_code_readout/README.md) · [新权重映射](../../../../../../scripts/eval_olmo31_guarded_code_readout.py)

代码复用已注册为构造数据的 MBPP 作者训练池。数学取原 MATH 训练划分中排除已注册题的代数、数论参考。两域各有 16 篇构造及 8 篇独立影子验证，每篇均匀取至多 16 个参考续写目标位置。LBPP 和原 HumanEval 与代码构造题做精确和连续八词排查。融合体上的代码与数学分别重放 **1,880 和 5,679** 个输入词元，原 Code 重放代码的 **1,880** 个输入词元，包含影子验证。模型前向分别是 **48 和 24** 次，零反向。[完整词元计量及预设规则（公开摘要）](protocol.public.json)

物理 BF16 折叠后的分离验证中，代码相对 Code 教师的 KL 由 **0.00041452** 降到 **0.00030687**，参考答案 NLL 增 **0.002231 nat**。数学参考答案 NLL 变化 **−0.000242 nat**，对原融合输出 KL 为 **0.00000984 nat**。两域预锁门槛通过。代码对 Code 教师的首选一致数都是 **126/128**。这些是同前缀的两组影子词元，真实 LBPP 代码执行用相同物理检查点复核。[影子分数](shadow.json) · [实体回执](checkpoint.json)

## 原生执行结果

用原 LBPP 协议自由生成并执行全部 **101** 道。读出新实体、原融合和 Code 3.1 都通过 **14** 道，Math 3.1 通过 **11** 道。新实体与 Code 3.1 的通过题逐题相同。相对原融合同题得分变化 **0.00 个百分点［−2.97, +2.97］**，通过题有 **1 道新增和 1 道丢失**。参考代码上的分布接近延伸到本批 Code 教师的执行成功集合，融合模型的执行通过数没有增加。[原生生成与真实执行配对](lbpp_scores.json)

逐张回读 **355** 个 BF16 张量，确认仅 `lm_head.weight` 改变，另外 354 张逐位相同。秩 8 描述折叠前的更新分解，物理 BF16 输出头不保留运行时因子。用于构造的代码和数学前缀分别为 **1,259 和 3,725** 个词元，影子分别为 **621 和 1,954** 个。[物理核对与构造计量](physical_audit.json)

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
runner=scripts/eval_olmo31_guarded_code_readout.py
.venv/bin/python "$runner" freeze
.venv/bin/python "$runner" capture --role fixed_masked --device cuda:0
.venv/bin/python "$runner" capture --role code31 --device cuda:1
.venv/bin/python "$runner" build --device cuda:2
.venv/bin/python "$runner" code --device cuda:2
```
