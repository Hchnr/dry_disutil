# 末层 FFN 的数学教师写回

固定已有的 OLMo 3.1 同参融合，尝试把 Math 3.1 对参考算术步骤的优势写入末层 FFN。两份候选均为 **7,298,011,136** 个物理参数，独立重载核验了全部 BF16 张量。与原融合相比，候选只改变 `model.layers.31.mlp.down_proj.weight`。评估分为参考前缀上的局部影响和独立题的原生自由生成，两种指标分别计量。[物理检查点及哈希](all_math_suffix/checkpoints.json)

## 何时写回教师的方向

让 Code 3.1、Math 3.1 和固定融合读取相同题面及作者参考解答前缀。每个算术位置以原融合概率最大的非目标词元为共同竞争项，比较三臂的正确词元与该竞争项的 logit 差。只选原融合尚未领先、Math 对这个共同竞争项的优势比另两臂都至少高 **0.125**、正确词元在 Math 中位列前 8 的位置。每题最多选 8 个位置，单位置请求的 logit 增益最多为 0.75。[一致词元和选取规则](protocol.json)

以真实融合状态为输入，经末层 post-FFN RMS 和最终 RMS 的局部导数，将目标 logit 方向换算为下投影的输出残差。闭式求解前从写入输入方向去掉代码参考状态张成的子空间。在同一正交补空间内随机旋转输入方向构造对照，保持输入方向之间的 Gram 矩阵，再匹配落盘 BF16 权重平方位移。两臂位移相对差为 **0.00101%**，保护后的 Gram 相对误差为 **2.14×10⁻⁷**。首次单精度薄 SVD 未达到事先固定的 Gram 门槛，导出前换用双精度对称分解及同种子 QR，筛选与匹配门槛沿用原协议。[拟合规则与实际剂量](all_math_suffix/fit.json) · [求解器复算记录](all_math_suffix/gram_recovery.json)

实读落盘权重后，两臂的 Frobenius 位移均为该张权重范数的 **0.0724%**。定向写回改变约 **482 万**个 BF16 系数，随机对照改变约 **905 万**个。按原权重的绝对值分箱，最小一档在定向和随机对照中分别承载 **31.64% 和 42.81%** 的平方位移，最大一档承载 **15.02% 和 2.53%**。对照只匹配写入前的输入 Gram 与落盘后的总平方位移，各幅值档的实际改动不同。[权重实际位移分布](all_math_suffix/physical_displacement.json)

数学和代码各用既有 **16 道拟合题、8 道参考前缀复核题**。初次均匀取数学位置只得到 **2 题 3 个**合格点，未导出。随后保持原题和每题上限，查看同一解答的全部算术后继位置。在 **650** 个拟合候选位置中，最终取 **11 题 34 个**，其中 8 个位置的 Math 对共同竞争项的边际为正。三臂合计重放 **18,917 个**输入词元，包含同一参考解答在不同模型上的重复前向。闭式变换使用参考解答与教师前向，无梯度训练和新增教师采样。[均匀取位失败](fit.json) · [完整算术取位协议](all_math_suffix/protocol.json) · [捕捉的具体前缀（公开摘要）](all_math_suffix/cases.public.json)

## 固定参考前缀上的效果

实际重新加载两份 BF16 权重，在独立于拟合的数学和代码参考前缀上评分。NLL 变化均相对原融合，单位为 nat。

| 参考位置 | 位置数 | 定向写回的平均 NLL 变化 | 同剂量随机方向的平均 NLL 变化 |
| --- | ---: | ---: | ---: |
| 满足同一规则的数学位置，来自 4 道题 | 7 | −0.024452 | −0.000041 |
| 全部算术数学位置 | 255 | −0.000004 | +0.000031 |
| 代码位置 | 128 | −0.000980 | −0.000057 |

写回在 7 个合格目标上全部保留原首选，正确目标仍均未升到第一。128 个代码位置的首选词元全部保留。全部数学位置中，正确词元为首选的计数从 230 处降到 229 处。按预锁规则通过参考前缀复核，进入原生自由生成测试。[实际 BF16 参考前缀评分](all_math_suffix/shadow.json)

## 独立题的原生自由生成

这 48 道题来自作者 MATH 训练分片中的代数和数论，难度为 3、4、5，每个学科与难度组合各 8 道。相对于本次写回使用的参考题均是新题。模型等参、提示词元相同，按各自词表原生 BF16 贪心生成，批量为 12，上限为 1,536 个新词元。主指标为显式有理数正确且使用真实 EOS。作者方框口径和只看答案数字的分数另列。所有模型都完成 48 题。教师预训练是否已经见过这些公开题目未知。[独立题协议、源评分器与原融合诊断](../../rational_branch_scout/README.md)

| 原生模型 | 显式精确数值 | 显式精确数值且 EOS | 作者方框等价且 EOS |
| --- | ---: | ---: | ---: |
| Code 3.1 | 28 | 26 | 11 |
| Math 3.1 | 19 | 18 | 4 |
| 原固定融合 | 30 | 28 | 9 |
| 定向写回 | 29 | 27 | 9 |
| 同剂量随机对照 | 29 | 28 | 8 |

严格口径下，定向写回相对原融合和随机方向的配对差均为 **−2.08 个百分点［−8.33, +4.17］**，相对每次重采样里成绩较高的来源教师为 **+2.08［−4.17, +8.33］**。相对原融合，定向写回新增 1 道、丢失 2 道。新增题两臂均算出 3，原融合的答案带题目单位，预锁解析只接受定向臂的纯数字答复。丢失题的定向臂都达到长度上限，原融合都给出正确数值并自然结束。Math 3.1 和 Code 3.1 的逐题正确并集有 28 道，与原融合的总分相同。参考解答上真实发生的局部概率变化，在这个剂量和题组上的整题结果未优于原融合。128 个代码参考位置的保护结果只涉及固定前缀，本轮原生自由生成只测数学。[五臂生成哈希、逐题迁移和配对区间](all_math_suffix/independent/paired_scores.json)

## 复现

先准备冻结协议引用的原生模型、参考文本和 [独立数学协议的作者评分代码](../../rational_branch_scout/README.md)。三种捕捉角色为 `fusion`、`code`、`math`，需要逐个运行或为每个角色选有足够显存的设备。导出和捕捉会在临时目录写入大量 BF16 数据，已有封存结果可直接核验。

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -m scripts.run_olmo31_math_margin_dense_suffix freeze
.venv/bin/python -m scripts.run_olmo31_math_margin_dense_suffix capture fusion cuda:0
.venv/bin/python -m scripts.run_olmo31_math_margin_dense_suffix capture code cuda:0
.venv/bin/python -m scripts.run_olmo31_math_margin_dense_suffix capture math cuda:0
.venv/bin/python -m scripts.recover_olmo31_math_margin_gram cuda:0
.venv/bin/python -m scripts.audit_olmo31_math_margin_bf16
.venv/bin/python -m scripts.run_olmo31_math_margin_dense_suffix shadow transport cuda:0
.venv/bin/python -m scripts.run_olmo31_math_margin_dense_suffix shadow control cuda:0
.venv/bin/python -m scripts.run_olmo31_math_margin_dense_suffix score
.venv/bin/python -m scripts.report_olmo31_dense_math_margin_ffn run code cuda:0
.venv/bin/python -m scripts.report_olmo31_dense_math_margin_ffn run transport cuda:0
.venv/bin/python -m scripts.report_olmo31_dense_math_margin_ffn run control cuda:0
.venv/bin/python -m scripts.report_olmo31_dense_math_margin_ffn score
```
