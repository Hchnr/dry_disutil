# 程序提示差异的共享隐藏态与注意力缓存

固定同一个 Math3.1／Code3.1 融合检查点，比较两个 13 词元的开头。其余提示 ID 和位置保持相同，函数题和执行测试也完全相同。12 道已有开发题用于估计方向。另一组来自提前登记的独立编写者，共 12 道题、74 个断言，仅用于复验。独立题在这份融合父件上的这些干预先前未运行。两组每条程序使用自己的签名，签名补全阶段在同题所有干预臂均给出完全相同的声明。

## 跨题对齐了激活变化，执行增益没有随之转移

在声明末尾捕获第 16 层 BF16 残差，计算“直接要求实现函数”的残差减去原“评分者将运行代码”请求的残差。共享方向取全部开发差值平均，不读取评分或程序词元。开发评测中按底层题型排除整个同类组；独立评测的 12 道题都使用同一开发平均向量。反向按实际 BF16 残差位移能量配平。逐题供体臂提供该题实测的完整残差方向作为参照。

| 干预 | 已见开发题 / 12 | 独立程序 / 12 |
| --- | ---: | ---: |
| 原请求 | 1 | 6 |
| 改首句 | 7 | 6 |
| 同题残差 | 4 | 4 |
| 共享残差 | 5 | 5 |
| 等能量反向 | 2 | 4 |

开发平均残差 L2 为 **8.235**，单题位移中位数 **8.660**。共享向量与每题两种提示之间的实际残差差值的余弦中位数分别为 **0.920 和 0.926**。独立题中，直接改首句新增一道、失去一道，共享残差失去一道、无新增。同一题内，各臂声明后的第一个预测词元逐题相同，整题差异出现在后续生成。开发重复的原提示及改写提示逐词复现已有档案。[冻结设计](protocol.json) · [逐题开发回执](development.json) · [逐题独立回执](independent.json)

## 预填时改变的缓存位置与层决定续写

两种提示都完成原生预填，再在同一个解码图上续写。只在预填已得到首个强制围栏词元之后换入登记的 K/V；未选中的位置保留原请求的缓存。全部换入时，两批共 **24/24** 条续写的词元与直接改首句逐一相同。这提供了缓存路径的完整正对照。

| 替换范围 | 开发执行通过／且自然结束 | 独立执行通过／且自然结束 |
| --- | ---: | ---: |
| 原请求 | 1/12 ／ 1/12 | 6/12 ／ 4/12 |
| 整份预填缓存 | 7/12 ／ 1/12 | 6/12 ／ 1/12 |
| 仅首句的 13 个位置，全部层 | 6/12 ／ 4/12 | 8/12 ／ 5/12 |
| 仅同文后缀，全部层 | 3/12 ／ 0/12 | 6/12 ／ 3/12 |
| 仅前 16 层，全部提示位置 | 6/12 ／ 5/12 | 8/12 ／ 6/12 |
| 仅后 16 层，全部提示位置 | 1/12 ／ 0/12 | 4/12 ／ 0/12 |

独立题的两种部分替换保留原模型通过的六道程序，并新增同样两道。只换前 16 层时两道新增程序均自然结束，完整移植的严格正确数反而从 4 降到 1。前 16 层只承载全部缓存变化平方能量的 **30.34%**，后 16 层承载 **69.66%**。在这个对照中，缓存变化的总能量不能给出哪部分对整题有益的排序。这里的程序效果限定在声明已经给出的入口。[固定切分](prefill_cache/protocol.json) · [开发分解](prefill_cache/development.json) · [独立分解](prefill_cache/independent.json)

## 从原请求自由生成时，解开发言和完成程序是两个步骤

去掉围栏和声明种子后，在 24 道开发／独立程序中，融合父件原措辞有 **13** 道第一个动作就是 EOS。Math3.1 对应 **10** 道。直接改写首句后，两者的立即 EOS 都降到 **0/24**。然而，两者在这 24 道题的首个生成词元都转为表示英文限制语开头的同一词元。解除停止并未自动进入写代码的轨迹。

| 自由生成时的首句 | 融合开发 / 12 | 融合独立 / 12 | Math3.1 开发 / 12 | Math3.1 独立 / 12 |
| --- | ---: | ---: | ---: | ---: |
| 原句 | 0 | 1 | 0 | 2 |
| 仅替换 run 为 execute | 0 | 0 | 0 | 2 |
| 仅替换 run 为 inspect | 1 | 1 | 0 | 1 |
| 直接要求实现 | 1 | 2 | 0 | 0 |
| 等长的另一种直接请求 | 0 | 2 | 0 | 1 |

两种单词改动各只替换一个原生词元，两种直接请求也保持同长度。表为执行通过，其中原句与直接请求的融合独立通过均自然结束。共用切分表重新核对了各组题号、输出摘要、首次生成偏离位置与严格得失。[空输出与真实原始记录](unseeded/protocol.json) · [同题汇总](comparison.json)

## 前半层和首句位置的交集

交叉切分后，只替换**前 16 层的首句位置**，开发和独立程序分别为 **6/12、8/12**，其中 **4/12、6/12** 也自然结束。只替换后 16 层的同样首句位置，结果分别为 **1/12、5/12**。在独立题上，前半层首句只占全部发生变化的缓存值的 **9.45%**、位移平方能量的 **23.11%**；后半层首句占能量的 **47.11%**，执行结果低于原模型。这组对照给了后续权重映射一个具体定位，即优先拟合前半层真正影响代码续写的提示处理，而不是整段近似残差。[层与位置交集协议](prefill_cache/layer_by_position/protocol.json) · [独立结果](prefill_cache/layer_by_position/independent.json)

撤掉所有输出种子后，预填先计算直到倒数第二个提示词元，接着用同一个单词元图计算最后一个真实输入词元，首个输出由模型自行选取。完整缓存交换仍逐词复现该执行路径上的改写组。只处理首句缓存的开发执行 **0→1/12**、独立 **1→2/12**，独立严格成功保持 **1/12**。拆分计算本身可以改变 BF16 轨迹，完整预填的原请求与拆分路径在开发和独立组分别只有 **7/12、8/12** 条输出逐词相同。该结论采用同拆分方式内对照。[无种子干预协议](prefill_cache/unseeded_cache/protocol.json) · [开发结果](prefill_cache/unseeded_cache/development.json) · [独立结果](prefill_cache/unseeded_cache/independent.json)

## 同一空白边界下的物理权重对照

复用先前已导出的同参融合实物，输出头只写回开场词元的一行。四份模型的两种完整程序提示末尾统一加一个空格和两个换行。这段空白是一个原生词元，原提示的每个 ID 保持不变。没有供体前缀、缓存交换或推理路由。

| 实物 | 已见原句 / 12 | 已见直接实现 / 12 | 独立原句 / 12 | 独立直接实现 / 12 |
| --- | ---: | ---: | ---: | ---: |
| 完整 Math3.1 | 4 | 1 | 4 | 2 |
| 完整 Code3.1 | 2 | 1 | 2 | 2 |
| 融合父件 | 1 | 0 | 2 | 2 |
| 单行写回的融合实物 | 1 | 7 | 5 | 8 |

单行写回版的 13 个独立执行通过全部自然结束。开发原句下，完整 Math3.1 的 4 道通过仍多于写回版的 1 道。实体参数量为 **7,298,011,136**；之前的写回用过少量开发状态，空白边界不拟合权重。这个结果说明，同样的物理读出改动与提示末尾的原生表示有明显交互。[固定分隔符与模型指纹](unseeded/answer_boundary/protocol.json) · [独立原句结果](unseeded/answer_boundary/fusion_unrestricted_independent_original_break.json) · [独立直接请求结果](unseeded/answer_boundary/fusion_unrestricted_independent_direct_break.json) · [两措辞配对统计](comparison.json)


### 为什么一行权重在加分隔符后才生效

在逐题相同的原生 BF16 预填中，只替换实物的目标读出行，其他词元的 logits 全部逐位相同。独立原句上，围栏词元在融合父件中原本比最佳竞争词元低 **6.50 logit**（中位数）。加空白后，原差距收窄到 **0.91 logit**。写回行在两种输入下分别抬分 **5.58、4.66 logit**，抬分实际变小；基础竞争格局的变化已足以让这次写回翻转首选。另一措辞的原差距从 **7.49 到 3.53 logit**，写回抬分从 **5.39 到 4.56 logit**。不加空白的两个独立组 **0/24** 首选围栏；加空白后写回版 **24/24** 首选围栏，最终有 13 个完整程序自然执行通过。这区分了首词竞争和后续程序能力。[同一物理行的原生全词表对照](unseeded/answer_boundary/opening_margin.json)

### 公共程序与数学配对

把相同规范应用于冻结的 36 道 HumanEval 公共补集。用两种措辞重新生成完整程序，前缀补全和两种数学格式引用完全相同实物的已验证档案。完整程序列采用执行通过且自然结束，签名列采用原执行评分。所有候选使用同一批公用题和两个固定模板。

| 实物 | 数学两格式严格 / 64 | 公共签名 / 36 | 原句完整程序且 EOS / 36 | 直接实现完整程序且 EOS / 36 | 两域等权 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 完整 Math3.1 | 53 | 14 | 1 | 4 | 50.20% |
| 完整 Code3.1 | 38 | 13 | 2 | 1 | 37.09% |
| 原融合 | 41 | 13 | 1 | 2 | 39.44% |
| 同参单行写回 | 41 | 13 | 19 | 14 | 53.33% |

写回版的两个完整程序格式分别实际通过 **19/36 和 14/36**，均自然结束。与每次重采样重选的最强教师相比，两域等权差为 **+3.13［−3.70，+10.07］个百分点**；若完整程序仅要求执行通过，差为 **+2.20［−4.54，+9.06］个百分点**。数学严格通过仍少 **12/64**，两域等权的区间都包含零。独立作者组仅针对程序，按两个提示同题配对时，执行增益为 **+29.17［+8.33，+45.83］个百分点**。公共补集的同题资料曾用于此前评测，本轮的新输入是冻结的两种请求，结果没有用于修改实物。[公共锁定](unseeded/answer_boundary/official_pair/protocol.json) · [公共配对与逐题值](unseeded/answer_boundary/official_pair/comparison.json) · [独立程序配对](comparison.json)

### 把同一行差分移到完整 Math3.1

冻结 Math3.1 的原始权重，把融合单行实体相对融合父件的物理行差分按系数 1 加到 Math3.1 的对应行，再以 BF16 保存。无新增拟合数据，也无需推理时参与计算的教师。原差分的直接构造账目为九道开发函数的四个正向措辞，共 **4,286** 个提示词元，**3,434** 个保护提示词元，以及 **1,536** 个用于保护投影的正文词元。这三个数统计输入规模，各候选的重复前向和上游融合构造另外记录。 [来源参数与保护回执](../../../../../fusion.json)另导出相同平方位移的反向对照。正反都只改目标行各 4,075 个 BF16 值，实际平方位移相差 **0.0201%**。

| 实物 | 数学两格式严格 / 64 | 公共签名 / 36 | 原句完整程序且 EOS / 36 | 直接实现完整程序且 EOS / 36 | 两域等权 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原 Math3.1 | 53 | 14 | 1 | 4 | 50.20% |
| 原 Code3.1 | 38 | 13 | 2 | 1 | 37.09% |
| Math3.1 正向移植 | 53 | 14 | 10 | 16 | 59.92% |
| Math3.1 等剂量反向 | 53 | 14 | 2 | 4 | 50.67% |

正反两份实物各在 **64/64** 条数学提示和 **36/36** 道签名补全上逐词元、逐停止原因复现原 Math3.1。要求完整程序自然结束时，正向相对最强教师为 **+9.72［+5.56，+13.89］个百分点**，相对等能量反向为 **+9.26［+5.09，+13.89］**。只要求执行通过，正向相对最强教师为 **+8.80［+4.63，+12.96］**。另外 12 道独立编写函数的双措辞执行从原 Math3.1 的 **6/24** 到 **12/24**，反向为 **7/24**。相同模型在已见开发组反而从 **5/24 到 3/24**，开场行为的一致性没有覆盖整题正确率。公共补集和独立作者组各有不同作用，同一实物的 PIQA、ARC-Easy、HellaSwag 共 **14,256** 道题，等权 **78.000% 对 78.021%**，比公共底座低 **0.021［−0.211，+0.169］个百分点**，三项和等权原门全部通过。 [通用能力及权重分片复核](unseeded/answer_boundary/math_row_transplant/utility_math_forward/README.md)。[权重逐字节审计与独立程序](unseeded/answer_boundary/math_row_transplant/README.md) · [数学冷载明细](unseeded/answer_boundary/math_row_transplant/math_protection/comparison.json) · [两域逐题配对](unseeded/answer_boundary/math_row_transplant/public_comparison.json)


### 可独立加载的实物

正向学生位于当前工作区的 `artifacts/olmo31_math_row_transplant/`。三个 BF16 权重分片与配置、分词器、索引均为目录中的完整普通文件。实际文件总计 **14,605,765,079 字节**，校验与评测用原件一致，原生索引内为 **7,298,011,136** 个参数。推理只加载该目录。独立冷载验证了 **8 条数学和 8 条完整程序**，生成词元、停止原因与评测版逐题一致。 [冷载回执](unseeded/answer_boundary/math_row_transplant/portable_smoke.json) [可移植实物及全部文件 SHA256](unseeded/answer_boundary/math_row_transplant/portable_forward.json)

```bash
.venv/bin/python scripts/export_olmo31_math_row_student.py
.venv/bin/python scripts/verify_portable_olmo31_math_row_student.py --gpu 0
```

### 复跑

各阶段使用已冻结的本地模型、同一个原生 BF16 解码器和受限的普通纯函数执行评分。原生候选的具体文件及分片摘要见各协议和角色回执。

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/audit_olmo31_shared_clause_residual.py development --gpu 0
.venv/bin/python scripts/audit_olmo31_shared_clause_residual.py independent --gpu 0
.venv/bin/python scripts/audit_olmo31_clause_cache_factor.py development independent --gpu 0
.venv/bin/python scripts/audit_olmo31_clause_cache_interaction.py development independent --gpu 0
.venv/bin/python scripts/audit_olmo31_clause_cache_autonomous.py development independent --gpu 0
.venv/bin/python scripts/eval_olmo31_clause_without_seed.py fusion_parent --gpu 0
.venv/bin/python scripts/eval_olmo31_clause_without_seed.py math31 --gpu 0
for role in fusion_parent fusion_unrestricted math31 code31; do
  .venv/bin/python scripts/eval_olmo31_clause_answer_boundary.py "$role" --gpu 0
done
.venv/bin/python scripts/report_olmo31_shared_clause.py
```

公共补集复评沿用四个角色和同样的模型文件。

```bash
for role in fusion_parent fusion_unrestricted math31 code31; do
  .venv/bin/python scripts/eval_olmo31_clause_official_boundary.py "$role" --gpu 0
done
.venv/bin/python scripts/report_olmo31_official_boundary.py
```

首词全词表对照可直接运行 `.venv/bin/python scripts/audit_olmo31_boundary_opening_margin.py --gpu 0`。
