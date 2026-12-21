# 用教师的旋转交叉项定向等参融合

从已经验证的 Code 3.1 / Math 3.1 固定融合出发，保留全部注意力投影、前馈投影、词表及 RMS 分母。只在原方案已经激活的低频 RoPE 平面上校准一部分倒数增益的方向。定向和反向控制均为原生 **7,298,011,136** 个 BF16 参数。本次构造读取模型权重、配置与旧支持掩码，使用 **0 个校准词元、0 次样本前向、0 次反向**。旧支持掩码与固定融合继承先前研究，构造零样本的范围仅指本次映射。[固定设计](protocol.json) · [固定融合的来源和构造成本](../README.md)

## 权重给出的方向

一个 RoPE 平面的两条有效 Q 行记作 (a_0,a_1)，两条有效 K 行记作 (b_0,b_1)。有效行是原投影行乘同坐标 RMS 增益。相同相对位置对应的核含有 (a_0b_0^\top+a_1b_1^\top)。随正弦变化的两项用 (S=a_0b_1^\top-a_1b_0^\top) 表示，符号由相对位置的定义决定，两位教师使用同一约定。

若在这一平面上用 ((e^s,e^{-s})) 缩放 Q 的两个增益，在 K 上用互逆缩放，两个对角项在实数运算中逐项相同。交叉项变化可写成

$$
S(s)-S(0)=\sinh(2s)\left(a_0b_1^\top+a_1b_0^\top\right)
           +\left(\cosh(2s)-1\right)S(0).
$$

同一幅度下，反向 (s) 只翻转奇函数项。对这部分用 Math 与 Code 的真实 (S) 差进行投影，方向由投影的符号确定。归一后的绝对投影为排序依据，每层只选原激活平面中最强的四分之一，向上取整，保留其他坐标的固定融合参数。所有积都从行向量的内积合成，无需构造 (4096\times4096) 交叉矩阵。用 11 组小矩阵显式构造外积核，复核了收缩公式的符号及范数归一。[逐层与逐平面投影](planes.json) · [映射实现](../../../../../../scripts/olmo31_teacher_skew_reciprocal.py)

## 实际 BF16 实体

原方案 **1,051** 个激活平面中，选中 **275** 个。原符号与 Math 方向一致的有 **116/275**，其余 **159** 个改为另一方向。所选平面的归一绝对投影中位数 **0.00401**，最大 **0.19297**。定向与反向对照相对完整 Code 的实际 Q/K 增益平方位移为 **143.09711** 和 **143.09527**，全网相差 **0.00128%**。反向臂在选中的平面共享幅度系数 **1.01172**。这个配平针对全网总剂量，最大的逐层相对差为 **13.64%**，因此对照仍允许一部分层间剂量差异。[落盘前的精确 BF16 剂量](planes.json)

两份实体各逐张量重载核验 **355** 张张量。相对固定融合，定向的原生 gain 值有 **636** 个变化，反向有 **699** 个变化。原配置与分词器逐字节来自同一个固定融合检查点。首次导出已到逐张量核对，随后发现源摘要缺少写回执需要的配置和分词器字段。恢复只从已锁定源回执读取这两个摘要，权重映射、剂量和源检查点都沿用原锁。[定向回执](teacher_skew.json) · [反向回执](reverse_skew.json) · [回执恢复锁](export_sidecar_recovery.json)

## 独立评测协议

冻结 **128** 道项目此前未用的 GSM8K 作者题，分别取 64 道有三步和 64 道至少有四步经复算的作者答案。程序首先按既有 APPS 作者训练筛选规则申请 96 道新题，历史排重后仅剩 13 道。另核对发布方的 1,000 道 introductory 测试题，其中只有 10 道含可调用函数入口，缺少同协议所需的覆盖。最终从 MBPP 作者数据中冻结项目未用的 **96** 道纯函数题，其中官方测试 49 道、验证 18 道、训练 29 道。所有 **289** 条入选断言均由对应作者参考实现通过。题号、题面和模板均作历史排除，源教师预训练的公开题覆盖未知。[固定联合协议](independent/evaluation_protocol.json) · [数学去重和题目（公开摘要）](independent/math/protocol.public.json) · [程序来源与冻结断言（公开摘要）](independent/code/protocol.public.json) · [APPS 发布方测试快照](https://huggingface.co/datasets/codeparrot/apps/blob/cb34737fdeb05ab0db1c6cc390e505e3c002cce1/introductory/apps-test.parquet) · [MBPP 作者划分](https://github.com/google-research/google-research/blob/master/mbpp/README.md)

两项各有五个固定物理模型。数学要求最终数值正确且真实 EOS，程序沿用同一隔离执行判分。固定融合在数学首题的截短校验输入上出现 **0.0625 logit** 的近并列，通过在已经冻结的非评分输入上核对原生缓存后复跑。进入评分的 128 个提示、预算、EOS 与 BF16 Flash 路径完全相同。[数学检查点锁](independent/math/checkpoints.json) · [程序检查点锁](independent/code/checkpoints.json) · [非评分近并列复核](independent/fixed_masked_native_recovery.json)

| 实体 | 正确且自然结束的数学 / 128 | 程序执行通过 / 96 | 两域等权 |
| --- | ---: | ---: | ---: |
| Code 3.1 | 105 | 42 | 62.89% |
| Math 3.1 | 96 | 43 | 59.90% |
| 原固定融合 | 111 | 41 | 64.71% |
| 等全网剂量反向 | 111 | 42 | 65.23% |
| 教师方向 | **116** | **42** | **67.19%** |

相对每次重采样中最强的完整源教师，教师方向的两域等权提升 **4.30 个百分点［+0.78, +7.55］**。相对原固定融合提升 **2.47［+0.78, +4.56］**。相对反向臂提升 **1.95［−0.39, +4.43］**，区间仍跨零。数学只看最终数值为 **117/128**，其中 116 道真实 EOS。定向与反向程序同过 42 道，两个集合各有一个独有通过。达到原全量的进入条件，随后锁定相同物理权重进行原 1,319 道 GSM8K、164 道 HumanEval 和 14,256 道通用检查。[逐题配对汇总](independent/scores.json) · [原全量协议（公开摘要）](formal/protocol.public.json)

相对固定融合的数学变化为 **5 得 0 失**。三题在固定融合的正文中已得到正确值，随后触顶。另外两题由新实体补完计算，其中一题和反向臂的输出逐词相同。两道题在分岔之前就共享了计算正确的前缀。全部 **128 道数学及 96 道程序**中，定向相对固定和反向的首词元逐题一致。[逐题共同前缀、格式与执行得失](independent/trajectory_audit/README.md)

同一份定向权重已经完成 **14,256** 道原通用多选。PIQA、ARC-Easy、HellaSwag 的准确率分别为 **78.56%、80.98%、74.64%**。相对原公共底座，三项等权改变 **+0.038 个百分点［−0.144, +0.219］**，通用门全部通过。逐题判断使用原锁定的各任务输入。[原通用逐项裁决](formal/common/decision.json)

同一权重在已有冻结的 **93 道 MATH-500 标量题、101 道 LBPP Python** 上做域外复评。定向为 **76/93** 道显式正确且真实结束、**14/101** 道执行通过，原固定融合为 **73/93、14/101**，反向为 **71/93、13/101**。两域等权对每次重采样的最强完整源教师为 **+3.10 个百分点［−2.69, +6.45］**，相对固定融合 **+1.61［−2.11, +5.38］**，相对反向 **+3.18［−1.08, +7.48］**。三个比较的点估计同向，区间均跨零。[五臂域外配对与逐题得失](external_domains/scores.json)

## 原项目全量结果

相同两份物理权重在原 **1,319 道 GSM8K** 与 **164 道 HumanEval** 完成原生全量评测。使用原有 512/384 词元预算、原提示和原生队列，每臂覆盖全部 1,483 个题号。另起只读审计重新解析数学和执行五臂的 820 份程序，逐题结果与归档一致。[原全量协议与实际结果](formal/scores.json)

| 实体 | GSM8K 原数字 / 1,319 | 正确且真实 EOS / 1,319 | HumanEval 执行 / 164 |
| --- | ---: | ---: | ---: |
| Code 3.1 | 849 | 726 | 77 |
| Math 3.1 | 695 | 529 | 67 |
| 固定融合 | **900** | **751** | **79** |
| 反向 | 880 | 738 | **79** |
| 教师方向 | 879 | 732 | 78 |

原数字和代码执行等权，定向相对最强完整源教师为 **+1.44 个百分点［−0.54, +3.49］**，相对固定融合为 **−1.10［−2.58, +0.27］**，相对反向为 **−0.34［−1.56, +0.76］**。改用正确且真实 EOS 后，相对最强教师为 **+0.53［−1.37, +2.47］**。两种口径均未达到要求优势下界为正的全量门槛，定向候选继续作为独立评测通过的探索实体。

在**同一批 128 道**新数学题上，对实际 1,024 词元的原生续写做事后预算截取。到 **512** 词元时，定向与固定融合分别有 **77 和 79** 道已经正确结束。到 **768** 时均为 **108** 道。到 **1,024** 时才拉开到 **116 对 111**。因此独立题上的净收益出现在长预算末段。该比较保留原生续写，未用短预算重新调度批次；它说明时限对结论的影响，原全量所用的 512 词元门槛仍单独判断。[两个测试集的逐预算计数](formal/budget_transfer.json)

同一全量任务上，定向相对已归档固定配方 Task Arithmetic、TIES 和本地 10 条轨迹 TF-OPD 的原专项等权差分别为 **+13.46、+6.18、+5.69 个百分点**，所有对应区间下界均为正。历史方法参照沿用此前冻结的配方和权重，各自构造预算仍独立记录。[同题方法比较](formal/method_reference_scores.json)

事后把四个独立任务等权合并，相对最强完整源教师为 **+3.76 个百分点［+0.70, +6.24］**，相对原固定融合 **+2.04［−0.04, +4.23］**，相对原全网剂量反向臂 **+2.57［+0.07, +5.12］**。两份原协议的判断继续分开使用。[四任务描述性配对](combined_holdouts.json)

另做一个只收紧剂量配平的反向实物，275 个平面的反向符号和支持均保留。按每层的实际 BF16 位移配平后，最大层差从 **13.64%** 降至 **0.01532%**。它在同一批 128/96 道题上为 **110 道数学正确且 EOS、41 道程序通过**，定向为 **116、42**。两域配对差 **+2.86 个百分点［+0.91, +5.21］**。这是既有独立题池上的补充控制，支持观察到的收益不只来自每层 Q/K 合计剂量。第 26 层的 Q、K 单侧剂量仍各差约 **3.99% 和 4.43%**。[逐层配平、实际权重和原生复验](sensitivity_control/README.md)

## 教师方向与教师最佳幅度

在相同 275 个平面上计算一个独立权重诊断，保留 Code 的投影行，直接求到 Math 旋转交叉核的最小 Frobenius 误差。令 (x=e^{2s})。把核写成 (xP-x^{-1}Q)，展开后只需求界内的一个四次驻点方程，再和零及两端点比较。最优 (|s|) 的中位数 **0.00200**，原固定幅度中位数 **0.17329**。逐平面比值中位数 **1.16%**。最优修正写成 BF16 后，有 **147/275** 个平面四个 gain 值都不动。[逐平面计算与实数/BF16分量](teacher_scale_audit.json)

以原 Code 到 Math 的选定平面交叉核误差为 1，实数最优为 **0.9902**，独立 BF16 最近舍入后约为 **1.0000**。实际定向和反向实体分别约为 **3,199 倍**和 **2,928 倍**。这两个量是以单层投影测得的权重空间误差，以原本很小的教师权重差为分母。实际定向是沿教师相关方向施加明显更大的扰动，当前独立成绩无法用更小的教师核拟合误差解释。[误差口径与零输入复算](teacher_scale_audit.json)

交叉项定向信号的原量纲平方和高度集中。选中的 275 个平面按绝对信号排序，前 **5** 个贡献 **75.41%**，前 **16** 个贡献 **97.71%**。将两个教师的原投影行与 RMS 增益做两因素交叉，平均两种替换顺序的边际贡献，前 16 个平面都由投影差主导。按平面等权，投影贡献与完整信号同向 **235/275**，其中增益的绝对贡献在 **108/275** 个平面更大。量纲的集中与平面内的主导因素是两件可分开测量的事。[四种因子组合和逐平面归因](teacher_factor_audit.json)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -m scripts.olmo31_teacher_skew_reciprocal freeze
.venv/bin/python -m scripts.olmo31_teacher_skew_reciprocal construct
.venv/bin/python -m scripts.recover_olmo31_teacher_skew_export
.venv/bin/python -m scripts.audit_olmo31_teacher_skew_scale
.venv/bin/python -m scripts.eval_olmo31_teacher_skew_independent freeze
.venv/bin/python -m scripts.eval_olmo31_teacher_skew_independent register
for role in code31 math31 fixed_masked teacher_skew reverse_skew; do
  .venv/bin/python -m scripts.eval_olmo31_teacher_skew_independent code "$role" 0
  if [ "$role" = fixed_masked ]; then
    .venv/bin/python -m scripts.recover_olmo31_teacher_skew_math_preflight 0
  else
    .venv/bin/python -m scripts.eval_olmo31_teacher_skew_independent math "$role" 0
  fi
done
.venv/bin/python -m scripts.eval_olmo31_teacher_skew_independent report
.venv/bin/python -m scripts.eval_olmo31_teacher_skew_formal freeze
.venv/bin/python -m scripts.report_olmo31_teacher_skew_literature_controls freeze
.venv/bin/python -m scripts.eval_olmo31_teacher_skew_formal run teacher_skew --device 0
.venv/bin/python -m scripts.eval_olmo31_teacher_skew_formal run reverse_skew --device 0
.venv/bin/python -m scripts.eval_olmo31_teacher_skew_formal common_run --device 0
.venv/bin/python -m scripts.eval_olmo31_teacher_skew_formal report
.venv/bin/python -m scripts.eval_olmo31_teacher_skew_formal common_report
.venv/bin/python -m scripts.report_olmo31_teacher_skew_literature_controls report
```

独立冻结通过保存的 APPS 发布方快照复核可调用题目不足。若该文件未在原试验路径缓存，使用协议记录的固定 `cb34737` 快照恢复它，冻结时会核对发布方所列的文件 SHA。MBPP 与原项目题库沿用仓库已存的作者快照。
