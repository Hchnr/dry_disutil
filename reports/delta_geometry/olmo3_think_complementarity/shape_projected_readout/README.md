# 把批形差异纳入教师写回

原生单请求与组批解码可能在几乎平分的词元上选择不同分支。沿用前一轮的前缀后验教师分布，这次把同一条词元历史逐步写进 B1 与 B8 的原生 Flash KV 缓存。设两种批形下的输出层输入分别为 $h_1,h_8$，共同输入为 $H=(h_1+h_8)/2$，布局差为 $D=h_8-h_1$。对齐目标为老师对数概率减两种学生对数概率的均值。

对照直接用 $H$ 做加权岭回归。硬投影版本先从 $H$ 去掉 $D$ 的拟合行空间，再解相同目标。这样在实数浮点求解中，写回 $\Delta W$ 满足 $D\Delta W^{\mathsf T}\approx0$。两臂随后按物理 BF16 剂量匹配，再独立保存为标准单模型输出头。这里约束的是**编辑增量**的批形响应，原模型已经存在的分数差依然进入真实原生生成。[原生录制冻结](protocol.json) · [匹配拟合规则](fit_protocol.json)

## 数据与数值核验

沿用前缀后验研究的 12 道拟合题、8 道监控题及 60 条已归档的真实路径。每种布局保留同样的 1,102 个拟合位置与 611 个监控位置。拟合侧 B1 与 B8 分别执行 8,579 和 12,024 个带实际填充的学生模型输入位置，独立监控侧分别执行 4,719 和 6,232 个位置。这次构造未新增老师采样或反向传播，原老师概率磁带的成本另见前一轮。两批形对捕获的原生输出头分别进行了 120 次和 20 次同布局全词表 BF16 复算，逐位相同。[B1 录制回执](native_b1.json) · [B8 录制回执](native_b8.json) · [原来的老师概率磁带](../prefix_posterior_transfer/README.md)

36 条拟合路径给出 990 条非零差异方向，出自宽度 4,096 的状态空间。两份 72.98 亿参数实体均只改动原生读出权重，实际 BF16 平方剂量均为 0.653913，约为原输出头范数的 0.20%。拟合状态上，投影版的未舍入布局响应差 RMS 为 $4.18\times10^{-18}$，落盘后为 $3.65\times10^{-5}$。对应的等剂量对照为 $1.62\times10^{-4}$。[独立物理回读](construction.json)

## 为什么完整投影难复用

| 独立监控领域 | 拟合子空间覆盖的布局差能量 | 同时覆盖的普通输入能量 | 对照到硬投影的物理响应差 RMS | 信号与差异之比 |
| --- | ---: | ---: | ---: | ---: |
| 数学 | 35.89% | 51.03% | 0.0001473 → 0.0001307 | 79.58 → 71.03 |
| 程序 | 36.56% | 53.54% | 0.0001823 → 0.0001600 | 83.72 → 72.17 |

同样维数的各向同性参照只有 24.17%。拟合子空间确实捕获一部分新布局差，也覆盖更多普通输入能量。留出监控回答的是物理编辑差在相同已知历史上的数值，各模型随后从原提示自由生成。[真实留出子空间](held_subspace_geometry.json) · [BF16 实物响应](physical_shape_response.json)

在查看下面的完整生成分数前冻结了软约束对照。它用拟合差异协方差连续收缩写回方向，系数由保留 **90%** 的普通输入能量决定，BF16 剂量与前两臂相同。独立监控上的编辑差 RMS 在数学和程序分别为 **0.0001454、0.0001795**，接近无约束对照。批形还会改变原模型的得分，推理算子的归约顺序需要单独固定，才能检验整模对批形的逐位不变性。[软约束冻结与实物](regularized/construction.json) · [固定算子归约顺序的实现研究](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)

## 新面板完整生成

冻结 **36 道 GSM8K 算术与 20 道 HumanEval 函数**，按固定题号取子集，两组均与拟合和监控题脱离。严格算术要求明确答案正确并自然结束。程序要求通过原题断言并自然结束。B4、B8 各从相同题面完整生成，“两批均通过”按逐题交集计。完整教师比较使用同参数学供体和 Think 真实端点，区间每次抽样重选较强者。[冻结口径](cold/protocol.json) · [成对结果](cold/paired_results.json)

| 真实生成 | 原权重插值（数学、程序） | 同剂量无约束写回 | 同剂量硬投影 | 同剂量软约束 |
| --- | ---: | ---: | ---: | ---: |
| B4 | 12/36、13/20 | 10/36、13/20 | 11/36、13/20 | 10/36、13/20 |
| B8 | 13/36、13/20 | 11/36、13/20 | 12/36、13/20 | 11/36、13/20 |
| 两批均通过 | 11/36、13/20 | 10/36、13/20 | 9/36、13/20 | 10/36、13/20 |

硬投影较原插值的两批交集等权差为 **−2.78 个百分点，95% 配对区间［−6.94，0.00］**，较无约束写回为 **−1.39［−4.17，0.00］**。数学的 B4/B8 通过结果不一致由原插值的 **3/36** 增至硬投影的 **5/36**。硬投影 B8 相对两位实际教师中较强者的等权差为 **+7.22［−6.11，+20.00］** 个百分点。旧后验写回在同面板 B8 为 **12/36、13/20**，与硬投影点成绩相同。固定历史的数值改良没有复现在完整生成中。

软约束与同剂量无约束写回在 B4 和 B8 的严格通过题号逐一相同。两批次交集较原插值为 **−1.39［−4.17，0.00］** 个百分点。保留更多普通方向能恢复无约束臂的点成绩。[探索臂成对结果](regularized/cold_paired_results.json)

统一固定物理形状再次生成同一 56 题后，原插值、无约束、硬投影均通过 **13/20** 道程序，算术为 **14/36、11/36、12/36**。硬投影相对原插值的等权差 **−2.78［−8.33，+2.78］** 个百分点，未观察到原生批形控制后出现的整题收益。[固定物理形状的五臂复评](fixed_shape_reassessment/README.md)

## 复跑

以下入口使用冻结文件指定的前缀概率磁带、原教师和缓存在本机的公开题库。从仓库根目录执行。先核验双方同历史的原生磁带，再构造实体并冷加载。

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/olmo3_shape_projected_readout.py --batch 1 --gpu 0
.venv/bin/python scripts/olmo3_shape_projected_readout.py --batch 8 --gpu 0
.venv/bin/python scripts/fit_olmo3_shape_projected_readout.py fit --gpu 0
.venv/bin/python scripts/fit_olmo3_shape_projected_readout.py audit --gpu 0
.venv/bin/python scripts/audit_olmo3_layout_subspace.py
for role in mixed paired projected
do
  for batch in 4 8
  do
    .venv/bin/python scripts/eval_olmo3_shape_projected_readout.py run --role "$role" --batch "$batch" --gpu 0
  done
done
for role in anchor think posterior
do
  .venv/bin/python scripts/eval_olmo3_shape_projected_readout.py run --role "$role" --batch 8 --gpu 0
done
.venv/bin/python scripts/eval_olmo3_shape_projected_readout.py summarize
.venv/bin/python scripts/olmo3_layout_regularized_readout.py --gpu 0
for batch in 4 8
do
  .venv/bin/python scripts/eval_olmo3_layout_regularized_readout.py --batch "$batch" --gpu 0
done
.venv/bin/python scripts/report_olmo3_layout_regularized_readout.py
~~~
