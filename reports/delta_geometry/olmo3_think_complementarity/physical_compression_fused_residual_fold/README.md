# 同参数补偿紧凑融合的层响应

从已有两套数学、程序题配对评测的 OLMo 3 7B KL 压缩融合体起步。它保留 **6,933,386,752** 个 BF16 参数，较固定融合母体实减 **4.99622%**。本轮使用母体截取权重之前的各层响应作为目标，把选中的残差实际折叠进紧凑模型现有矩阵。推理继承原紧凑形状和加载入口。[原压缩实物](../physical_compression_transfer_readout_budget/kl_budget.json) · [前两套配对评测](../physical_compression_transfer_kl_replication/README.md) · [冻结协议（公开摘要）](protocol.public.json)

## 同一隐藏输入上的残差

注意力比较两边在同一个学生残差流、同一原生掩码和同一分层 RoPE 上的输出。以紧凑 O 投影的输入预测完整母体与紧凑输出的差。FFN 先逐值核验紧凑 gate、up、down 都是完整母体的固定列或行切片。用学生真实 MLP 输入执行此前删除的 SwiGLU 通道，以它们的下投影响应作为目标，由保留的通道预测。两个分支分别写入 O 和 down，实际部署时仍用原来的矩阵形状。

拟合重用六条旧轨迹的 **2,906** 词元，两条旧检查轨迹 **1,840** 词元。每条约 63 个读出位置。按文档均衡后求有岭项的秩 24 最小二乘，先在对偶 Gram 谱上求输出方向，再回算输入系数。目标权重位移预舍入上限为原矩阵 L2 范数的 **1.5%**，重载前直接舍入到 BF16。验证时用真实后置 RMSNorm 计算输出误差。反向对照在同一组真实状态上使用等名义位移，两个方向的实际舍入范数均留档。合成全秩与秩 3 的原始域求解复算通过。[构造、公式和运行入口](../../../../scripts/olmo3_fold_fused_compression_residual.py) · [逐层 BF16 响应](source_response.json)

## 来源检查和实际物化

事前规则要求两条来源检查轨迹的后置 RMS 响应误差均下降，注意力至多保留八个符合条件的 O 投影，FFN 保留所有通过的下投影。冻结后共保留四个 O、十五个 down。下表对各通过矩阵的相对变化取均值。通过层由这些来源检查选择，因此表中均值反映来源选择效果。

| 分支 | 数学误差相对下降 | 程序误差相对下降 | 反向数学误差变化 | 反向程序误差变化 |
| --- | ---: | ---: | ---: | ---: |
| 注意力 O | 5.84% | 14.63% | +28.58% | +39.64% |
| FFN down | 2.53% | 11.06% | +15.16% | +31.30% |

注意力和 FFN 的实际 BF16 权重相对位移中位数分别为 **0.446%、0.789%**。只对通过的十九个矩阵作物理写回，落盘后逐张量回读。输入词表、输出头、分层 RoPE、保留通道和参数数目保持原物理包。八条重复使用的轨迹各执行一次紧凑模型前向，另调用完整母体的隔离注意力或缺失 FFN 子模块，无训练步。[实际模型回执](candidate.json)

独立回读查到 **338** 个张量逐位相同，十九个被写回矩阵共有 **529,810,513** 个 BF16 坐标发生变化。每张矩阵分别按原幅值取最大的 1% 坐标，四个 O 投影中这些坐标承担更新平方能量的中位数为 **19.94%**，十五个 FFN down 为 **1.15%**。按更新本身的幅值取最大 1% 时，两者对应 **72.36%** 和 **15.86%**。注意力修复的变化集中于少数坐标，FFN 补偿铺得更广。两者实际 safetensors 字节数都继承父包的 **13,866,985,648** 字节。[物理几何审计](physical_weight_geometry.json)

## 原生评测入口

复用此前冻结的 64 道公开 MATH 和 36 道闭合程序。输入逐 ID 匹配，走同一 BF16 原生 Decoder、分层 RoPE 和贪心。真实 EOS 且精确数值声明或全部程序断言通过才记严格成功。GPU4 的新实物与原来在 GPU4 的紧凑权重原始收据配对，另在 GPU7 冷跑原紧凑权重，以检查跨卡的同权差异。[独立题册及执行入口](../physical_compression_transfer_kl_budget_fresh_holdout/README.md) · [两端独立配对代码](../../../../scripts/report_olmo3_fused_residual_fold.py)

程序基线在 GPU4 和 GPU7 的 **36/36** 条完整词元及停因一致，两者都通过同一组 **14/36**。GPU4 的新实体自然结束全部 36 题，严格通过 **13/36**，零增一失，**27/36** 条完整词元及停因复现原模型。唯一严格失分是骑士跳转掩码函数。第一次分歧在第 70 个零起生成位置，当时只改变了方向枚举次序。函数后部却把指定起点是否一步可达改成是否存在任意已访问前驱。首处分歧与最终语义差异发生在不同代码段。[新实体执行回执](residual_fold_card4_code_completion.json) · [另一卡的同权复跑](compact_parent_card7_code_completion.json)

64 道数学的原紧凑权重也跨卡逐词及逐停因复现。GPU4 同卡配对中，新实体使数学严格通过 **20/64→22/64**，五增三失，原始数值正确 **21/64→24/64**。三道先前触顶且未明确声明值的题改为自然结束且正确，两道先前自然结束且正确的题变成触顶且无最终值。严格两域等权变化为 **+0.174 个百分点［−5.122，+4.861］**。这个区间仍覆盖净得分下降和提高。与已有完整融合母体收据对照，点差为 **−0.608［−7.292，+5.903］**。实物保留 4.99622% 减参，等权收益未确认。[两域与完整收据](paired_fold4_vs_compact4.json) · [相同权重跨卡复跑](paired_compact7_vs_compact4.json) · [完整融合跨卡参考](paired_fold4_vs_dense7.json)

## 顺序折叠与整模型检查

另外重跑一遍来源文本，把符合上述规则的局部响应立即写入当前权重，在原生前向中传到之后的层。每个模块只在原选中的十九处尝试，重新使用同一批来源位置，最终保留十八处。在两条旧检查历史各 62 个位置上实际评分全词表教师 KL。数学为 **0.001934→0.001840**，程序为 **0.003784→0.003515**。并行写回对应 **0.002039、0.003583**。顺序方案达到事前定义的来源门槛，门槛要求两域均改善且两域平均 KL 小于并行写回。两种折叠对这两个检查历史上的正确下一词元首选计数相同。用另一份不重叠的 48 数学、28 程序固定题册检查顺序实体。[序贯协议（公开摘要）](sequential_source/protocol.public.json) · [源检查真实 logits](sequential_source/source_last_logits.json) · [18 矩阵实际候选](sequential_source/candidate.json)

第二套程序题中，GPU4 的原紧凑体和 GPU7 的顺序实体均严格通过同一组 **7/28**，均 **28/28** 自然结束，**17/28** 条完整词元和结束状态一致。[原紧凑体复跑](sequential_source/original_card4_code_completion.json) · [顺序实体冷重载](sequential_source/candidate_card7_code_completion.json)

第二套数学中，两臂严格成绩均 **16/48**，自然 EOS 均 **19/48**，严格通过逐题四增四失。对照与顺序实体的原始数值正确分别为 **18/48、16/48**。两域严格等权差为 **0.00 个百分点［−6.25，+6.25］**。候选与新对照分别在两张 H100 上冷跑，原紧凑同权在另一套完整 100 题上的跨卡复现实验证明两卡可重现该题组的序列。来源整模型 KL 的下降没有转化为本题册可确认的净增益。[数学及代码原生逐题配对](sequential_source/paired.json)

落盘后重新作 BF16 差，顺序与并行写回在共有的三个 O 投影上更新方向余弦中位数为 **0.7711**，在十五个 FFN down 上为 **0.9919**。两类的顺序对并行位移范数比中位数分别为 **1.00008、0.99963**。同样的幅度约束和来源轨迹下，后续层读到已修改的状态时，注意力写回的方向变化明显更大。顺序实物十八个张量共改 **524,004,921** 个 BF16 坐标，另外 **339** 个张量完全一致。[同剂量级别方向比较](sequential_source/delta_alignment.json) · [顺序实体回读](sequential_source/physical_weight_geometry.json)

```bash
export HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts:.
.venv/bin/python -m scripts.olmo3_fold_fused_compression_residual build --gpu 4
.venv/bin/python -m scripts.olmo3_fold_fused_compression_residual evaluate --role residual_fold --gpu 4
.venv/bin/python -m scripts.report_olmo3_fused_residual_fold fold4 compact4
```

顺序折叠使用同一已冻结来源，并换用另一批留出题。

```bash
.venv/bin/python -m scripts.olmo3_check_sequential_fused_fold build --gpu 7
.venv/bin/python -m scripts.olmo3_check_sequential_fused_fold evaluate --role original --gpu 4
.venv/bin/python -m scripts.olmo3_check_sequential_fused_fold evaluate --role candidate --gpu 7
.venv/bin/python -m scripts.report_olmo3_fused_residual_fold sequential
```
