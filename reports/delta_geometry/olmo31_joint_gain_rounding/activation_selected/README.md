# 用 768 个无标签词元筛选实际投影重构

全层秩一重构降低了解析的 Q/K 相位误差，真实隐藏输入上的分数误差却上升。本轮只在两个已经固定的 BF16 张量之间选择。对每个相位，要么保留原中点的两条 Q 行、两条 K 行及原增益，要么采用已有的秩一实体中的对应四条行和增益。模型尺寸和全部其余权重维持原样。[原秩一实体与真实激活](../projection_reconstruction/README.md)

## 校准信号与筛选

从 WikiText-2 训练集按固定哈希选 12 段，每段 64 个词元，共 **768** 个不同训练位置。调用原中点做一轮原生前向，记录每层实际 Q/K 投影输入。将两位教师及候选投影输入固定在同一份隐藏状态，不采教师文本，不读取任务标签。对每个注意力头，在固定原中点 RMS 分母时将候选的相位变化分解为可见分数上的增量。每接受一个相位更新，就重新计算其他相位在同一头中的边际影响。一个相位需同时降低两组各六段的误差。最后将该层所有选中相位一起代入，从实际 BF16 投影重新计算 RMS 和分数，两组实测误差均不增加才采用该层。[数据与筛选冻结（公开摘要）](protocol.public.json) · [实物与校准记录](construction.json)

落盘实体保留 **8,274** 个相位更新，两个校准半边的实际可见分数平方误差分别减少 **3.12%、3.00%**。这两个半边共同参与选择。另用事先冻结、未参与校准的 WikiText 验证片段及数学、程序题面复算注意力响应，再用 60 道原任务做完整生成。[零数据候选和校准边界](../projection_reconstruction/README.md)

## 未参与构造的真实响应

| 分组 | 全量秩一重构的注意力分数 MSE 变化 | 768 词元筛选后的变化 | 筛选后对教师平均概率的 KL 变化 |
| --- | ---: | ---: | ---: |
| 数学题面 | +2.067% | +0.150% | −0.045% |
| 程序题面 | +3.128% | +0.246% | +3.030% |
| WikiText 验证 | +4.270% | −0.171% | −0.286% |

三项均相对同一原中点实体，复用同一真实隐藏输入。筛选在 WikiText 验证中得到很小的改善。数学与程序题面上的全量重构带来的分数误差大部分收回。两份投影的实存 Frobenius 相对位移从全量重构的 **0.1206%、0.1235%** 降到 **0.0593%、0.0607%**。选位和位移同时变化，作用需要完整模型对照解读。[独立激活、KL 与实存位移](held_native_response.json)

两份模型完整重载后，在冻结面板均严格通过 **26/40** 道数学和 **1/20** 道程序。两域等权差为 **0.00［−5.00，+5.00］** 个百分点。768 个词元足以抑制大部分真实注意力误差回退，这一改善没有转化为本面板上的严格通过率提升。[物理实体的完整生成比较](results.json)

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/olmo31_activation_selected_rank.py construct --gpu 0
.venv/bin/python scripts/olmo31_activation_selected_rank.py run --gpu 0
.venv/bin/python scripts/olmo31_activation_selected_rank.py stats
.venv/bin/python scripts/audit_olmo31_activation_selected_rank.py --gpu 0
~~~
