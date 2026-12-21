# SmolLM2-360M 共享值子空间与 FFN 等参压缩

在 SmolLM2-360M 上固定 **2.173538%** 实体减参，保留原生 BPE 与完整的 49,152 行共享词表。两种方案均为 **353,956,800** 个独立参数，每层 5 个 KV 头的值宽度均从 64 降到 56，并在每层 FFN 移除 32 个通道。值和下游输出矩阵共省 4,915,200 个参数，FFN 省 2,949,120 个，合计 7,864,320 个。与此前词表混合档的参数量完全一致。[预注册方案](plan.json) · [先前同参分配](../smollm2_joint_vocab_ffn/README.md)

同样的实体形状下，条件值子空间将 WikiText-2 和 C4 的 BPB 相对纯权重子空间降低 **50.610%** 和 **40.705%**。条件档相对原教师仍高 **2.530%** 和 **2.906%**，两个开发集都没有达到 +2% 上界门槛。[开发集配对结果](development/summary.csv)

## 实体、构造与同预算控制

- 每个 KV 组对应 3 个查询头。组内 V 共享同一低维投影，三个查询头的输出列各自吸收对应的逆变换。每层原 Q/K、RoPE 与 softmax 计算保留。给定相同层输入，该构造保留注意力概率，早先各层已改变的隐状态仍可能改变下游注意力概率。所有 64 个 Q/K 张量、逐层 FFN 选择以及原共享嵌入均有逐位核验。[物理审核](physical_audit.json)
- 两档都按三个对应 O 投影的列内积之和建立共享度量 $M$，加 5% 平均特征值的对角正则。用 $M^{1/2} C M^{1/2}$ 的前 56 个特征方向求值投影与输出重建，再逆向平衡两个因子在 BF16 上的量级。静态基准用 $C=VV^\top$。条件档用一次 BF16 前向取得真实 O 输入，将同组实测值输出的未中心化二阶矩汇总。它只复用原 WikiText-2 四个训练前缀，各 512 个词元，未加入新文本或反向传播。两档 FFN 都沿用这一固定训练池下此前封存的通道顺序。静态只指新增值子空间构造的输入。[实际训练位置及构造详情](construction.json)
- 实体 V 行数为 280，O 输入列数为 840。常规生成路径以 64 维键和 56 维值存缓存，只在 SDPA 调用临时把值补零到 64 维以支持原生后端。两个实体实际重载后，32 词元全前向与分步缓存前向的末位 BF16 logits 最大差均为 0，常规生成各完成 2 步。这里实测的是运行时形状和功能，未测量吞吐增益。[运行时与构造收据](construction.json)

条件档在 2,048 个校准位置的层均值输出相对平方误差为 **1.014%**，静态档为 **18.104%**。该量比较原教师注意力输出上的局部值投影，两档的误差使用同一批输入，条件档也在同一批位置拟合。构造采集与因子求解用时 1.115 秒，进程峰值 CUDA 分配约 806 MiB（含模型）。含写盘、重载和缓存检查的实际单次构造共 6.82 秒。[逐层标定误差与耗时](construction.json)

权重度量 $M$ 下，静态权重矩中被截掉的 8 个方向平均只占 **6.177%** 的加权谱质量。实测训练位置上，静态档的整支路局部输出误差最高在第 22 层达到 **32.707%**。加权谱尾与真实支路误差使用不同分母，后者还包含不同查询头之间的交叉项。固定相同度量、秩、FFN 和运行入口后，两档的实际差异支持用上下文来确定共享值方向。它没有证明静态谱尾能校准整模质量。[逐头谱尾及逐层输出误差](construction.json)

## 固定原文评测

规则沿用此前的 WikiText-2 60 篇和 C4 主机 512 篇开发集。每篇取同一前 4,096 个 UTF-8 字节，在完整原生词表下校验三档原文字节及词元数，以文档做 10,000 次配对重采样。只有预先固定的条件档在两域相对完整教师的 BPB 上界均不超过 +2%，才对未评分的 PG-19 测试和新抽 C4 实际评分。[冻结开发协议](development/evaluation.json)

| 开发语料 | 静态值相对教师 | 条件值相对教师 | 条件值相对静态值 |
| --- | ---: | ---: | ---: |
| WikiText-2，60 篇 | +107.594% [103.794%, 111.824%] | +2.530% [2.310%, 2.761%] | −50.610% [−51.579%, −49.709%] |
| C4，512 篇 | +73.548% [72.015%, 75.177%] | +2.906% [2.783%, 3.037%] | −40.705% [−41.227%, −40.198%] |

与上一轮只压 FFN 并补偿的近等参实体做同文比较，条件档的 BPB 变化为 **−0.027% [−0.262%, +0.193%]** 和 **−0.128% [−0.217%, −0.035%]**。它在 C4 略有收益，WikiText-2 区间跨零。与严格同参的均匀词表加 FFN 旧档相比，分别为 **−0.675% [−0.976%, −0.398%]** 和 **−0.255% [−0.362%, −0.141%]**。两个独立留出保持未评分。[本轮逐篇分数](development/per_document.csv) · [近等参纯 FFN 对照](../smollm2_ffn_sparse_fold/development/per_document.csv) · [开发门槛结果](development/decision.json)

## 复跑

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
report=reports/query_compact/smollm2_value_ffn_budget
.venv/bin/python scripts/smollm2_value_ffn_budget.py export --plan "$report/plan.json" --device cuda:2
.venv/bin/python scripts/smollm2_value_ffn_budget.py seal --plan "$report/plan.json" --stage development
for arm in teacher static conditional; do
  .venv/bin/python scripts/smollm2_value_ffn_budget.py score --plan "$report/development/evaluation.json" --device cuda:2 --arm "$arm"
done
.venv/bin/python scripts/smollm2_value_ffn_budget.py summarize --plan "$report/development/evaluation.json"
```
