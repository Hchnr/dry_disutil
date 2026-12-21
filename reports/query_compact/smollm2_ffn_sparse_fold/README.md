# SmolLM2-360M 保留原词表的纯 FFN 闭式补偿

固定 SmolLM2-360M 的原生 BPE、49,152 行共享词表和注意力权重，把减参预算全部分配到 FFN。直接裁剪与闭式补偿共用完全相同的实体通道支持，用于测量补偿本身的作用。每个学生有 **353,955,840** 个独立参数，较教师的 361,821,120 减少 **2.173803%**。相比上一轮 2.173538% 的词表及 FFN 混合档，仅多移除 960 个权重，差值小于一个 FFN 通道的 2,880 个权重。[冻结方案](plan.json) · [上轮预算对照](../smollm2_joint_vocab_ffn/README.md)

保留完整词表的纯 FFN 档，在两个开发语料上都优于上一轮近同参的均匀词表混合档。补偿相对同支持、同参数的直接裁剪进一步降低 BPB **0.085%** 和 **0.028%**。补偿档相对教师仍高 **2.557%** 和 **3.038%**，均超过预先设定的 +2% 门槛。[三臂配对结果](development/summary.csv)

## 构造与匹配控制

沿用上轮用四篇训练文章得到的每层嵌套删失排序。预先均匀分配 2,731 个 FFN 通道，各层去掉 85 或 86 个，实体宽度为 2,474 或 2,475。两个实体的 gate 和 up 保留精确切片，原始共享嵌入及全部注意力权重逐位一致。加载后输入输出仍引用同一词表张量和存储地址，文件中只有一份词表矩阵。[物理实体审核](physical_audit.json)

补偿构造在同四篇 WikiText-2 训练文章的 2,048 个原生词元上另做一次 BF16 主干前向，本轮新增校准词元为 0。对前三篇，用真实块输出范数对每个位置的 SwiGLU 激活归一化。每个待删通道从保留通道里选择在三篇拟合文章内相关同号、最小绝对相关最高的至多八个通道。用标准化的无截距岭回归（系数 0.15）重建删去通道的响应，再把所得线性组合折入原有的 down 列。写回 BF16 前，各列改动的范数上限为原列的 10%。没有反向传播，也没有扩大任何矩阵。

在第四篇训练文章的原教师激活上，以真实 BF16 运算重放逐层 down 输出。只有相对块输出的均方误差至少下降 2% 的层才接受折叠。第四篇曾用于上轮的通道排序，仅对本轮回归系数保留。32 层中有 19 层接受补偿，第四篇的局部相对误差之和从 **0.014298** 降至 **0.013862**，下降 **3.05%**。接受后的 down 权重相对改动范数最大为 **3.83%**。一次 H100 上训练前向、构造和局部重放共 0.889 秒，构造全过程 6.03 秒，测得 CUDA 分配峰值约 843 MiB（含模型）。[构造与逐层重放记录](construction.json)

## 固定原文评测

WikiText-2 测试集 60 篇和上轮 C4 主机集 512 篇作为这轮开发。每篇取同样的前 4,096 个 UTF-8 字节，对比原始 BPB 并按文档做 10,000 次配对重采样。采用原生 Llama 默认 RoPE、BF16 和 SDPA，核对三档的原文指纹与原生词元切分。预先限定主方案在两个开发集相对教师的配对 95% 区间上界均不超过 +2%，才启用此前保留的 PG-19 测试、新抽 C4 以及通用多选检查。[冻结开发协议](development/evaluation.json)

| 开发语料 | 直接裁剪相对教师 | 补偿相对教师 | 补偿相对直接裁剪 |
| --- | ---: | ---: | ---: |
| WikiText-2，60 篇 | +2.645% [2.378%, 2.928%] | +2.557% [2.292%, 2.838%] | −0.085% [−0.108%, −0.062%] |
| C4，512 篇 | +3.067% [2.941%, 3.190%] | +3.038% [2.912%, 3.162%] | −0.028% [−0.036%, −0.020%] |

与上轮均匀混合档做同文的近等参比较时，直接裁剪档的 BPB 变化为 **−0.564% [−0.808%, −0.336%]** 和 **−0.099% [−0.175%, −0.025%]**。加入补偿后为 **−0.649% [−0.896%, −0.418%]** 和 **−0.127% [−0.203%, −0.053%]**。纯 FFN 档采用原始切分，两个语料的词元数分别为 56,890 和 469,740，较上一轮均匀混合档少 455 和 1,876 个。该近等参比较衡量主干和词表预算变化带来的整模影响。得到因果控制的是本轮在同一通道与词表支持上的补偿，收益明显小于保留完整词表和重新分配剪枝预算的联合差异。[两轮逐篇分数](development/per_document.csv) · [上轮逐篇分数](../smollm2_joint_vocab_ffn/development/per_document.csv)

此次未达到跨 BPE、共享嵌入模型上的质量目标。独立 PG-19、C4 和通用多选均保持未评分。[开发门槛结果](development/decision.json)

## 复跑

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
report=reports/query_compact/smollm2_ffn_sparse_fold
.venv/bin/python scripts/smollm2_ffn_sparse_fold.py export --plan "$report/plan.json" --device cuda:2
.venv/bin/python scripts/smollm2_ffn_sparse_fold.py seal --plan "$report/plan.json" --stage development
for arm in teacher no_fold fold; do
  .venv/bin/python scripts/smollm2_ffn_sparse_fold.py score --plan "$report/development/evaluation.json" --device cuda:2 --arm "$arm"
done
.venv/bin/python scripts/smollm2_ffn_sparse_fold.py summarize --plan "$report/development/evaluation.json"
```
