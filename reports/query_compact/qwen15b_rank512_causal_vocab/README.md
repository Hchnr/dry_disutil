# Qwen 512 秩词表的输入与输出因果对照

在固定 37 对 FFN 换槽、同一原始词表和同一 rank512 主干上，逐路暂时接回官方教师完整 BF16 词表，区分输入嵌入的扰动和输出概率的扰动。其余参数、逻辑 ID、打分方式、分词和请求完全相同。模型里的输入与输出近似原本共享权重，本测量为识别作用将两条路径分别干预，不把这些临时模型的参数量计入压缩前沿。[既有 rank512 实体](../qwen15b_rank512_subspace/README.md) · [等参换行的新盲结果](../qwen15b_rank512_web_exchange/README.md)

| 条件 | 输入查表 | LM head |
| --- | --- | --- |
| 原 512 秩 | 压缩子空间 | 压缩子空间 |
| 只恢复输入 | 原教师完整 BF16 行 | 压缩子空间 |
| 只恢复输出 | 压缩子空间 | 原教师完整 BF16 行 |
| 两路都恢复 | 原教师完整 BF16 行 | 原教师完整 BF16 行 |

在原实验尚未评分的官方 C4 validation shard 07 上，先按固定散列锁定 96 个不同主机文档，每篇取至多最前面的 2,048 个 Qwen 词元，排除历史 C4、历次词表选择与 FFN 训练所用的已知主机及确切文本。四臂使用同一完整文档做 PPL 和词元平均 NLL 的配对。交互是两路都恢复的 NLL 变化减去两条各自恢复的变化之和。原 rank512 的低秩行命中只用于事后描述分组。[冻结协议](plan.json) · [官方新分片](https://huggingface.co/datasets/allenai/c4/blob/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-validation.00007-of-00008.json.gz)

## 四臂结果

96 篇共 **144,297** 个目标词元。三项恢复均相对原 512 秩，同样的 FFN 权重和宽度贯穿四臂。

| 干预 | PPL 相对变化及配对 95% 区间 | 每词元平均 NLL 变化及配对 95% 区间 |
| --- | ---: | ---: |
| 只恢复输入嵌入 | +0.00953% [−0.02961%, +0.06684%] | +0.0000953 [−0.0002962, +0.0006682] |
| 只恢复 LM head | **−0.61450% [−0.90670%, −0.37374%]** | **−0.0061640 [−0.0091083, −0.0037444]** |
| 同时恢复 | **−0.64119% [−0.94212%, −0.39348%]** | **−0.0064325 [−0.0094658, −0.0039426]** |
| 两路交互 | −0.03638% [−0.09598%, −0.00370%] | −0.0003638 [−0.0009603, −0.0000371] |

按每词元 NLL 点估计，只恢复输出头拿回了两路同恢复时约 **96%** 的改善。只恢复输入的区间跨零。以精确输出头为背景再恢复输入，PPL 另降 **0.02685% [0.00716%, 0.04885%]**，说明两路有较小的交互。[全量及条件配对](summary.csv) · [逐篇 NLL](per_document.csv)

49 篇文档命中低秩输入和目标行。在这组里，只恢复输出头使 PPL 降低 **1.19910% [0.78636%, 1.68681%]**，只恢复输入为 **+0.01809% [−0.05643%, +0.12854%]**。另 47 篇完全没有低秩输入和目标命中，只恢复输入的原始逐篇 NLL 与基线全部相同。恢复完整输出头使该组 PPL 上升 **0.04078% [0.03004%, 0.05435%]**。在目标行权重保持精确时，全词表概率归一和输出 GEMM 的 BF16 数值路径仍能带来小差异。该实验没有分别测量两者。[无输入命中文档核验](audit.json)

## 复跑

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
trial=/tmp/dry_disutil_20261218/qwen15b_vocab_causal_paths
mkdir -p "$trial/cuda_cache" "$trial/triton_cache"
curl --fail --location 'https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-validation.00007-of-00008.json.gz?download=true' -o "$trial/validation07.gz"
export CUDA_CACHE_PATH="$trial/cuda_cache" TRITON_CACHE_DIR="$trial/triton_cache"
.venv/bin/python scripts/score_qwen15b_rank512_causal_vocab.py freeze
.venv/bin/python -u scripts/score_qwen15b_rank512_causal_vocab.py run
```
