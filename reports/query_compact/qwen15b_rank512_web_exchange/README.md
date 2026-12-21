# Qwen2.5-1.5B 512 秩的等参 Web 词表交换

原 512 秩实体减少 **38,662,656 个物理参数（2.504521%）**，通过项目通用验收和六语确认，但严格 C4 失败。在 C4 shard 05，512 秩对 1,024 秩的退化集中在正文或目标符号命中低秩行的文档。本实验固定 **1,505,051,648 个物理参数**，保持原 37 对 FFN 换槽、151,936 个逻辑词元 ID、共享分母与 rank512 基矩阵。只重分配原来同样的 27,264 个低秩原型行。[原 512 秩边界和逐篇命中](../qwen15b_rank512_subspace/README.md)

使用官方 C4 train shard 05 的 128 个新不同主机文档做词频统计，并从其中固定 8 篇各取 512 个位置做教师前向。先按新训练 Web 的真实出现频次选回原高风险低秩行，接着按训练窗口的最大平均教师概率乘实际 512 秩权重残差补足，合计恢复 **4,096** 个精确 BF16 行。补进低秩集合的候选来自原精确行，排除前 32,768 个 BPE ID、追加 ID、原六语和 WikiText 训练出现的 ID，以及本轮 Web 训练出现的 ID，精确别名一并保护。其余候选按多域最大教师概率和固定基投影残差排序，换入同样数量的行。

换入系数只在原 BF16 512 秩基上做闭式投影。使用新 Web 和原六语训练隐藏态的混合二阶矩及等迹脊项。原低秩集合中仍保留的 23,168 行继续使用原逐位相同的 BF16 系数。构造无反向传播或测试集标签优化，4,096 个新增真实教师前向位置之外，词频位置只用于分词统计。[冻结数据和换行规则](plan.json)

主盲测为此前未评分的官方 C4 validation shard 06 的 128 篇独立不同主机文档，排除训练和旧轮主机。六语复用固定 263 篇，作为与已评分的同预算 512 秩实体逐篇配对的确认。原英语 PG-19、C4 的 +2% 上界照旧。新盲 C4 和六语均通过才按原标准运行通用质检。[固定 train 分片](https://huggingface.co/datasets/allenai/c4/blob/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-train.00005-of-01024.json.gz) · [固定新 validation 分片](https://huggingface.co/datasets/allenai/c4/blob/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-validation.00006-of-00008.json.gz)

## 原生结果

真实导出 **1,505,051,648** 个物理参数，保留原 rank512 基和 23,168 行系数逐位。新 Web 训练中 93 个原低秩原型共命中 128 个输入位置，这些原型均恢复精确，换入行在这份训练文本均零命中。盲测的 128 篇来自不同的新主机，排除既往的 1,540 个主机和本轮训练主机，共 201,135 个目标词元。[物理核验及交换原型](construction.json)

| 语料 | 相对完整教师 PPL 变化及 95% 区间 | 相对原 512 秩及 95% 区间 |
| --- | ---: | ---: |
| 新盲 C4 shard 06 | **+1.87852% [+1.57027%, +2.23411%]** | −0.01776% [−0.26115%, +0.24145%] |
| 原 PG-19 独立复评 | +1.23818% [+1.11210%, +1.37621%] | −0.13612% [−0.23432%, −0.03619%] |
| 原 C4 独立复评 | **+1.96224% [+1.67772%, +2.28350%]** | **−0.36203% [−0.54427%, −0.18392%]** |

原 C4 复评有可分辨的改善，未在新盲 C4 上复现。两份 C4 的教师相对上界仍均超过 +2%。六语确认全通过 +2% 上界，最接近上界的是英语 **+1.32383% [+0.88198%, +1.79100%]**。按事前冻结规则，本候选未打开通用题评测。[新盲和六语配对](fresh_and_languages/summary.csv) · [判定](fresh_and_languages/decisions.json) · [原英语独立](independent/summary.csv) · [同预算旧实体配对](independent/paired_same_rank.csv)

## 新盲 C4 的风险转移

在新盲 C4 上恢复了原 281 个低秩输入命中位置中的 **246** 个，换入的原型又引入 **310** 个位置，总低秩输入命中从 281 增至 345。输入和目标对这两类原型的总命中相同。

| 文档分组 | 篇数 | 相对原 512 秩 PPL 变化及 95% 区间 |
| --- | ---: | ---: |
| 仅命中已恢复原型 | 32 | **−0.66379% [−0.82122%, −0.52380%]** |
| 仅命中新换入低秩的原型 | 27 | **+0.97273% [+0.56418%, +1.52054%]** |
| 两类都命中 | 39 | −0.14282% [−0.76485%, +0.53705%] |
| 两类均未命中 | 30 | +0.00257% [−0.01493%, +0.01625%] |

训练词频保护对已恢复原型在新主机上仍有效，但“训练零命中”不足以替换未见的长尾低频行。两类文档中的相反方向使同预算整域变化接近零。该表按评分后原分词器的观察结果分组，无法在同一词元上区分输入和输出的影响。[逐篇输入与目标命中](fresh_and_languages/c4_membership_exposure.csv) · [分组配对](fresh_and_languages/c4_membership_groups.csv)

## 复跑

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
trial=/tmp/dry_disutil_20261218/qwen15b_web_vocab_exchange
mkdir -p "$trial/cuda_cache" "$trial/triton_cache"
source=https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en
curl --fail --location --range 0-8388607 "$source/c4-train.00005-of-01024.json.gz?download=true" -o "$trial/train05-prefix.gz"
curl --fail --location "$source/c4-validation.00006-of-00008.json.gz?download=true" -o "$trial/validation06.gz"
export CUDA_CACHE_PATH="$trial/cuda_cache" TRITON_CACHE_DIR="$trial/triton_cache"
.venv/bin/python scripts/score_qwen15b_rank512_web_exchange.py freeze
.venv/bin/python -u scripts/score_qwen15b_rank512_web_exchange.py run
```
