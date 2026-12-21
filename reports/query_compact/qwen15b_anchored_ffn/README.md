# Qwen2.5-1.5B 等参 FFN 的英语 Web 保护

原多域平衡实体在两套 OPUS 英、中、日、印地、阿、俄语上的教师相对 PPL 区间上界均低于 +2%，也通过原完整通用题。原独立英语 C4 上界为 +2.15530%。本轮保留同一多语词表和每层删 64 个通道的物理 FFN 宽度。总参数仍为 **1,519,797,248（比完整教师少 1.549319%）**。[原多域实测](../qwen15b_multilingual_ffn/README.md)

新增 4 篇官方 C4 英语 train 文档，各取 512 个词元，共 **2,048** 个新教师前向位置。重放原七个训练域的 **5,120** 个位置。每层从原多域掩码出发，只用旧英语掩码与原多域掩码互斥的坐标做等数换槽，最多 16 对。若新 C4 训练轨迹显示原多域掩码的局部风险高于旧英语掩码，则按边际风险下降选换槽，目标是收回一半差距。每次换槽后，五个非英语训练域的估计风险都不得超过原多域掩码的 1.25 倍。方案固定一档，换入换出全取原始 BF16 权重。[冻结规则](plan.json)

盲测使用单独的 C4 官方 validation shard 04，锁 128 篇、每篇开头至多 2,048 词元。不同训练和验证文档各用不同主机，过滤已锁历史 C4 语料主机。OPUS 用官方 validation split 另取每语 96 篇，排除原验证 576 篇、原 test 708 篇和 OPUS 训练的规范化文本重复。原 708 篇另作配对诊断。原英语 2K 双域、WikiText-2 和 14,256 道通用题的协议照旧。[固定 C4 train 新分片](https://huggingface.co/datasets/allenai/c4/blob/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-train.00004-of-01024.json.gz) · [固定 C4 validation 盲分片](https://huggingface.co/datasets/allenai/c4/blob/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-validation.00004-of-00008.json.gz)

## 盲测结果

实际在 17 层换了 **50 对**通道。各层 C4 训练局部风险的下降中位为 **5.43%**，最高的非英语训练域风险比为 **1.243×**。第 2 层换了 13 对，俄语训练代理风险在该层为原来的 **1.217×**，其余各发生换槽层的俄语风险比均低于 1.025×。这些是训练代理统计，无法单独归因整模俄语差异。[物理指纹及逐层换槽](construction.json)

| 新盲语料 | 篇数 | 相对完整教师 PPL 变化及 95% 区间 | 相对原多域平衡 |
| --- | ---: | ---: | ---: |
| C4 shard 04 | 128 | +1.60095% [+1.38350%, +1.87314%] | **−0.08194% [−0.14321%, −0.03059%]** |
| OPUS 英语 | 96 | +0.66904% [+0.44954%, +0.90540%] | +0.03870% |
| OPUS 中文 | 96 | +0.53430% [+0.34473%, +0.72805%] | +0.04598% |
| OPUS 俄语 | 96 | **+2.07152% [+1.78471%, +2.37532%]** | **+1.67926% [+1.44562%, +1.92523%]** |
| OPUS 日语 | 96 | +0.54167% [+0.20388%, +0.90828%] | +0.36711% |
| OPUS 印地语 | 96 | +0.25059% [+0.12181%, +0.37761%] | +0.14150% |
| OPUS 阿拉伯语 | 96 | +0.38768% [+0.18680%, +0.58469%] | +0.23319% |

新 C4 的微小改善与俄语回退同时出现。原 708 篇中，俄语相对原多域平衡也增加 **+1.56419% [+1.36377%, +1.77586%]**，相对全教师上界为 **+2.25036%**。局部训练风险上限约束了换槽规模，仍未守住整模俄语分布。[新盲测配对](new_blind/summary.csv) · [原六语配对](shared_opus/summary.csv)

## 原英语评测

原 PG-19 和 C4 开发的教师相对 PPL 上界分别为 +1.31071%、+1.79165%，进入原独立留出。PG-19 独立为 **+1.14210% [+1.03935%, +1.25595%]**。C4 独立为 **+1.80923% [+1.57547%, +2.05971%]**，上界较原多域平衡的 +2.15530% 下降，仍超过 +2%。[开发](development/summary.csv) · [正式独立留出](independent/summary.csv) · [独立判定](independent/decisions.json)

原项目通用验收通过。WikiText-2 PPL **+1.45149% [+1.25671%, +1.65908%]**，14,256 道选择题的三任务等权宏平均 **−0.03584pp [−0.45916, +0.38710]**。PIQA、ARC-Easy 和 HellaSwag 单项门槛全部通过。[原项目成绩](general_quality/quality_gate.csv) · [逐项输出](general_quality/quality_gate_per_item.csv)

## 复跑

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
trial=/tmp/dry_disutil_20261218/qwen15b_anchor_ffn
mkdir -p "$trial/cuda_cache" "$trial/triton_cache"
repo=https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en
curl --fail --location --range 0-4194303 "$repo/c4-train.00004-of-01024.json.gz?download=true" -o "$trial/c4_train_prefix.gz"
curl --fail --location "$repo/c4-validation.00004-of-00008.json.gz?download=true" -o "$trial/c4_validation_shard04.gz"
export CUDA_CACHE_PATH="$trial/cuda_cache" TRITON_CACHE_DIR="$trial/triton_cache"
.venv/bin/python scripts/score_qwen15b_anchored_ffn.py freeze
.venv/bin/python -u scripts/score_qwen15b_anchored_ffn.py run
```
