# OLMo 3 7B 的 RACE 与 RAP 同预算复现核验

现有 RACE6、RAP6 对照只替换 Q/K 平面排序，统一使用项目的增益掩码、全局预算和分母补偿。两者保留原 V/O，实体参数为 6,860,128,256。它们能回答在共同架构下哪种排序更有利，也给出了相同 C4 文档的配对结果。完整的原生窄注意力对照还需要物理裁切 V/O、实际窄缓存和 SOTA 原文中的恢复阶段。 [旧同预算排序](../race_rap_reference6/README.md) · [旧真实交换实体对比](../olmo3_vocab_paired_parent/real_attention_swap/race_rap_reference/README.md)

## 两篇方法可复现的范围

| 方法 | 原论文的实际构造 | 公平对照的范围 |
| --- | --- | --- |
| RACE v1 | 每层每头用校准的旋转后 Q/K 联合平方能量保留完整平面。V 用未中心化激活的右奇异向量，折叠 V/O。主表还使用约 100 万 FineWeb-Edu 词元做 KL 恢复，原校准为 32,768 词元。 | 同 2,048 词元预算先做未恢复的完整结构，并测量实际窄缓存。恢复臂单独比较训练成本。 |
| RAP v4 | K 用根 Fisher 对完整平面打分，V 用根 Fisher 对输出通道打分。层间按 K 敏感度分配，同层各头等宽，K/V 等宽，实切 Q/K/V/O。原校准为 32 条、每条 1,024 词元。恢复用 rank-8 LoRA、CE 加 KL，合入实体权重。 | 若复现，直接在已有四段反向累计中加入 V 的根 Fisher，保留原层间分配，再把训练恢复单列。 |

RACE 的 arXiv 版本未指向可验证的作者实现。RAP v4 描述了投稿补充源码，公开 arXiv 条目和作者实验室页面未提供该包。本项目按明确版本的公式和算法移植。 [RACE v1 §3.3–4 与附录 A.7](https://arxiv.org/html/2610.28385v1#S3.SS3) · [RAP v4 §4 与 §6.1](https://arxiv.org/html/2602.02599v4#S4) · [RAP v4 附录 E](https://arxiv.org/html/2602.02599v4#A5) · [RAP 作者实验室页面](https://sands.kaust.edu.sa/publications/xin2026cache/)

## CPU 真实层回放

在 OLMo 3 7B 底座的第 1 层滑动 RoPE 和第 4 层全局 YaRN 上，各用同一组训练片段计算 top-energy 平面和 V 的 PCA。评测使用单独的 WikiText 训练片段，从原教师真实前缀取得激活。固定 Q/K 与 V 每头宽 102，维持原 softmax 缩放 $1/\sqrt{128}$。坐标选择保留原频率 index，V/O 的折叠以相同注意力矩阵为参照。用原分母时两层的 QK FP64 相对误差均为 0，V/O 折叠误差小于 $7.7\times 10^{-16}$。BF16 CPU 缓存实际保存两批 32 头、128 词元、102 维的 K 和 V。 [输入、底座与逐层原始数据](cpu_parity.json)

OLMo 3 在 Q/K 分头前分别以完整 4,096 维做 RMSNorm。直接改成窄宽度 RMS，在两个新回放片段中使两个层的因果注意力 logits 相对原分母参照分别移动 **18.67% 和 15.22%**（Frobenius 相对误差）。用原拟合输入分别最小二乘求一个 Q 和 K 常数，折回各自已有 BF16 gain，在同一新回放上把误差降到 **0.91% 和 1.33%**。这是原分母变化的独立反事实，正式实体使用已有 `8+1` 分母补偿。 [完整回放及校准记录](cpu_parity.json)

## 冻结的实体形状和首轮评测

目标学生有 **6,849,500,672** 参数。保持原 4,096 维 gain 和 8 条线性、1 条对角辅助行后，实体共保留 576 行补偿参数，计 **2,359,296** 个参数。选 **23 层每头宽 100，9 层每头宽 104**，Q/K 和 V/O 同宽。宽 104 的层按增加两个平面时保留的校准能量排序分配。严格重载为 **6,849,482,752** 参数，减参 **6.14590%**，只比目标少 **17,920** 个参数。单独压缩注意力时，每层各头同宽及完整平面约束产生离散档位。该实体保留教师词元表、嵌入矩阵、输出头与 FFN，权重 SHA-256 以 `e02b308fcd9c` 开头。 [冻结构造及评测](full_race_protocol.json) · [物理检查点收据](full_race_construction.json)

同一实体支持原有结构化加载器，也支持单独的原生窄注意力入口。前者按 128 维执行注意力，后者在原标量 RMS 机制之后取出完整平面，以原始频率执行窄 RoPE，V/O 直接使用实存的窄权重，SDPA 和 K/V 缓存以实际窄维工作。Q/K 归一前仍暂时散写到原坐标，用于延续原算子规约和 BF16 能量插槽。布局差异可能改变 SDPA 舍入，两个入口各自保留实际评分。首轮对照限定于共享评分的旧 PG-19 50 篇与 C4 128 篇，构造固定使用 2,048 个 WikiText-2 训练词元、4 次前向、零次反向和优化步骤。 [导出与可选运行时](../../../scripts/export_olmo_full_race_reference.py) · [原计分入口](../../../scripts/compression_nll.py)

GPU6 上用两条真实输入分别预填 64 步、固定续写 8 步。32 层实际 BF16 K/V 从 **75,497,472** 降至 **59,645,952** 字节，减少 **21.00%**。相同权重的两个入口在 144 个位置中有 **143** 个 argmax 一致，**2** 个位置的全词表 logits 逐位一致。全词表相对 Frobenius 差异为 **0.523%**，最大绝对差 **0.30664**。评测保留两入口的差异，当前比较覆盖缓存和正文质量。 [缓存形状及数值对比](native_smoke.json)

| 开发集 | 样本与目标词元 | 原兼容入口相对教师 PPL | 窄原生入口相对教师 PPL |
| --- | ---: | ---: | ---: |
| PG-19 validation | 50 篇 · 97,678 词元 | 13.36857，+9.73829% [9.15164%, 10.33597%] | 13.36725，+9.72748% [9.13705%, 10.32960%] |
| C4 validation | 128 篇 · 222,399 词元 | 12.99635，+8.14966% [7.61711%, 8.76373%] | 12.99670，+8.15254% [7.61984%, 8.76767%] |

区间为同一文档、同一目标词元数的配对 95% 区间。两种入口的 PPL 相差至多 **0.00132**。窄原生入口在同批 PG-19、C4 上分别较旧 RACE6 排序适配高 **5.75735%**、**6.64215%**，较旧 RAP6 高 **4.10273%**、**5.49956%**。本轮同时改变了 Q/K 预算分配和 V/O 宽度，差异归于该完整配置，适用范围为同低数据预算、无恢复的移植。 [配对汇总](full_race_quality.json) · [PG-19 窄原生逐篇](wiki_pg19_validation_native.jsonl) · [C4 窄原生逐篇](wiki_c4_validation_native.jsonl)

## 与真实注意力交换实体直接配对

原真实交换检查点有 **6,849,500,672** 参数，比这份完整 RACE 适配多 **17,920** 个参数。原归档记录按文档 ID 和目标词元数核对，本轮 PG-19 50 篇与 C4 128 篇均须重跑，因此在 GPU3 用同一个已冻结实体重新评分。两者使用相同的词元表、每篇文档、目标词元数、原生分层 RoPE、BF16 和原兼容注意力入口。窗口为 2,048，批词元上限 16,384，logits 分块 4,096。RACE 仍采用上述 2,048 词元的无 KD 构造。 [匹配协议](matched_real_attention/protocol.json) · [评分入口](../../../scripts/compare_olmo_full_race_fair_budget.py)

| 同文档开发集 | 真实注意力交换 PPL | 完整 RACE 移植 PPL | RACE 增幅及配对 95% 区间 |
| --- | ---: | ---: | ---: |
| PG-19 validation，50 篇 | 12.41639 | 13.36857 | **+7.66872%** [7.12006%, 8.22726%] |
| C4 validation，128 篇 | 12.15526 | 12.99635 | **+6.91961%** [6.50564%, 7.34442%] |

真实交换实体在 **178/178** 篇上的 NLL 都更低。差异对应两份完整的 OLMo 3 7B 实体在无恢复配置下的正文质量，RACE 使用原论文的 KL 恢复后的表现仍未测量。 [逐篇配对与置信区间](matched_real_attention/comparison.json) · [真实交换 PG-19 逐篇](matched_real_attention/wiki_pg19_validation_real_attention.jsonl) · [真实交换 C4 逐篇](matched_real_attention/wiki_c4_validation_real_attention.jsonl)

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/audit_olmo_full_race_cpu.py --output /tmp/olmo_full_race_cpu.json
flock -n /tmp/dry_disutil_20261218/cuda6.lease .venv/bin/python \
  scripts/export_olmo_full_race_reference.py all --device cuda:6
~~~
