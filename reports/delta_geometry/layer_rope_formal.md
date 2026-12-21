# OLMo 3 分层 RoPE 下的等参数融合复查

OLMo 3 的训练口径在 8 个全局注意力层应用 YaRN，在 24 个滑窗层应用普通 RoPE，基础频率参数 $	heta=500{,}000$。本地 Transformers 5.6.2 读取这组平铺的 YaRN 配置后只生成一套频率，原快速生成也将这套表用于 32 层。配置中的 YaRN 幅度系数约为 1.208，因此即使位置为零，给滑窗层错误套用 YaRN 也会同时改变 Q、K 的幅度。这一点在仅生成数百个词元时也会影响模型输出。[Olmo 3 技术报告 §3.6 和表 A.4](https://arxiv.org/html/2512.13961v2#S3.SS6)

新入口显式启用分层策略。在原 FlashAttention KV 路径和 CUDA Graph 里各预计算一张全局表和局部表。复查固定原题、权重、分词器、答案提取、停止规则、贪心解码和批大小 24。完成 1,319 道 GSM8K 和 164 道 HumanEval，输出上限依次为 512 和 384 词元，KV 缓存长度 896。分层生成在独立目录封存，原统一表仍可经默认入口复现。[协议](../../configs/ifeval_layer_rope.json) · [锁定输入、模型及历史结果](ifeval_layer_rope_lock.json)

预检用相同的分层 RoPE 策略对照 Transformers SDPA，分别检查提示前向和一次使用缓存的增量步。四个检查点共用 OLMo 3 7B 结构和 7,298,011,136 个参数。比较范围包括公共底座、代码教师、IF 教师和两教师等权均值。数学、代码分别报告，另给两项等权结果。这次复查检查生成端，通用能力及 IFEval 的分层复测另行统计。

用当前默认入口重放均值模型的旧 64 题诊断，逐题文本、词元数、结束状态和评分完全一致，两次完整输出文件的 SHA256 也相等。[统一表真实生成复现](ifeval_layer_rope_legacy_replay.json)

## 全量结果

| 模型 | 统一表 GSM8K / 1,319 | 分层 GSM8K / 1,319 | 统一表 HumanEval / 164 | 分层 HumanEval / 164 | 统一表等权 | 分层等权 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 公共底座 | 778 | 357 | 68 | 74 | 50.22% | 36.09% |
| 代码教师 | 576 | 712 | 72 | 74 | 43.79% | **49.55%** |
| IF 教师 | 245 | 255 | 67 | 70 | 29.71% | 31.01% |
| 代码与 IF 等权均值 | 742 | 301 | 66 | 78 | 48.25% | 35.19% |

在分层 RoPE 下，等权融合模型的数学、代码综合比最佳输入教师低 **14.36 个百分点**，配对 95% 区间 [−16.94, −11.70]。统一表历史结果的同一比较高 **4.46 个百分点** [1.49, 7.33]，两种执行口径的融合差值变化为 **−18.82 个百分点** [−22.59, −14.99]。在分层口径上，照旧选用同一融合权重无法达到原 F 的专长增益门槛。[分任务全量结果](ifeval_layer_rope_scores.csv) · [同题差值与配对区间](ifeval_layer_rope_paired.csv)

分层时，均值相对代码教师的 GSM8K 差值为 **−31.16 个百分点** [−34.34, −28.05]，HumanEval 为 **+2.44 个百分点** [−1.22, +6.71]。相对公共底座，均值的两项等权差值为 −0.90 个百分点 [−3.30, +1.53]。HumanEval 点估计有所上升，两项综合的逆转由数学题贡献。每个模型的两种口径都保留了原题 ID 与输出结束状态。[逐题评分及停止原因](ifeval_layer_rope_per_item.csv)

同一均值权重和同一提示下，GSM8K 的生成词元中位数从 **427 降到 4**，生成不超过 16 个词元的题目从 225 道增到 1,282 道，截断从 502 道降到 22 道。正确且带答案标记的题目从 586 道降到 297 道。代码教师生成中位数继续是 512，正确数增到 712 道。分层 RoPE 对两个检查点产生了不同的应答行为，早结束本身在这组数学题上不足以带来高正确率。[文本、得分及结束状态一致性](ifeval_layer_rope_agreement.csv)

四个检查点在快路径和分层 SDPA 的提示前向及缓存步首选词元均一致，最大相对 logits 误差为 0.00375。旧融合、长度和舍入诊断表用来描述统一表协议下的行为。它们所依据的权重和离线几何统计可与本表对应，权重统计相同的情况下，两种运行口径的专长综合结果仍会反转。

## 复现

在独立实验副本保留历史轨迹并建立锁。默认生成入口和已有结果继续对应原统一表。分层入口将逐题记录写入 `results/ifeval_fusion/layer_rope512`。

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.ifeval_layer_rope freeze
.venv/bin/python -m scripts.ifeval_layer_rope run olmo-code --device cuda:4
.venv/bin/python -m scripts.ifeval_layer_rope run code-if-mean --device cuda:5
.venv/bin/python -m scripts.ifeval_layer_rope run olmo-if olmo-base --device cuda:6
.venv/bin/python -m scripts.report_ifeval_layer_rope
~~~
