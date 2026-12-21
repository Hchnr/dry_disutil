# OLMo 同源专家的增量子空间与 BF16 舍入诊断

本页的历史生成结果使用把 YaRN 应用于所有层的统一表协议。OLMo 3 的训练口径在滑窗层保留普通 RoPE，分层口径下的正式复查见独立报告。纯权重统计和离线线性重放采用固定检查点，本身不调用 RoPE。[分层 RoPE 正式复查](layer_rope_formal.md)

在分层口径下，以代码教师为锚的小步 IF 增量保留了这批诊断的数学正确率，但三个候选均未达到代码与指令跟随的开发门槛。[分层 RoPE 下的代码锚定实验](anchor_layer_rope.md)

后续用 1,992 个合成校准词元，分别检验 LM head 格式行及后段两层 FFN 的指令教师行为迁移。[输出格式行](format_calibration.md) · [FFN 后段移植与局部上界](upstream_format.md)

把完整 IF 层移植到 Code 后，相同 BF16 位移的相邻和分散层组合会改变数学作答长度。独立合成校准使用 1,024 个输入词元。[完整八层移植对照](layer_graft.md)

随后在第 9–16 层拆分注意力和 FFN，再在完整注意力结果上加入四分之一 FFN 位移。这两轮均不使用校准词元。[同位移分支对照](layer_branch_graft.md) · [单个中间候选](layer_intermediate.md)

下一轮把同样的 FFN 权重位移集中到下投影和输出归一化，保持 Code 的门控与上投影。[FFN 输出限定对照](layer_output_preserve.md)

再用 226 个独立代码词元确定受保护的 FFN 输入空间，检查 BF16 落盘前后的扰动与代码执行表现。[代码输入子空间保护](layer_code_guard.md)

推理预填显示完整移植仍能计算。固定读出词元行的权重修复学到了给定开头后的条件转移，入口竞争在原提示中仍未改变。[推理入口读出修复](layer_reason_launch.md)

在原数学模板独立复现 `Okay` 与 `Answer` 的竞争后，固定两行读出将完整移植的 GSM8K 从 12/32 提到 25/32，保持逐题 IFEval 和 MBPP 的结果。[自然数学入口映射](layer_natural_entry.md)

针对代码执行中遇到的示例回声，在不读入正式题目的情况下完成了三模型的合成只读审计。[合成代码示例回声](graft_code_echo_audit/README.md)

在自然数学入口的模型上恢复第 9–16 层的 Code 门控后，有 1 道程序由异常变为通过，IFEval 严格通过数减少 18 道。[Code 门控恢复](layer_gate_restore.md)

把 Code 门控增量投影到指令输入空间的正交补后，保留指令扰动降至 39.3%，但代码侧残差方向未能保留。[指令输入空间保护](layer_gate_guard.md)

固定 IF 门控并拟合有符号的低秩上投影后，保留指令扰动降至 12.9%，仍未复现完整门控的代码侧残差作用。[有符号上投影拟合](layer_up_signed.md)

仅移植前述八层的 201 个实际有差异的 FFN 输出增益，亦改变了部分推导和一条有效程序的递推系数。[FFN 输出归一化单独对照](layer_ffn_norm_only.md)

把低秩代码表示映射折入自然入口的词表读出后，独立合成程序的 KL 下降 11.64%，原诊断达到 25/32 数学、13/32 执行代码、79/128 严格指令。新增通过的代码和恢复门控时为同一道题。[低秩代码读出映射](layer_readout_transport.md)

在注意力锚上定向移植八分之一完整 SwiGLU 通道，可重现未见指令探针中 50.78% 的 IF 残差方向分量，原诊断为 22/32 数学、13/32 执行代码、40/128 严格指令。唯一转错的代码题和此前四种 FFN 干预生成了同一份错误程序。[定向通道移植](layer_channel_graft.md)

通过学生真实生成前缀拟合第 32 层下投影，独立合成代码的 48 个位置中仅 1 个达到冻结分差条件，且两模型原本选择同一词元。[早期代码分差验证](rollout_margin.md)

从保住执行代码的 IF 注意力锚拟合指令首个自然分岔，诊断得到 24/32 数学、14/32 执行代码、34/128 严格指令。独立指令分差向 IF 移动，执行代码逐题保持，指令通过未增加。[指令自然分岔实验](instruction_branch.md)

用 12 个现有低贡献 SwiGLU 通道承载条件化格式能力，能同时获得拟合指令上的正门控与独立代码数学上的负门控。两条新载荷的真实精确格式均未完成。[低贡献通道改写](swiglu_format.md)

按原词元竞争缺口调整这类通道的拟合目标后，一条新格式从解释题意切换为精确输出未见数值和 EOS，另一条仍保持原输出。[按分差深度求解的稀疏通道](swiglu_depth.md)

每种格式各用两条确实由 IF 完成的训练轨迹后，候选在两个未见载荷上均切换到直接格式，完整生成正确值及分隔符；其中一个仍在应当结束时继续输出。[双格式等量监督](swiglu_balance.md)

将内容和终止分别写入既有通道后，两条新合成格式均完整精确且 EOS。原诊断保持 23/32 数学、14/32 执行代码、35/128 严格指令，合成迁移在这批指令上没有净增。[内容与结束分相](swiglu_stop.md)

将中段 FFN 的 IF 残差写入低贡献通道后，独立执行代码仍为 3/3，四条多约束指令均未严格通过。代码和数学拟合状态上的物理扰动主要来自原通道被占用，而非压制后仍有的新激活。[条件残差移植](conditional_residual.md)

两位原始 Math、Code 教师以相同输入和分层 RoPE 跑了新的 6 道数学与 6 道执行代码。Math 在两个数学预算都无独有通过，两者执行代码的通过集合相同。[完整教师互补性复核](math_code_readiness.md)

固定公开新版 Math 权重后，在同一批题观察到一道原 Code 未完成的正确数学答案，预算为 2,048；两位教师的执行代码通过集合仍相同。[Olmo 3.1 Math 的同协议逐题比较](math_code_revision.md)

在与前一批独立的原始 32+32 诊断上，新版 Math 独有五道正常完成的正确数学题，原 Code 独有三道执行通过的程序。数学原数字与执行的两教师理想逐题并集为 59.38%，最强单教师为 48.44%。[原版 Code 与新版 Math 的开发诊断](math_code_revision_diagnostic.md)

在原 Code 投影加入半剂量新版 Math 增量后，任务算术和逐轴保护均得到 12/32 数学和 13/32 代码。逐轴保护在 FP32 中移除了沿 Code 更新的分量，BF16 落盘后该方向的平方能量是任务算术的 12.23 倍。有三个所查矩阵的差异尤其集中在半剂量权重的 BF16 相邻值中点。[实体融合与舍入诊断](math_code_axis_merge.md)

比较 OLMo 3 7B 数学、代码教师相对公共底座的增量。32 层各取 Q、K、V、O、门控、上投影、下投影，共 224 个矩阵。构造和线性检查只用三个检查点，不使用语料、模型前向或梯度更新。

## 小余弦不代表输入子空间独立

设两个教师的增量为 $A$、$B$，对应的前 $r$ 个右奇异向量分别为 $V_A$、$V_B$。用 $\|V_A^\mathsf{T} V_B\|_F^2/r$ 测交叠。零假设对 $V_B$ 的每个输入坐标独立随机翻转符号，保留两个基在每个坐标的能量。解析期望为 $\sum_i \|V_A[i,:]\|_2^2\|V_B[i,:]\|_2^2/r$。

| $r$ | 右子空间交叠中位数 | 保留坐标能量的随机对照 | 左子空间交叠中位数 | 左侧随机对照 |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 23.39% | 0.41% | 6.82% | 0.40% |
| 64 | 26.24% | 1.58% | 11.58% | 1.59% |

门控投影前 64 个方向的输入交叠中位数为 **36.51%**，输出交叠只有 **1.52%**。两个教师在不少相同输入方向上产生性质不同的变化。修改权重的整体余弦接近零，仍然可能需要在这些方向上做权衡。相关数据见 [subspaces.csv](subspaces.csv)。

## 保护高能方向没有转移到相邻谱段

从等权均值 $M_0=(A+B)/2$ 出发，求解
$\min_M \|(M-A)V_A\|_F^2+\|(M-B)V_B\|_F^2+0.1\|M-M_0\|_F^2$。
两个教师各取 64 个前导方向。验算用构造方向和没有进入求解的第 65–128 个方向。下表是 224 个矩阵的相对平方误差中位数，分母为教师增量在对应方向的平方能量。

| 方法和数值精度 | 构造方向 · 数学 | 构造方向 · 代码 | 相邻方向 · 数学 | 相邻方向 · 代码 |
| --- | ---: | ---: | ---: | ---: |
| FP32 等权均值 | 0.382 | 0.299 | 0.441 | 0.353 |
| FP32 任务增量相加 | 0.601 | 0.250 | 0.783 | 0.427 |
| FP32 JNSP 线性算子对照 | 0.194 | 0.185 | 0.851 | 0.541 |
| FP32 保护前导方向 | 0.028 | 0.018 | 1.155 | 0.868 |
| BF16 等权均值 | 0.395 | 0.307 | 0.490 | 0.385 |
| BF16 保护前导方向 | 0.067 | 0.038 | 1.037 | 0.753 |

这是同一检查点的线性算子检查，不能推断真实 token 落在哪些方向。当前证据显示误差在谱段间转移，因而整模测试优先核查下节的舍入机制。[逐矩阵重放](replay.csv)

## 等权均值会受到 BF16 舍入影响

在 224 个矩阵中，有 20.23 亿个坐标恰好只有一位教师相对底座发生变化，占至少一个教师变化的坐标的 49.0%。等权平均后按最近 BF16 存储，其中 **40.0%** 回到底座值，另一些坐标向另一侧舍入。汇总后，实际 BF16 增量在这些坐标上的平方能量为理想 FP32 均值的 **1.82 倍**。这同时包含大量更新消失和部分更新变大。

令 $W_*$ 为两个完整权重的 FP32 等权均值，$X=[V_A,V_B]$。对 $W_*$ 的每个坐标保留两个相邻 BF16 候选。同一行每个块至多翻转一个坐标，使以下目标下降。

$$
\left\|(Q-W_*) X\right\|_F^2+0.02\left\|Q-W_*\right\|_F^2
$$

遍历 64 列大小的块，正向、反向各一遍。每次用精确的单坐标目标增量，只接受下降的翻转。对正好处于两个 BF16 值中点的权重，两种舍入值的逐坐标平方误差相等，选择的区别来自任务增量投影。在几何检查的附加实验中，将随机舍入、最近舍入和按子空间优化的舍入放在同一个 FP32 均值上比较。全部学生均以稠密 BF16 导出，参数量相同。

| FP32 等权均值的舍入方法 | 优化目标 | 相邻谱段的舍入误差 | 权重空间的舍入误差 |
| --- | ---: | ---: | ---: |
| 最近舍入 | 100.00% | 100.00% | 100.00% |
| 随机舍入 | 100.10% | 100.10% | 100.10% |
| 按子空间舍入 | **45.21%** | **90.08%** | 100.02% |

每列先分别汇总 224 个矩阵的平方误差，再除以最近舍入的汇总值。按子空间舍入在 224 个矩阵上的相邻谱段误差全部下降。这个结果是在固定增量基的算子重放下测得，和真实提示的 logits 检查是两个实验。表中随机舍入基于种子 20261218。[逐矩阵舍入统计](rounding.csv)

只允许在精确中点改选另一 BF16 值时，224/224 个矩阵的权重平方误差与最近舍入逐矩阵完全一致。等权均值的任务子空间目标仍降至 **45.21%**，相邻谱段误差降至 **90.06%**。这复现了允许修改非中点权重的主要降幅。同样限制用到保护前导方向的岭回归权重时，目标误差只降至 99.99%。中点的改选空间主要出现在两个 BF16 专家等权平均的情形。[仅改中点的逐矩阵对照](rounding_ties_only.csv)

### 真实提示上的短程 logits

从正式 GSM8K 和 HumanEval 各等间隔取 8 条提示，用旧均值模型已保存的续写填入前 32 个 token。三种舍入共享完全一致的输入位置，共 528 个 next-token logits。参照用权重未舍入的 FP32 均值和 FP32 SDPA。表中的 KL 单位为 nats，方向为参照分布到受测分布。

| BF16 权重存储方案 | FP32 算子 · logits RMSE | FP32 算子 · KL | BF16 算子 · logits RMSE | BF16 算子 · KL |
| --- | ---: | ---: | ---: | ---: |
| 最近舍入 | 0.00837 | $7.95\times 10^{-6}$ | 0.11389 | 0.00506 |
| 随机舍入 | 0.00873 | $1.01\times 10^{-5}$ | 0.11526 | 0.00509 |
| 按子空间舍入 | **0.00739** | **$7.15\times 10^{-6}$** | 0.11763 | 0.00502 |

统一用 FP32 运算时，按子空间舍入降低了 **11.7%** 的 logits RMSE 和 **10.1%** 的 KL。换成 BF16 运算后，最近舍入与精确 FP32 参照的 KL 大约多 630 倍，三种方法在这一较大的误差尺度内相近。BF16 下首选 token 一致数为最近舍入的 520/528、随机和按子空间舍入的各 521/528。这组小样本复用了已公开评测，供机制检查。[逐提示记录](logits.csv)

### 通用能力

相同参数量、相同 FP32 均值，改变保存 BF16 时的取值。通用均分来自 PIQA、ARC-Easy、HellaSwag。差值区间按相同题目配对重采样。

| 模型 | 通用均分 | 相对最近舍入，百分点和 95% 区间 | WikiText-2 困惑度 |
| --- | ---: | ---: | ---: |
| 最近舍入 | 77.400% | — | 9.797 |
| 随机舍入 | 77.417% | +0.017 [−0.120, +0.156] | 9.793 |
| 按子空间舍入 | 77.513% | +0.113 [−0.014, +0.248] | 9.795 |

两种新舍入都通过相对公共底座的通用能力门槛。按子空间舍入对最近舍入的通用均分差值区间跨零。[完整评测表](general.csv)

### 正式生成

沿用首轮冻结的 1,319 道 GSM8K 和 164 道 HumanEval，数学输出上限 512 token，代码上限 384 token。两个新候选都完成全量生成，通过独立重载和检查点文件摘要校验。

| 同一均值的保存方式 | GSM8K 答对题数 | HumanEval 通过题数 | 专长综合分 | 相对最近舍入，百分点和 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 最近舍入 | 317 | 71 | 33.66% | — |
| 随机舍入 | 305 | 70 | 32.90% | −0.76 [−2.58, +0.99] |
| 按子空间舍入 | 319 | 72 | 34.04% | +0.38 [−1.41, +2.17] |

按子空间舍入相对随机舍入为 +1.14 个百分点，95% 区间 [−0.76, +3.04]（按相同题目配对）。它仍落后本协议下最佳完整教师 9.74 个百分点。局部误差与 FP32 logits 有可测改善，对本轮固定解码的整模收益证据仍不足。两种新增方法的数学截断依然频繁，后续应在新的、侧重互补能力的评测中检验泛化。[正式评测表](formal.csv) · [诊断数据](diag.csv)

ACTMat 从任务向量估计协方差，JNSP 用同伴的右奇异子空间投影任务增量。[ACTMat](https://arxiv.org/html/2604.01329v2) · [JNSP](https://arxiv.org/html/2611.17103v1)

AdaRound 和 GPTQ 已使用局部重建误差优化训练后量化。这里探查的是 BF16 专家在同精度平均时的舍入中点，并从教师增量取得任务方向。[AdaRound](https://arxiv.org/abs/2004.10568) · [GPTQ](https://arxiv.org/abs/2210.17323)

Revisiting BFloat16 Training 和 Fair Cast 分析了训练中小更新被权重舍入抹去的现象，Certunda 对推理算子中的正确舍入进行了实测。本实验分别检查平均权重的落盘取值和 BF16 推理算子误差。[Revisiting BFloat16 Training](https://arxiv.org/abs/2010.06192) · [Fair Cast](https://arxiv.org/abs/2610.41073) · [Certunda](https://arxiv.org/abs/2612.12468)

## 复现

在仓库根目录执行以下命令，构造的检查点写到指定目录，表格写到 `reports/delta_geometry/`。源检查点的版本和摘要见 [manifest.json](manifest.json)。

```bash
.venv/bin/python -m drydistill.delta_geometry --device cuda:5 \
  --export /tmp/dry_disutil_rounding_20261218
PYTHONPATH=src .venv/bin/python scripts/delta_logits.py --device cuda:2 \
  --export /tmp/dry_disutil_rounding_20261218
.venv/bin/python -m drydistill.delta_geometry --device cuda:2 --rounding --round-ties-only \
  --output results/delta_geometry/ties_full
```

正式生成使用独立工作目录并复用首轮封存的同协议参照。先按首轮复跑说明得到教师和最近舍入模型的结果，再从仓库根目录执行以下步骤。

```bash
project_dir="$PWD"
experiment_dir="$project_dir/results/delta_geometry/evaluation"
artifact_dir=/tmp/dry_disutil_rounding_20261218
mkdir -p "$experiment_dir/artifacts/f" "$experiment_dir/results/generation"
ln -s "$project_dir/configs" "$experiment_dir/configs"
ln -s "$project_dir/data" "$experiment_dir/data"
ln -s "$project_dir/artifacts/f/mean" "$experiment_dir/artifacts/f/mean"
for reference in olmo-base olmo-math olmo-code mean; do
  ln -s "$project_dir/results/generation/$reference" "$experiment_dir/results/generation/$reference"
done
for model in delta-round-mean delta-stochastic-mean; do
  ln -s "$artifact_dir/$model" "$experiment_dir/artifacts/f/$model"
done
(
  cd "$experiment_dir"
  export PYTHONPATH="$project_dir/src" HF_HUB_OFFLINE=1
  "$project_dir/.venv/bin/python" -m drydistill.generation \
    delta-round-mean delta-stochastic-mean --mode formal --device cuda:5
)
PYTHONPATH=src .venv/bin/python scripts/delta_scores.py formal
```

## IFEval 教师互补性诊断

对 IFEval 的原始整数键，使用 UTF-8 编码的 `ifeval-diagnostic-20261218:<key>` 计算 SHA256，以摘要排序。前 128 题用于诊断，后 413 题留出。两组分别涵盖 205 和 629 条指令，均覆盖官方评分器的 25 类指令。诊断键和留出键见 [ifeval_diag_split.json](ifeval_diag_split.json)，配置见 [ifeval_diag.json](../../configs/ifeval_diag.json)。

使用 IF 和代码教师相同的官方聊天模板，所有受测模型接收同一系统消息和同一用户提示。模板在助手位置预填 `<think>`。BF16 贪心解码最多输出 1,024 个 token，触及上限与正常结束分别计数。主评分以生成中最后一个 `</think>` 之后的文本调用 Google 的严格和宽松评分器，只去掉开头的换行符。没有闭合思考段的输出按空答案计分。另用完整续写原样运行同一评分器，量化答题格式对结果的影响。主评分衡量的是这个统一聊天协议下的可交付答案。

| 原发布模板诊断 | 答案段严格 / 宽松 | 完整续写严格 / 宽松 | 闭合思考段 | 触及 1,024 上限 |
| --- | ---: | ---: | ---: | ---: |
| 底座 | 0 / 0 | 33 / 35 | 0 | 109 |
| 数学教师 | 1 / 1 | 30 / 37 | 2 | 113 |
| 代码教师 | 0 / 0 | 30 / 31 | 0 | 106 |
| 指令跟随教师 | 0 / 0 | 108 / 109 | 0 | 3 |

每行同为 128 题。关闭标记是答案段口径的瓶颈。Olmo 3 技术报告给出的 RL-Zero 实验采用领域自定义提示、最长 32K、温度 1.0。本表使用相同发布模板和 1,024-token 贪心预算，供项目内协议诊断。[逐题结果](ifeval_diag_per_item.csv) · [令牌及环境摘要](ifeval_diag_inputs.json) · [发布方的 RL-Zero 协议](https://arxiv.org/html/2512.13961v2#S6.SS1)

另外冻结直接应答对照。仍用同样的 128 题、批大小 16、1,024-token 上限，并逐条验证只删除提示末尾的一个 `<think>` 词元，ID 100268。两种协议都先取闭合思考之后的正文。直接应答协议允许未开启思考段的完整续写作为正文，开启后未闭合仍按空答案处理。两种协议都保存原样评分和长度计数，分别写入各自目录。413 题留出切片先封存，候选选择完成后才用于确认。[直接应答配置](../../configs/ifeval_direct_diag.json) · [令牌对照校验](ifeval_direct_diag_inputs.json)

| 直接应答诊断 | 答案段严格 / 宽松 | 完整续写严格 / 宽松 | 有答案段 | 触及 1,024 上限 |
| --- | ---: | ---: | ---: | ---: |
| 底座 | 32 / 37 | 33 / 38 | 128 | 95 |
| 数学教师 | 32 / 33 | 33 / 34 | 128 | 100 |
| 代码教师 | 27 / 31 | 27 / 31 | 128 | 94 |
| 指令跟随教师 | 110 / 112 | 110 / 112 | 128 | 4 |

删除一个预填词元后，三组可评分的答案段都从 0–2 条增到 128 条，严格通过数从 0–1 增到 27–32。完整续写的严格通过率差值分别为底座 0.00、数学 +2.34、代码 −2.34 个百分点，按同题重采样的 95% 区间均跨零。截断减少 12–14 题，仍在 94–100 道。结果支持把答案提取与合规能力分开报告。[发布模板逐模型汇总](ifeval_diag.csv) · [直接应答逐模型汇总](ifeval_direct_diag.csv) · [同题配对差值与区间](ifeval_protocol_comparison.csv) · [教师权重 SHA256 实际复核](ifeval_teachers_verified.json)

IF 教师的完整续写严格通过数从 108 变为 110，差值为 +1.56 个百分点 [−2.34, +6.25]。原模板下只有 3 条截断，已经正常结束的续写仍没有思考闭合标记。该对照进一步说明，这个标记的缺失不能直接用来判定指令跟随能力。

在直接应答的严格口径下，代码和数学教师共同通过 20 道，各自独有 7 道和 12 道。共有 39 道至少一位教师通过，这是逐题预知所选教师能否通过时的路由覆盖数。等参数权重融合的收益要单独实测。[逐教师交叉覆盖](ifeval_teacher_coverage.csv)

将 128 题与 413 题分别和公开的 13,179 条 IF RL 训练提示做查重。两组的键、原文规范化匹配、整条提示连续嵌入的匹配数均为零。范围为公开的这份 IF RL 训练材料。[训练集查重清单](ifeval_dolci_overlap.json)

在仓库根目录冻结诊断切片并执行真实生成。逐题原始文本和评分记录保存在忽略目录 `results/ifeval_diag/`。公开报告只包含指令完成情况、题号、长度和模型摘要。

```bash
PYTHONPATH=src .venv/bin/python scripts/ifeval_run.py --split
PYTHONPATH=src .venv/bin/python scripts/ifeval_run.py olmo-base --device cuda:5
PYTHONPATH=src .venv/bin/python scripts/ifeval_run.py olmo-math --device cuda:5
PYTHONPATH=src .venv/bin/python scripts/ifeval_run.py olmo-code --device cuda:6
# 查看 data/models/olmo-if/source.json 已由校验下载程序写入后运行。
PYTHONPATH=src .venv/bin/python scripts/ifeval_run.py olmo-if --device cuda:5
PYTHONPATH=src .venv/bin/python scripts/ifeval_run.py --report

# 同一批题的直接应答对照保存至 results/ifeval_direct_diag/。
PYTHONPATH=src .venv/bin/python scripts/ifeval_run.py --direct olmo-base --device cuda:5
PYTHONPATH=src .venv/bin/python scripts/ifeval_run.py --direct olmo-math --device cuda:5
PYTHONPATH=src .venv/bin/python scripts/ifeval_run.py --direct olmo-code --device cuda:6
PYTHONPATH=src .venv/bin/python scripts/ifeval_run.py --direct olmo-if --device cuda:6
PYTHONPATH=src .venv/bin/python scripts/ifeval_run.py --direct --report
PYTHONPATH=src .venv/bin/python -m scripts.ifeval_compare
```

复跑时每个教师新开一个进程。首次连续加载底座和数学教师时，底座的 128 条记录已封存，第二个模型建立 CUDA graph 时显存不足。数学教师用相同批大小和上下文从头重跑。

### 代码教师与 IF 教师的等参数对照

直接应答 IFEval 上，IF 教师严格通过 110/128，代码教师通过 27/128。IF 的优势为 +64.84 个百分点，配对 95% 区间 [55.47, 73.44]。沿用旧数学诊断的 32 题，代码教师答对 16 道，IF 教师答对 9 道，代码侧优势为 +21.88 个百分点 [6.25, 37.50]。旧 MBPP 32 题为 12 道和 10 道，区间跨零。指令跟随和这组数学诊断各有优势教师。[配对诊断](ifeval_fusion_diagnostic.csv)

用 FP32 对代码、IF 两位教师的全部参数等权平均，再保存为 BF16。另在 224 个矩阵中，按教师相对公共底座的更新能量选择输入列。令 $e_{tj}=\|\Delta_t[:,j]\|_2^2$、$s_{tj}=e_{tj}/\overline{e_t}$。当 $s_{tj}/\sum_t s_{tj}\ge 0.8$ 且 $e_{tj}$ 达到该教师该矩阵列能量的第 75 百分位，就将该列的两位教师权重设为 0.75 和 0.25，其他列为 0.5、0.5。打乱对照在同一矩阵随机置换系数，保留每位教师获配的列数，种子为 20261218。三种构造均使用零样本、零梯度，参数量为 7,298,011,136。

ACTMat 用 $\Delta^\mathsf{T}\Delta$ 近似输入协方差。如果只保留它的对角元素，则每个输入列可按 $e_{tj}$ 加权融合。本实验追加层内能量归一、列选择门限和置换对照，用来检验列统计能否识别具体的教师专长。[ACTMat 公式 3](https://arxiv.org/html/2604.01329v1#S3.SS1)

| 模型 | GSM8K 诊断 / 32 | MBPP / 32 | IFEval 直接严格 / 128 | 三项等权 |
| --- | ---: | ---: | ---: | ---: |
| 代码教师 | 16 | 12 | 27 | 36.20% |
| IF 教师 | 9 | 10 | 110 | 48.44% |
| 等权均值 | 23 | 11 | 97 | **60.68%** |
| 能量归属选列 | 20 | 10 | 96 | 56.25% |
| 随机打乱选列 | 23 | 9 | 97 | 58.59% |

均值相对最佳输入教师的三项等权诊断分高 **12.24 个百分点**，按同题重采样的 95% 区间为 [4.69, 20.05]。在同一数学上限下，代码教师 20 道触及上限，均值 8 道。均值有答案标记的正确数为 19，IF 教师为 9。原发布模板下，均值的完整续写严格通过 93/128。结果同时反映有限预算下的答题行为和权重组合效果。[诊断分任务](ifeval_fusion_diagnostic.csv) · [配对综合分](ifeval_fusion_macro.csv) · [数学和代码逐题](ifeval_fusion_coding_diag_per_item.csv) · [IFEval 逐题](ifeval_direct_diag_per_item.csv)

数学诊断中，至少一位输入教师能做对 17 道题。均值保留其中 14 道，并在两位输入教师都错时另答对 9 道，公共底座也错的有 3 道。MBPP 上至少一位输入教师能通过 14 道，均值保留其中 11 道。行为上的互补增益集中在这批数学题。

归属规则只选出 1,138,688 个输入列中的 46 个，代码 31 个、IF 15 个。相对等权均值，89,566 个投影权重的 BF16 取值改变，占这 224 个矩阵受检查权重的约 0.0014%。选列相对均值下降 4.43 个百分点，区间 [−8.59, −1.04]，相对打乱列下降 2.34 个百分点，区间 [−7.55, +2.60]。先验筛选要求在诊断上同时超过两种对照，两个差值的 95% 区间下端都必须高于零。按这条规则选出均值进入正式确认。[逐矩阵列计数](selective_columns.csv) · [筛选规则](../../configs/ifeval_fusion_selection.json) · [锁定模型与摘要](ifeval_confirm_lock.json)

用三位教师分别相对底座的增量复查了同一组 224 个矩阵。表中重合率是双方前四分之一高能输入列的交集占第一位教师高能列的比例。随机对照保留每个矩阵的集合大小，期望重合约 25%。相关和余弦都是逐矩阵中位数。

| 教师对 | 高能列重合 | 列能量取对数后的 Pearson 相关 | 更新元素余弦 | 通过 4 倍能量归属及活跃门槛的列数 |
| --- | ---: | ---: | ---: | ---: |
| 代码 / IF | 27.76% | 0.026 | 0.0045 | 46 |
| 代码 / 数学 | 35.24% | 0.180 | 0.0116 | 46 |
| 数学 / IF | 28.32% | 0.045 | 0.0005 | 103 |

代码与 IF 的列能量排名接近独立，归一后的能量差距却很小。先在每个矩阵计算占优教师能量份额的第 99 百分位，再取矩阵中位数，结果为 57.65%，对应约 1.36 倍能量。全模型只有 2.90% 的列超过 60% 份额，达到 80% 的比例为 0.0040%。代码与数学的上四分之一有更多重合，整体更新余弦仍小。整矩阵余弦或列能量相关低，也可能几乎找不到可直接归给单一教师的列。[三组逐层、逐矩阵列统计](ifeval_column_geometry.csv)

代码与 IF 的前 64 个输入奇异方向交叠为 **7.83%**，较早先数学与代码的 **26.24%** 小，仍约为保留坐标能量对照的 5 倍。前 64 个方向分别承载 IF 的 39.54% 和代码的 33.45% 增量能量，均为逐矩阵中位数。对这组教师复用前导子空间岭回归，也复现了谱段间误差转移。相对平方误差在构造方向从等权均值的 0.283/0.291 降至 0.008/0.008，相邻方向从 0.369/0.331 升至 0.687/0.617，数值按 IF、代码顺序排列。两组教师当前提供的是配对线索，样本规模仍不足以建立交叠与融合收益的预测关系。[代码与 IF 的逐矩阵子空间](code_if_subspace/subspaces.csv) · [线性重放](code_if_subspace/replay.csv) · [命令和源摘要](code_if_subspace/manifest.json)

原 F 目标按 GSM8K 1,319 道与 HumanEval 164 道的等权分，与最佳完整教师做配对比较。通用能力沿用 PIQA、ARC-Easy、HellaSwag，均分差值的 95% 区间下端须至少为公共底座的 −1 个百分点。IFEval 413 道另行报告，沿用直接应答、批大小 16、上限 1,024 token，同场比较代码教师、IF 教师和锁定均值。三维等权分为新增的探索性结果。

### 统一表历史协议下的原 F 判定

| 模型 | GSM8K 答对 / 1,319 | HumanEval 通过 / 164 | 数学、代码等权 | 通用均分 | GSM8K 触及上限 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 公共底座 | 778 | 68 | 50.22% | 77.39% | 559 |
| 数学教师 | 157 | 68 | 26.68% | 77.38% | 1,311 |
| 代码教师 | 576 | 72 | 43.79% | 77.49% | 993 |
| IF 教师 | 245 | 67 | 29.71% | 77.47% | 1 |
| 旧数学与代码均值 | 317 | 71 | 33.66% | 77.40% | 1,254 |
| 锁定代码与 IF 均值 | 742 | 66 | **48.25%** | 77.21% | 502 |

锁定的等参数均值相对最佳完整教师的原 F 综合分提高 **4.46 个百分点**，配对 95% 区间 [1.46, 7.36]。通用均分相对底座为 **−0.182 个百分点**，配对区间 [−0.407, +0.044]，同时通过原 F 专长增益和通用防退门槛。WikiText-2 困惑度为 9.824，底座为 9.436。[原 F 全量评分](ifeval_fusion_formal_original_f.csv) · [通用分任务](ifeval_fusion_formal_general.csv)

相对代码教师，GSM8K 提高 **12.59 个百分点** [9.55, 15.77]，HumanEval 为 **−3.66 个百分点** [−8.54, +1.22]。算上两项任务，生成词元从 648,037 降为 484,615。数学触及上限少 491 题，带正确答案标记从 226 题增至 586 题。逐题检查发现，两位输入教师都失败时，均值另答对 256 道 GSM8K，但丢掉教师并集中 168 道。HumanEval 相应新增 2 道、丢掉 17 道。均值相对公共底座的数学、代码等权分为 −1.97 个百分点 [−4.29, +0.35]。效果主要表现为固定生成预算下的数学收益，并伴随更短续写。[分任务配对差值](ifeval_fusion_formal_paired.csv)

在 2,048-token 的全量同题复跑，代码与 IF 均值达到 938/1,319 道，代码教师为 820/1,319 道。数学优势较原 512-token 协议收窄 3.64 个百分点，仍有 **+8.95 个百分点** [6.07, 11.75]。数学与冻结 HumanEval 综合的差值为 +2.64 个百分点 [−0.29, +5.50]。[输出预算归因与全量复跑](length_attribution.md)

### IFEval 留出确认

| 模型 | IFEval 严格 / 413 | IFEval 宽松 / 413 | 触及 1,024 上限 | GSM8K、HumanEval、IFEval 等权 |
| --- | ---: | ---: | ---: | ---: |
| 代码教师 | 106 | 112 | 300 | 37.75% |
| IF 教师 | 326 | 333 | 6 | 46.12% |
| 锁定代码与 IF 均值 | 292 | 302 | 21 | **55.73%** |

均值的 IFEval 严格通过率为 70.70%，相对专长最强的 IF 教师低 8.23 个百分点，配对 95% 区间 [−12.11, −4.36]。在两位输入教师都失败时，均值另通过 14 道，但丢掉教师并集中 61 道。按 25 类单条指令拆分，均值在 15 道 JSON 格式要求上全部严格通过，与 IF 教师一致。限制逗号的 42 条要求中，IF 教师全部通过，均值通过 36 条。限定词数的 41 条要求中，均值通过 23 条，IF 教师通过 16 条。这些分类计数用于识别得失，未单独做显著性判断。[留出汇总](ifeval_holdout.csv) · [留出逐题](ifeval_holdout_per_item.csv) · [按指令类型](ifeval_holdout_by_instruction.csv)

在这三项等权口径下，均值对最佳完整**输入**教师提高 **9.61 个百分点** [7.40, 11.80]。配对重采样分别在每个任务内进行，每次重采样取较强教师作参照。该口径覆盖新指令维度，和上节原 F 判定各自成立。[三任务配对汇总](ifeval_fusion_formal_instruction.csv)

另用全参数增量的平方范数确定一个无需样本的融合系数。该方法诊断分相对均值变动 +0.52 个百分点 [−6.77, +7.81]。随系数增大，诊断的数学正确数下降、指令严格通过数上升。[RMS 定标诊断](scalar_rms.md)

等权系数附近，批量 BF16 中点使落盘增量出现离散跳跃。固定同一 FP32 均值，仅选严格中点的舍入方向，可把实测位移匹配到教师的目标 RMS，且保持逐坐标舍入误差。优先恢复单教师更新相对同能量随机对照的三项差值为 +3.39 个百分点 [−1.56, +8.85]。[严格中点能量和诊断](midpoint_energy.md)

### 同参数复现

在独立的实验副本沿用原 F 的教师模型、配置和逐题结果。先建立 [融合导出参数](../../configs/fusion.json) 的副本，把两位教师路径改为代码和 IF。`math`、`code` 字段供既有导出器读取。

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
mkdir -p results/ifeval_fusion
.venv/bin/python - <<'PY'
import json
from pathlib import Path

cfg = json.loads(Path("configs/fusion.json").read_text())
cfg.update(
    math="data/models/olmo-code",
    code="data/models/olmo-if",
    output="artifacts/ifeval_fusion/code-if",
    scratch="/tmp/dry_disutil_20261218/ifeval_fusion_code_if",
    results="results/ifeval_fusion/code-if",
)
Path("results/ifeval_fusion/code_if_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
PY
.venv/bin/python -m drydistill.fusion_export --config results/ifeval_fusion/code_if_config.json \
  --methods mean --device cuda:5
.venv/bin/python -m scripts.selective_column_merge --device cuda:5
.venv/bin/python -m scripts.ifeval_column_geometry
.venv/bin/python -m drydistill.delta_geometry --device cuda:5 \
  --math data/models/olmo-if --code data/models/olmo-code --output reports/delta_geometry/code_if_subspace

project_dir="$PWD"
generation_dir="$project_dir/results/ifeval_fusion/coding_diagnostic"
selective_dir=/tmp/dry_disutil_20261218/ifeval_selective
mkdir -p "$generation_dir/artifacts/f" "$generation_dir/results/generation"
ln -s "$project_dir/configs" "$generation_dir/configs"
ln -s "$project_dir/data" "$generation_dir/data"
for model in olmo-base olmo-math olmo-code mean allocate; do
  ln -s "$project_dir/results/generation/$model" "$generation_dir/results/generation/$model"
done
for model in mean allocate; do
  ln -s "$project_dir/artifacts/f/$model" "$generation_dir/artifacts/f/$model"
done
ln -s "$project_dir/artifacts/ifeval_fusion/code-if/mean" "$generation_dir/artifacts/f/code-if-mean"
for model in code-if-select code-if-columns-shuffled; do
  ln -s "$selective_dir/$model" "$generation_dir/artifacts/f/$model"
done
(
  cd "$generation_dir"
  "$project_dir/.venv/bin/python" -m drydistill.generation \
    olmo-if code-if-mean code-if-select code-if-columns-shuffled --mode diag --device cuda:5
)
for model in code-if-mean code-if-select code-if-columns-shuffled; do
  checkpoint="$generation_dir/artifacts/f/$model"
  .venv/bin/python -m scripts.ifeval_run "$model" --checkpoint "$checkpoint" --device cuda:5
  .venv/bin/python -m scripts.ifeval_run --direct "$model" --checkpoint "$checkpoint" --device cuda:5
done
.venv/bin/python -m scripts.ifeval_run --report
.venv/bin/python -m scripts.ifeval_run --direct --report
.venv/bin/python -m scripts.ifeval_fusion_scores --extra code-if-select code-if-columns-shuffled
.venv/bin/python -m scripts.ifeval_fusion_scores --extra code-if-select code-if-columns-shuffled --items-only
~~~

已发布锁定清单对应本次实际模型文件。复跑时在独立实验副本中归档历史清单，再用 `freeze` 创建本次的锁定清单。历史权重和逐题结果齐备时可以直接复算汇总。

~~~bash
.venv/bin/python -m scripts.ifeval_confirm freeze
selected="$(.venv/bin/python -c 'import json; print(json.load(open("reports/delta_geometry/ifeval_confirm_lock.json"))["selected"])')"
(
  cd "$generation_dir"
  "$project_dir/.venv/bin/python" -m drydistill.generation \
    olmo-if "$selected" --mode formal --device cuda:5
)
.venv/bin/python -m drydistill.eval_run --family f \
  --models olmo-if=data/models/olmo-if "$selected=$generation_dir/artifacts/f/$selected" \
  --output results/ifeval_fusion/general --device cuda:5 --fused
for model in olmo-code olmo-if "$selected"; do
  .venv/bin/python -m scripts.ifeval_confirm run "$model" --device cuda:5
done
.venv/bin/python -m scripts.ifeval_confirm report
.venv/bin/python -m scripts.ifeval_fusion_formal_report
~~~

## 同源教师与 IFEval 资源

数学、代码和指令跟随教师来自同一底座，三者的分词器 SHA256 都是 `a8c8767b8e1e295680be0cd1f6b758c6329df18aaa985fd5ccd730a52d43ac9b`。IF 教师的 14,596,063,712 字节权重已通过本地 SHA256 校验。下载清单 `data/models/olmo-if/source.json` 的 SHA256 为 `329a569dae88cc806a7aaad10e75871db6276f3fb900dbdc814cec010d5301ee`。[AllenAI 修订 3cae007](https://huggingface.co/allenai/Olmo-3-7B-RL-Zero-IF/tree/3cae007c5324a9a06ee6780f03b848bc7b8fd440)

| 分片 | 字节数 | 源 LFS SHA256 |
| --- | ---: | --- |
| `model-00001-of-00003.safetensors` | 4,969,984,976 | `20f885ac09b455a660f2fc7373d9eb562e0bcbae8247b73c0052c579b2d5c550` |
| `model-00002-of-00003.safetensors` | 4,981,161,496 | `963907ee03d67677929435b1d92d2013deebc86aca56fc1cf9bda92bf7228296` |
| `model-00003-of-00003.safetensors` | 4,644,917,240 | `79008f053a9e8770a1f80a802544f2d95d05ad69cd4e47260cc788ec4d254e30` |

指令跟随采用 541 条提示，原 JSONL 为 207,111 字节，SHA256 为 `6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2`。本地 `data/ifeval/source.json` 保存源文件校验。官方严格和宽松评分均已在 541 条提示和固定占位输出上运行成功，隔离使用 `nltk==3.9.2`、`langdetect==1.0.9`、`immutabledict==4.2.2`、`absl-py==2.4.0`。[Google IFEval 修订 966cd89](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84) · [Google Research 评分器修订 e6890f8](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval)

在仓库根目录启动支持续传的 IF 权重下载。

```bash
PYTHONPATH=scripts .venv/bin/python -u - <<'PY'
from concurrent.futures import ThreadPoolExecutor
from fetch_models import model

source = ("allenai/Olmo-3-7B-RL-Zero-IF", "3cae007c5324a9a06ee6780f03b848bc7b8fd440")
with ThreadPoolExecutor(12) as chunks, ThreadPoolExecutor(12) as files:
    model("olmo-if", source, chunks, files)
PY
```
