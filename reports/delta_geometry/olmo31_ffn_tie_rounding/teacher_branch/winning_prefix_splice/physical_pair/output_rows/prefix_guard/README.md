# 用真实前缀保护少样本 FFN 写回

旧的同参写回在保留集数学题上九失三得，四次失分从第一个生成词元偏离。这里保持同样的九个拟合动作、末层下投影的 512 个输出行和 0.40% 的相对矩阵位移上限，直接保护开发题上的早期竞争词元。[上一轮冷载得失](../free_generation_diagnostic.json) · [冻结协议（公开摘要）](protocol.public.json)

从未参加拟合的开发折按题号固定抽取八道数学和四道普通程序，每题两种提示，各重放前四个生成决定，得到 **96** 个保护位置。九个拟合动作之前的前缀另取最多八个决定，去掉动作位置本身，共加 **41** 个决定。另以完全不同的十二道开发题构造 **96** 个监控位置。保护和监控都从未改动的 Math3.1 获取轨迹并按原 BF16 形状重放。原先 **1,536** 个无标签词元的宽口径保护和 **0.10%** 的 BF16 响应门槛继续使用。按固定前缀复核时，原写回在额外保护组和监控组分别保留 **133/137、91/96** 个原决策，平均竞争分差偏移为 **0.125、0.131 logit**。[固定样本和原生对照（公开摘要）](protocol.public.json) · [原生预检](construction.json)

## 整个响应与竞争分差的构造代价

先把保护位置的完整下投影激活加入无标签保护空间，再用相同的九个最小动作目标合成权重。最小通过动作和保护预检的扫描点选中 **8/9** 个供体动作并保住 **137/137** 个早期决定，实际 BF16 矩阵位移为 **0.59365%**，超过 **0.40%**，因此无实物导出。[完整分支的约束扫描](construction.json)

第二种方法只保护早期首选与其近邻的分差。对末层两个 RMSNorm 求真实状态的局部导数，将每个输入特征与一个读出方向组合起来。约束的 Gram 矩阵是输入 Gram 与读出 Gram 的逐点乘积，可以直接闭式拟合。一个竞争词元的版本达到 **8/9** 个动作、保护 **136/137** 个早期决定时，位移降到 **0.44949%**。相同协议的预算内最佳扫描点达到 **7/9** 个动作。随着完整分支约束改为等式约束，代价下降，仍达不到预设输出门。[分差等式协议（公开摘要）](pair_guard/protocol.public.json) · [三种近邻数的实际 BF16 扫描](pair_guard/construction.json)

## 只约束早期分差的下界

对于三个最近竞争词元，把原首选的拟合下界设为 `min(原 BF16 分差, 0.125 logit)`。拟合位置另要求供体词元领先。由输入投影与两次 RMS 的分差导数构成最小范数问题，求解 **420** 条不等式，其中 **16** 条的对偶乘子非零。实体预检直接检查首选、总体响应变化和剂量。[单边冻结协议（公开摘要）](pair_guard/margin_floor/protocol.public.json)

第一档在 **0.39340%** 的 BF16 相对位移下翻转 **9/9** 个供体动作，并保住 **137/137** 个早期决定。1,536 个通用保护词元的响应 RMS 相对改动为 **0.09433%**。独立开发监控从旧写回的 **91/96** 提升到 **93/96**，平均分差偏移从 **0.13086 降至 0.10367 logit**。等剂量反向臂为 **0/9**。两个实物都保持 **7,298,011,136** 参数，仅写回末层下投影，实际 BF16 平方剂量相对差低于 **0.5 ppm**。[BF16 导出和原生预检](pair_guard/margin_floor/construction.json)

两次写回使用同样的 512 行，实际 BF16 更新余弦为 **0.64525**。按行内原权重幅值选前一成，含旧写回 **10.46%**、单边版 **10.24%** 的更新平方能量。按更新本身做奇异分解，最大一个方向的能量从 **48.13% 到 66.16%**，前 16 个方向分别为 **97.95% 和 98.10%**。单边版的改动覆盖四百余万个 BF16 坐标，主要能量仍沿很少的联合方向分布。[两个实际 BF16 文件的更新谱](pair_guard/margin_floor/weight_geometry.json)

外部复核题册在新方法的结果出现前固定。数学是与原 96 道 GSM8K 档案分开的 **40** 道公开题，代码为 **12** 道新写的普通 Python 数据操作题，均用两种提示。构造和选点从未消费这些题的输出或分数。正式复核比较同样参数量的两位教师、旧写回和通过预检的新写回。每个新函数的独立参考实现都通过了隔离执行，共 36 条断言。[固定外部题册、评分及模型身份](confirmation/protocol.json)

在原生 Math3.1 的同一历史上，单边实体的构造组满足 **410/411** 条实际 BF16 分差下界，首选保留 **137/137**。旧档案保留折的 **328** 个早期决定里，旧写回、单边实体和反向实体分别保留 **312、317、326** 个首选，分别满足 **964、971、980** 条分差下界，各有 **984** 条。反向版在固定历史上保留更多首选。[实体的逐项原生分差复核](pair_guard/margin_floor/native_bound_audit.json)

## 外部自由生成

| 冷载模型 | 数学原提示 | 数学题干优先 | 代码补全 | 完整程序 | 两域等权 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Math3.1 | 16/40 | 20/40 | 5/12 | 0/12 | **32.92%** |
| Code3.1 | 3/40 | 10/40 | 7/12 | 0/12 | **22.71%** |
| 旧写回 | 11/40 | 13/40 | 6/12 | 0/12 | **27.50%** |
| 单边约束写回 | 13/40 | 15/40 | 6/12 | 0/12 | **30.00%** |

算术按正确显式答案且自然结束评分，代码按执行评分。单边版相对旧写回为 **+2.50［−0.63，+6.25］个百分点**，相对每次重采样中较强的完整教师为 **−2.92［−7.50，+2.50］个百分点**。两种数学提示各增加两个严格通过。完整程序提示四臂均为零，本次代码分数的分辨能力集中在补全入口。同一个题号下的两种提示共同重采样。[逐提示计数和配对区间](confirmation/evaluation.json) · [单边实物与冻结题册的绑定](pair_guard/margin_floor/confirmation.json)

按得分事后选出两道 Code3.1 通过且 Math3.1 失败的代码补全题。Math3.1 自己的原轨迹在两题均精确复现。共享历史分别长 **3** 和 **12** 个词元，在首处分歧只接入 **1** 个 Code3.1 词元，随后由 Math3.1 自由生成，两个程序都通过实际执行。供体片段自身不通过评分。两份写回实体自然生成时都通过第一题，第二题都失败。此诊断在外部成绩固定后执行，成绩和写回规则沿用原值。[两个新代码分岔和配对续写](pair_guard/margin_floor/confirmation_code_sources.json)

## 旧档案的等剂量对照

沿原题号切分冷载新的正向和反向实物。未修改的 Math3.1 复用上一轮逐位复现且模型身份与题号切分完全匹配的收据。单边版两域 **52.98%**，旧写回 **50.20%**，相对差 **+2.78［−0.93，+6.48］个百分点**。新反向版同为 **52.98%**，正反配对区间 **［−5.56，+5.56］**。完整 Math3.1 是 **55.75%**，单边版相对其中最强的完整教师 **−2.78［−9.26，+2.78］**。[正反实体与完整教师](pair_guard/margin_floor/evaluation.json) · [同题新旧配对和分歧位置](pair_guard/margin_floor/archived_old_vs_new.json)

单边版在九个拟合样例从原提示自然复现 **9/9** 个共同前缀和供体动作，其中 **8/9** 整题通过。反向版复现 **0/9** 个供体动作，另有 **4/9** 整题通过。档案代码留出均保留相同的通过题号。新正向版相对完整 Math3.1 的数学提示共八失五得，其中三次失分从首个词元起发生变化。[原生拟合行为与完整续写](pair_guard/margin_floor/evaluation.json)

## 复跑

在仓库根目录使用父实验的本地模型、冻结轨迹和评分器。确认脚本按原生 B8 批次保存输入身份与生成收据。恢复时可沿用原命令；四个模型可并行运行在四张卡上。

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/olmo31_causal_ffn_prefix_guard.py freeze construct --gpu 0
.venv/bin/python scripts/olmo31_prefix_guard_confirmation.py freeze
.venv/bin/python scripts/olmo31_causal_ffn_pair_guard.py freeze construct --gpu 0
.venv/bin/python scripts/olmo31_causal_ffn_margin_floor.py freeze construct --gpu 0
.venv/bin/python scripts/run_olmo31_prefix_guard_packets.py anchor --gpu 0
.venv/bin/python scripts/run_olmo31_prefix_guard_packets.py code31 --gpu 0
.venv/bin/python scripts/run_olmo31_prefix_guard_packets.py previous --gpu 0
.venv/bin/python scripts/run_olmo31_prefix_guard_packets.py writeback --gpu 0
.venv/bin/python scripts/olmo31_causal_ffn_margin_floor.py confirm-report
.venv/bin/python scripts/audit_olmo31_confirmation_code_sources.py --gpu 0
.venv/bin/python scripts/audit_olmo31_margin_floor_native.py --gpu 0
.venv/bin/python scripts/run_olmo31_prefix_guard_archive_packets.py anchor
.venv/bin/python scripts/run_olmo31_prefix_guard_archive_packets.py writeback --gpu 0
.venv/bin/python scripts/run_olmo31_prefix_guard_archive_packets.py reverse --gpu 0
.venv/bin/python scripts/olmo31_causal_ffn_margin_floor.py report
```
