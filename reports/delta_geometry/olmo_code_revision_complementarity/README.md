# 用同源旧版 Code 补足 Code 3.1

同一套 1,319 道 GSM8K 和 164 道 HumanEval 的分层 RoPE 原生存档中，**旧版 Code 是更值得优先验证的供体**。Code 3.1 的原数字与执行等权分为 **55.66%**。两版 Code 的事后逐题并集为 **62.84%**，相对最强单教师高 **7.18 个百分点［配对 95% 区间 +5.46, +9.16］**。按数学必须未截断的口径，优势仍为 **+4.94［+3.30, +6.81］**。两版都是同一个 OLMo 3 7B 基座家族、相同骨干形状及 7,298,011,136 参数，分词器文件摘要完全相同。Ai2 将 3.1 描述为训练更久、更稳定的更新检查点，差值在此用作两版权重的对比量。[Ai2 更新说明](https://allenai.org/blog/olmo3) · [旧 Code 官方卡](https://huggingface.co/allenai/Olmo-3-7B-RL-Zero-Code) · [Code 3.1 官方卡](https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Code) · [同协议逐题审计](paired_evidence.json)

## 供体和真实融合对照

表中的独有是相对 Code 3.1 的逐题新增，仍须用金标才能计算并集。原数字综合分与执行代码各占一半，完成正确综合分将数学项换成预算内正常结束且数字正确。

| 与 Code 3.1 并集的供体 | 独有 GSM 原数字 / 完成正确 | 独有 HumanEval | 并集原数字综合分 | 相对 Code 3.1 的完成正确综合变化 |
| --- | ---: | ---: | ---: | ---: |
| 旧 Code | 125 / 66 | 8 | **62.84%** | +4.94 个百分点 |
| Math 3.1 | 119 / 72 | 4 | 61.39% | +3.95 个百分点 |
| 共同基座 | 68 / 80 | 8 | 60.68% | +5.47 个百分点 |
| IF 教师 | 40 / 58 | 7 | 59.31% | +4.33 个百分点 |

旧 Code 独有的 125 道原数字正确中，**46 道**由旧 Code 正常结束，另外 79 道在触顶时才由数字提取得到。66 道独有的完成正确中，41 道在 Code 3.1 触顶，25 道在两版都正常结束时由旧版答对。8 道新增执行代码中，7 道在两版均正常结束。用同一组已归档的公开题做事后回退，只在 Code 3.1 触顶而供体正常结束时收下供体答案。旧 Code 将 GSM8K 原数字 **849→870**、完成正确 **726→767**、HumanEval **77→78**，原综合分变化 **+1.10 个百分点［+0.57, +1.90］**。归档生成词元分别约是单跑 Code 3.1 的 **1.49 倍**和 **1.13 倍**。换 IF 或共同基座时，原综合分分别变化 **−2.39［−3.41, −1.32］**、**−1.02［−2.01, +0.04］**。这项回退要用两套权重，只用于检验哪些答案值得迁移。[同题交叉、各预算结束状态及回退](paired_evidence.json)

已实测的旧 Code 与 IF 等权实体，在相同分层协议下原综合 **35.19%**，低于这组的最强教师旧 Code **49.55%**。旧 413 道 IFEval 的历史协议里，旧 Code 得 106，IF 得 326，旧均值得 292，并集 339。该批 IFEval 的旧 Code 与新 Code 3.1 是不同检查点，三项综合不跨协议拼接。IF 的证据适合单独检验指令迁移。新版 Code 与旧版保留相同词表和任务接口，适合作为当前数学与代码的供体路线。官方还发布了 RL-Zero General、Mix 及 Instruct 的 SFT、DPO、RLVR 阶段。这些发布保留了可探索的同源路径，本轮胜负表的分母来自已存在的同协议逐题记录。[旧 Code/IF 分层融合](../layer_rope_formal.md) · [旧 IFEval 对照](../ifeval_holdout.csv) · [官方已发布分支](https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Code)

## 等参权重候选

在 224 张 Q/K/V/O 和 gate/up/down 投影内，只恢复旧 Code 已改变、而新版 Code 3.1 仍与共同基座相等的 BF16 坐标。其余每个坐标用新版值，包括所有词嵌入、输出头和 RMS 增益。这个固定规则只用三个官方权重，不读逐题胜负。这样可以把旧版独有变化写入已有权重，而不覆盖新版在相同张量中已有的改动。[权重构造锁](export_plan.json) · [实体导出器](../../../scripts/export_olmo_code_revision_disjoint.py)

实际复制 **1,269,950,208** 个坐标，占 224 张投影的 **19.61%**，共存储 **7,298,011,136** 个参数。CPU 导出含官方源校验和逐分片逐位回读耗时 137.6 秒。复制的平方位移为 **12.83485**，等于旧版相对基座投影能量的 **59.51%**，也是新版相对基座投影能量 **11.18283** 的 **1.148 倍**。两部分活跃坐标互斥，合并后基座相对平方位移为 **24.01768**。按坐标保护了新版改动，实际引入的能量仍超过新版自己的一整份更新。[同参实体收据及逐矩阵审计](disjoint_revision.json)

实体导出后锁定独立筛查 **48 道 SVAMP 与 24 道 MBPP**。与已有构造、评测题目比对，并排除另一并行试验锁定的全部 168 个 MBPP 训练编号。更早的 MBPP 复评及八词隔离后，官方 validation 仅保留两道，其余 22 道来自此前未用的官方训练编号。各题原参考独立执行，代码各来源分数单列。三臂用同样的 BF16 分层 RoPE、512 数学与 384 代码上限。晋级要求原数字与执行等权综合分超过两位教师，较新版 Code 的 95% 配对区间下界高于零，完成数学和执行正确数保持新版水平。[冻结题目、来源和门槛（公开摘要）](screen_protocol.public.json) · [盲筛运行器](../../../scripts/screen_olmo_code_revision_disjoint.py)

| 冻结盲筛指标 | Code 3.1 | 旧 Code | 独有坐标恢复实体 |
| --- | ---: | ---: | ---: |
| SVAMP 原数字正确 / 48 | 34 | 34 | 36 |
| SVAMP 预算内完成且正确 / 48 | 32 | 30 | 31 |
| MBPP 执行通过 / 24 | 12 | 12 | 11 |
| 其中 MBPP validation / 2 | 1 | 1 | 0 |
| 其中 MBPP 保留训练题 / 22 | 11 | 11 | 11 |
| 原数字与执行宏分 | 60.42% | 60.42% | 60.42% |
| 完成数学与执行宏分 | 58.33% | 56.25% | 55.21% |

恢复实体相对 Code 3.1，原数字宏分差为 **0.00 个百分点［95% 配对区间 −7.29, +7.29］**，完成宏分变化 **−3.13［−10.42, +3.13］**，未达晋级门槛。逐题看，原数字新增六道、丢四道，完成正确新增三道、丢四道，代码丢一道。两位教师在这组题上仍各有四道独有的原数字正确、两道独有的代码执行通过。严格保留新版的已改权重坐标没有保证保住两个任务的行为。所有生成共享同一设备和运行口径，用于质量比较。[独立盲筛配对统计](screen_scores.json) · 新版原生逐题（本地文件 `results/ifeval_fusion/olmo_code_revision_disjoint/blind_code31.json`） · 旧版原生逐题（本地文件 `results/ifeval_fusion/olmo_code_revision_disjoint/blind_code.json`） · 恢复实体原生逐题（本地文件 `results/ifeval_fusion/olmo_code_revision_disjoint/blind_disjoint.json`）

```bash
export PYTHONPATH=src:.
export HF_HUB_OFFLINE=1
.venv/bin/python scripts/audit_olmo_code_revision_complementarity.py
.venv/bin/python scripts/export_olmo_code_revision_disjoint.py export
.venv/bin/python scripts/screen_olmo_code_revision_disjoint.py freeze
flock -n /tmp/dry_disutil_20261218/cuda5.lease zsh -c '
  .venv/bin/python scripts/screen_olmo_code_revision_disjoint.py evaluate --role code31 &&
  .venv/bin/python scripts/screen_olmo_code_revision_disjoint.py evaluate --role code &&
  .venv/bin/python scripts/screen_olmo_code_revision_disjoint.py evaluate --role disjoint'
.venv/bin/python scripts/screen_olmo_code_revision_disjoint.py score
```
