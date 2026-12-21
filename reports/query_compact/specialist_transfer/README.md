# 冻结 Q/K 掩码迁移到 OLMo 3 Code 与 Math

将 7B 基座冻结的 **5.0116%** 物理裁剪掩码直接迁移到 RL-Zero Code 和 Math。两个学生均有 **6,932,262,912** 个独立参数，比各自教师少 **365,748,224** 个。PG-19 和 C4 开发集的四个配对比较中，PPL 增幅的 95% 区间上界均低于 +2%。[Code 教师](https://huggingface.co/allenai/Olmo-3-7B-RL-Zero-Code/tree/a961af69d75f9c52b3ae4db7b1664d890229b7ca) · [Math 教师](https://huggingface.co/allenai/Olmo-3-7B-RL-Zero-Math/tree/dee26a4074b88215cd1326472e1ab14d0259d892)

## 直接迁移

| 教师 | 开发集 | 教师 PPL | 迁移 PPL | PPL 变化及 95% 配对区间 |
| --- | --- | ---: | ---: | --- |
| Code | PG-19，50 篇 | 12.2150 | 12.4093 | +1.59% [+1.39%, +1.80%] |
| Code | C4，128 篇 | 12.0729 | 12.2014 | +1.06% [+0.86%, +1.35%] |
| Math | PG-19，50 篇 | 12.2223 | 12.4075 | +1.51% [+1.31%, +1.72%] |
| Math | C4，128 篇 | 12.0679 | 12.1891 | +1.00% [+0.81%, +1.28%] |

逐位复制基座冻结检查点的 64 个 Q/K 保留索引。每个投影的 8 个 PCA 行与 1 个对角能量行均由目标教师的真实权重重算，构造学生需要 0 个校准 token、0 次前向和 0 次反向。两个专长模型的分词器字节相同，与基座相比，词表的 11 个保留编号采用不同名称。每对教师和学生均采用该专长教师原有的分词器与聊天模板。两套开发语料分别按篇配对，评分同时启用滑动层标准 RoPE 和全局层 YaRN。[基座冻结清单](../frontier_confirmation_freeze.json) · [掩码与真实权重核验](mask_verification.json) · [逐篇 NLL](per_document.csv)

## 重新选择掩码

用各专业教师自己的权重重新计算基座同款权重矩排序，保持同一参数预算与 RMS 补偿。重新选择后，删除行集合与基座掩码的 Jaccard 相似度为 Code **99.27%**、Math **99.60%**。重选没有带来可见的 PPL 改善。

| 教师 | PG-19 重选相对迁移 | C4 重选相对迁移 |
| --- | ---: | ---: |
| Code | +0.0149% [−0.0073%, +0.0389%] | +0.0013% [−0.0104%, +0.0133%] |
| Math | +0.0370% [+0.0194%, +0.0553%] | +0.0123% [−0.0001%, +0.0248%] |

[开发集完整汇总](development.csv) · [直接配对比较](recomputed_vs_transfer.csv) · [来源与锁定协议](development_manifest.json)

## 预先冻结的专项生成

对每个数据集按固定盐与题号的 SHA-256 排序，取前 32 题。每个模型对每题只做一次 BF16 贪心生成，上限 1,024 个新 token。Math 逐题核对 GSM8K test 的最终数字，Code 对 HumanEval 输出运行官方断言。Code 判分先验证全部 32 个作者参考实现通过，再在空根目录、独立网络/PID 命名空间、seccomp 和 CPU、内存限制下运行生成代码。题号、提示哈希、正误规则与解码参数均在读取生成结果前固定。[源数据哈希](generation_sources.json) · [Code 冻结](code_generation_freeze.json) · [Math 冻结](math_generation_freeze.json)

原协议的教师生成持续触及长度上限。在尚未读取正确率时，另行冻结排序第 33 至 48 题作为直接回答诊断。该诊断沿用两份模型与原生聊天模板，在开始生成前关闭 `<think>` 并打开 `<answer>`。Math 上限 64 token，Code 上限 512 token，同时识别原模型答案结束和对话结束 token。两套题互不重叠，仍使用同一冻结掩码。[Code 直接回答冻结](code-direct-freeze.json) · [Math 直接回答冻结](math-direct-freeze.json)

| 独立留出诊断 | 题数 | 专长教师 | 迁移学生 | 差值及 95% 配对区间 |
| --- | ---: | ---: | ---: | --- |
| GSM8K，自由生成 1,024 token，允许 boxed 回退 | 32 | 4 | 4 | 0 pp [−15.625, +15.625] |
| HumanEval，自由生成 1,024 token，允许代码提取回退 | 32 | 1 | 1 | 0 pp [0, 0] |
| GSM8K，直接回答前缀 | 16 | 0 | 0 | 0 pp [0, 0] |
| HumanEval，直接回答前缀 | 16 | 0 | 0 | 0 pp [0, 0] |
| HumanEval，给定官方函数前缀后补全 | 8 | 1 | 1 | 0 pp [0, 0] |
| GSM8K，四选一约束生成 | 32 | 5 | 6 | +3.125 pp [−6.25, +12.5] |

原始自由生成的两组教师与学生均为 32/32 触顶，完整 `<answer>` 区段和闭合 `</think>` 均为 0。只认完整 final 时，两套任务为 0/32。允许盒式数字或代码提取回退后，GSM8K 为 4/32 对 4/32，其中迁移学生新增 3 道正确题、丢失 3 道。HumanEval 两者通过同一道题。直接回答臂也全部触顶。[生成格式审计](generation_format_audit.json) · [GSM8K 自由生成逐题结果](math-generation-summary.json) · [HumanEval 自由生成逐题结果](code-generation-summary.json)

程序补全冻结 HumanEval 排序第 49–56 题，把官方签名和 docstring 预填进助理响应，补全最多 256 token，并从生成片段中选取最长的可解析行前缀交给官方断言。八个作者参考实现均通过；教师和迁移学生均触顶，只通过同一道题。GSM8K 四选一使用排序第 49–80 题，给定三个按题号固定抽取的数值干扰项。模型基于原问题和四个数值，贪心生成一个选项 token。随机选择在 32 题中的期望为 8 题，教师的 5/32 提供的参照较弱。这些专长诊断未能据以确认迁移后的完整保效。开发语料中的 PPL 保持结果仍可独立解读。[程序补全冻结](code-completion-freeze.json) · [程序补全逐题结果](code-completion-summary.json) · [四选一冻结](math-choice-freeze.json) · [四选一逐题结果](math-choice-summary.json)

另冻结 GSM8K 排序第 81–84 题，使用原自由回答提示和 4,096 token 上限。两模型均四道触顶，严格 final 均为 0/4。允许盒式数字回退时，教师为 1/4，学生为 0/4，配对差为 −25 个百分点 [−75, 0]。四题诊断的区间较宽。[长预算补测冻结](math-long-freeze.json) · [逐题结果](math-long-summary.json)

## 复跑

下面的命令适用于已下载的两个专长教师、基座冻结检查点及冻结来源所对应的官方 GSM8K、HumanEval 文件。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
scratch=/tmp/dry_disutil_20261218/olmo_qk_transfer
output=results/query_compact_specialist_transfer

for family in code math; do
  .venv/bin/python scripts/transfer_qk_plane_mask.py --source "data/models/olmo-$family" \
    --output "$scratch/$family" --device cuda:0
  .venv/bin/python scripts/query_plane_frontier.py --source "data/models/olmo-$family" \
    --output "$scratch/$family-own" --device cuda:0 --net-rows 89294 --rank 9 --moment-prior 0.5
  for item in wiki_pg19_validation:data/pg19 wiki_c4_validation:data/compression_cross_domain; do
    task=${item%%:*}
    data=${item#*:}
    .venv/bin/python scripts/compression_nll.py --fused --olmo-layer-rope --device cuda:0 \
      --context 2048 --tokens-per-batch 16384 --logits-chunk 4096 \
      --data "$data" --task "$task" --output "$output/$family/$task" \
      --models teacher="data/models/olmo-$family" transfer="$scratch/$family" recomputed="$scratch/$family-own"
  done
  .venv/bin/python scripts/specialist_transfer_generation.py --domain "$family" \
    --teacher "data/models/olmo-$family" --student "$scratch/$family" \
    --data "$scratch/diagnostics_data" --output "$output/$family/generation" --device cuda:0
  .venv/bin/python scripts/specialist_direct_generation.py --domain "$family" \
    --teacher "data/models/olmo-$family" --student "$scratch/$family" \
    --data "$scratch/diagnostics_data" --output "$output/$family/direct" --device cuda:0
done

.venv/bin/python scripts/specialist_code_completion.py --teacher data/models/olmo-code \
  --student "$scratch/code" --data "$scratch/diagnostics_data" --output "$output/code/completion"
.venv/bin/python scripts/specialist_math_choices.py --teacher data/models/olmo-math \
  --student "$scratch/math" --data "$scratch/diagnostics_data" --output "$output/math/choice"
.venv/bin/python scripts/specialist_math_long.py --teacher data/models/olmo-math \
  --student "$scratch/math" --data "$scratch/diagnostics_data" --output "$output/math/long"
```
