# 紧凑 OLMo 的分岔监督与输出权重实验

只写回两条因果分岔对应的四个输出行，实际改动救回了两道拟合题中的一道。48 道独立盲测上，原紧凑、定向写回及同剂量随机对照均通过 **10/48**，三者的续写词元和判分逐题相同。全尺寸融合通过 **11/48**。这次物理修补提供了可执行的局部结果，目前没有观察到跨题迁移。[盲测配对](scores.json) · [自由续写轨迹核验](trajectory_audit.json)

已冻结 **96 道拟合、48 道盲测**，均为 APPS 作者链接的官方 `train` 快照中 Python 入门级可调用函数题。144 道各有不同的原始题目 URL。使用官方函数名、实际参考解、官方输入及预期输出。原始实现经过有限的 AST 整理，变为可接在公开函数签名后的自包含函数体。每题采纳 **3–6 条**原断言输入输出，全部 **682 条**均回溯核对到固定上游的题号及测试索引。隔离执行器独立复跑 **144 份**参考，全部通过。题目选择与参考核验阶段均没有模型生成、模型分数或 GPU 调用。[冻结题集（公开摘要）](cohorts.public.json) · [来源与选样回执（公开摘要）](dataset_receipt.public.json) · [上游断言对应核验](assertion_provenance_audit.json) · [隔离执行复跑](reference_replay.json) · [APPS 官方仓库](https://github.com/hendrycks/apps) · [固定作者镜像快照](https://huggingface.co/datasets/codeparrot/apps/blob/21e74ddf8de1a21436da12e3e653065c5213e9d1/train.jsonl)

## 同题排除与测试口径

固定快照 `21e74ddf8de1a21436da12e3e653065c5213e9d1` 共 5,000 条。去重参照包括完整 MBPP 官方文件、项目所用 HumanEval 和已缓存的 Python LBPP，以及此前配置和研究回执中登记的题面。共核对 **156 份**含题面或 APPS ID 的历史输入，提取 **6,659** 个规范化题面或题面变体。按规范化整题、数字屏蔽整题及至少两个共同连续八词组排除；集合内另按题目 URL 排除。此前 MBPP 训练文件中至少 248/374 道已在历史题面或 ID 中找到，剩余不足 144 道，因此新题只来自 APPS。盲测意指对本次拟合独立的冻结分组。两组都取自 APPS 的训练发布，公开题在模型预训练中的暴露未知。[样本与历史来源清单（公开摘要）](dataset_receipt.public.json) · [MBPP 官方分组说明](https://github.com/google-research/google-research/tree/master/mbpp)

模型只接收 `prompt`，即省略例题的题意注释与公开函数签名。组装时排除前两个官方测试与在原题面直接出现的函数调用，再按固定散列取其余合格的官方输入。`tests` 中每项为可单独执行的多行断言，不加进提示。测试使用简单可序列化的参数和返回值；保留 APPS 顶层元组转列表及单元素备选的可复核口径。这里使用固定子集，而整套 APPS 官方评分包含额外题型及返回值处理。[官方评测实现](https://github.com/hendrycks/apps/blob/main/eval/testing_util.py)

| 分组 | 题数 | 隐藏断言 | 提示词元中位数 / 最大 | 参考续写词元中位数 / 最大 |
| --- | ---: | ---: | ---: | ---: |
| 拟合 | 96 | 467 | 77 / 229 | 33.5 / 107 |
| 盲测 | 48 | 215 | 115.5 / 230 | 27.5 / 145 |

最终分组由单独的固定散列决定，没有按提示长度分层，盲测题面中位长度较长。`reference_completion` 保留缩进，已验证 `reference == prompt + reference_completion`。数据中同时保留盲测参考与测试，执行方应按冻结分组使用，分岔选择只读取 `fit`。完整数据 SHA-256 为 `3d5380a250a73674011a75a17d162e558a593239971d117ebfe1e2f9464058c0`。[字段和题集（公开摘要）](cohorts.public.json)

## 复跑参考核验

```bash
export PYTHONPATH=src:scripts:. TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/prepare_olmo31_branch_supervision.py verify
```

组装脚本读取回执中记录的历史输入，并在写出之前执行参考解。冻结后重复验证可直接复用题集；源快照下载地址和字节哈希见回执。[组装与复核入口](../../../../../../../../scripts/prepare_olmo31_branch_supervision.py)

## 从实际分岔定位权重改动

对照使用已经冻结的全尺寸融合和 4.951% 减参实体。两份权重在 96 道拟合题上分别通过 **25 道和 23 道**，双过 21 道。全尺寸独有的 4 道中，3 道在前 96 词元均产生普通分歧词元，另 1 道只差结束或长度。在前缀相同处强制任一模型的首分歧词元，再让同一紧凑模型按剩余预算继续写。全尺寸分支通过 **2/3**，原紧凑分支通过 **0/3**。参考分支的两个短前缀自己均通不过测试，两个分岔的目标词元原本都排第二。救回的两道里，原分支有一道逐词复现原紧凑续写，另一道续写不同且依旧失败。[冻结协议](protocol.json) · [逐题分岔与原轨迹复查](fit_probe.json)

对这两个状态取 LM Head 输入，投影到 256 维数学保护子空间的正交补，解两个下一词元分差的最小范数问题。修改落入 **4 个**输出行、**7,493 个** BF16 元素。单行实际相对 L2 改动最多 **0.368%**。两处目标相对原选分差由 **−0.21875、−0.3125** 变为 **+0.03125、+0.10156**，均升到首选。随机方向对照使用相同的四行与保护子空间，写回实际总平方位移相差 **0.0075%**，两处均未升到首选。

数学影子的 **128 个**位置，两份写回权重均保持原模型的第一选项，NLL 变化约 **−0.00000048 nat**。BF16 舍入后定向更新在保护子空间中的相对投影范数为 **12.7%**，保护效果以实际数学 logits 为准。保存后逐张量比较，两个实体各为 **6,936,719,360** 参数，原分词器、有效配置及输出头之外的权重数据相同。[数学影子及写回量](fit_probe.json) · [两份实体及逐张量核验](checkpoints.json)

重新装载检查点，原紧凑、定向、随机对照在两道已参与分岔拟合的任务上自由续写分别通过 **0、1、0 道**。救回的任务首个变化就是预登记的第 **20** 个词元，之前词元全部相同，实际采用了选定的目标词元。48 道盲测里，定向结果相对完整融合少 **1 道**，差 **−2.08 个百分点［−6.25, 0.00］**。与原紧凑和随机对照逐题完全相同，因此这批样本上相应的配对区间退化为零。[拟合题自由续写（公开摘要）](postfit_execution.public.json) · [盲测逐题得分](scores.json) · [轨迹复算](trajectory_audit.json)

## 复跑权重实验

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
runner=scripts.eval_olmo31_sparse_branch_repair
.venv/bin/python -m "$runner" freeze
.venv/bin/python -m "$runner" run fit compact cuda:0
.venv/bin/python -m "$runner" run fit dense cuda:0
.venv/bin/python -m "$runner" forks cuda:0
.venv/bin/python -m scripts.fit_olmo31_sparse_branch_repair cuda:0
for role in compact dense repair control; do
    .venv/bin/python -m "$runner" run blind "$role" cuda:0
done
.venv/bin/python -m "$runner" report
```
