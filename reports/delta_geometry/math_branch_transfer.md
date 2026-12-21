# 把 Math 的早期算术分支折入 Code 的最后一层

固定宽度的通道移植有 108 道 GSM8K 从正确变错，其中 80 道在出现正确答案前已偏离原 Code 轨迹。只拟合结束语也没有提高独立集上的非截断正确数。本轮取生成中可验算的算式，检验在出现错误前直接移动下一词元的分支优势。[正式错误归因](math_code_channel_formal_mechanism.md) · [先前的结束阶段折叠](math_phase_svamp.md)

## 构造与控制

用 18 道新编算术题分别取得 Code 与 Math3.1 的真实贪心生成。按前 144 个输出词元找算式，验证等号左侧与金标中间量或最终答案的关系，并检查重新分词后的分支位置确实落在原生成路径。另加入两种运算表达式在第一个不同词元处的人工对照。构造、20 道独立算术和 8 道独立程序均在生成前冻结。与先前 GSM8K、程序题和 SVAMP 的规范化八词串交集均为零。独立算术多与构造题共享运算模板，测的是换数和换场景后的近迁移。代码沿用自然提示，由执行器核对真实断言。[题目与金标](../../configs/math_branch_transfer.json) · [词元与评测协议（公开摘要）](math_branch_transfer_lock.public.json)

两位教师的短生成消耗 11,394 个模型输入词元。按固定预算回放 16 个词元分支，消耗 4,414 个词元，另用 540 个 Code 程序与算术提示词元保护现有输出。全部构造合计 **16,348** 个输入词元。16 个分支含 5 个原 Math 正确等式和 11 个人工对照表达式。该解析与预算下没有找到符合条件的原 Code 错误等式。

16 个分支中只有 **3 个**满足 Math 认定正确词元且比 Code 多支持至少 0.125 logit，其中一个来自 Math 的原生算式，两个来自人工表达式。原 Code 在这三个位置也已偏向正确词元。两种实体均只改最后一层 down 矩阵。RMSNorm 的雅可比把词元分差映回原下投影输出，样本 Gram 的逐元素乘积同时保留输入键与输出方向的耦合，求解时投影掉 Code 的保护方向。最终权重写回原 BF16 矩阵，实体参数量保持 7,298,011,136，其他 354 个张量逐位比对。[闭式求解、保护空间与导出](../../scripts/math_branch_transfer.py)

教师臂使用三处 Math 对 Code 的分差，正确词元对照在相同三个位置只使用正确标签相对原模型的压力。两臂的 BF16 实际变动范数均约为 **0.0245561**。教师臂三处分差分别由 **1.688、12.047、0.625** 升到 **1.844、12.391、0.688**。对照分别变为 **1.719、12.031、0.828**。闭式编辑在现成前缀上把分差往指定方向推了一部分。所有三个位置在编辑前已经支持正确词元，因此这些分差的变动不足以证明修正了原 Code 的错误选择。[选中与被拒绝的分支、实测分差和保护漂移（公开摘要）](math_branch_transfer_fit.public.json)

## 自由生成结果

| 固定指标 | Code | Math3.1 | 教师分差 | 正确词元对照 |
| --- | ---: | ---: | ---: | ---: |
| 数字正确 / 20 | 13 | 11 | 13 | 13 |
| 非截断数字正确 / 20 | 8 | 6 | 8 | 8 |
| 程序执行通过 / 8 | 3 | 2 | 3 | 3 |

两份等参改动各有 **27/28** 条输出逐字复现 Code，改变的是不同的数学题。教师臂在折扣题得出正确结果后少生成了 77 个词元，非截断和正确标记维持。正确词元对照的另一道题仍到长度上限，数字判分不变。两份实体的全部通过集合与原 Code 一致，未达到正式晋级条件。[评分、区间与原始输出指纹](math_branch_transfer_scores.json)

20 道算术金标及 8 道程序的 24 个断言已用独立实现复核。两道算术题的措辞允许不同解读，题 0 的旗帜送达位置未明确，题 13 的转运物品没有明确写成原来同批。两位教师也都在这两题反复检查题意。两位教师分别有 12、14 道数学触顶，若模型正确推导后再次复核，固定评分器可能选到后续的其他数字。成绩保留冻结口径，主要用于比较同一题上等参改动带来的变化。

## 复现

~~~bash
export PYTHONPATH=src:. OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
.venv/bin/python -m scripts.math_branch_protocol freeze
for arm in code math31; do
  .venv/bin/python -m scripts.math_branch_protocol trace "$arm" --device cuda:5
  .venv/bin/python -m scripts.math_branch_protocol assess "$arm" --device cuda:5
done
.venv/bin/python -m scripts.math_branch_transfer construct --device cuda:5
for arm in donor label; do
  .venv/bin/python -m scripts.math_branch_protocol assess "$arm" --device cuda:5
done
.venv/bin/python -m scripts.math_branch_transfer summarize
~~~
