# 只从实际可执行的教师轨迹学习 Q/K

上一轮 Q/K 学到了 Code 的正确实现，也逐字继承过它的错误实现。这个实验先确认 Code 的真实输出能执行，再更新 Math3.1。数学保护同样从原 Math 自己自然生成的正确完成轨迹取样。写回的模型和交叉熵对照均保留原来 **7,298,011,136** 个参数。[前一轮正反迁移](math_qk_teacher_transfer.md)

## 预冻结筛选与验证

共新编 54 道筛选题，其中无函数首行和已给签名的程序各 20 道，算术 14 道。筛选与另行冻结的开发 22 道、独立 22 道分开。两份评测各含 12 道算术和 10 道程序，程序两种形式各五道。六组旧新和同轮分割碰撞检查的规范化完整文本、嵌入或连续八词重合均为零。自由生成使用先前锁定的分层 RoPE、原停止和执行器，以及 512/384 输出词元限制。[所有新题、源文件指纹和晋级门槛（公开摘要）](math_qk_verified_transfer_lock.public.json)

程序筛选要求 Code 自己产生的续写不触顶且通过全部断言，Math 在完全同提示下失败，双方有一个真正发出的首个分歧词元。用于拟合的代码截在原执行器取源的位置，并对截短后的实际词元前缀重跑断言。未通过的续写只提供首分歧处的反选词元。重复示例且未进入函数的负例单独计数。数学筛选只收原 Math 自己原数字正确且非截断的自由轨迹，在自然结束的状态也保持原 Math 的概率分布。筛选优先满足两组程序各两条、数学三条的最低要求，按路径长和稳定题号决定先后，可在 **2,048** 个真实输入词元内扩充到三条、三条和五条。筛选生成消耗另行统计。[筛选记录和接受轨迹（公开摘要）](math_qk_verified_transfer_selection.public.json)

优化沿用原生 Math3.1 的第 5、11、17、23 层。各训一对秩 8 Q/K 更新，程序首次分歧用固定余量的正负选择损失，真实可执行函数另有参考交叉熵，数学保留权重为 2。教师臂额外匹配真实 Code 的前 64 项加剩余概率质量。两个候选使用完全相同的代码和自然数学轨迹，匹配各矩阵写入 BF16 后的平方位移。部署只使用合入原矩阵的权重。已见的旧筛选、开发和测试输出均不进入这轮参数构造。[实体脚本](../../scripts/math_qk_verified_transfer.py)

| 筛选类型 | 原 Math 正确 | 原 Code 正确 | 满足拟合条件 | 计入拟合 |
| --- | ---: | ---: | ---: | ---: |
| 自然程序 / 20 | 3 | 5 | 3 | 3 |
| 已给签名程序 / 20 | 10 | 13 | 4 | 3 |
| 算术 / 14 | 10 | 仅用 Math 轨迹 | 9 | 3 |

三组共计 **1,681** 个真实输入词元，自然程序 287、已给签名程序 211、自然算术 1,183。算术轨迹各在生成 279、325、325 个词元后停止。三个自然程序的原 Math 输出均未在执行器截取的范围内越过例子进入预期函数，首个被选择的不同词元分别出现在原提示之后第 **0、14、27** 个位置。第一题真实候选词元是 `def`，Math 的真实拒选词元是 `#`。其他争议点也包含参数、表达式或数值差异。筛选另消耗 94 条实际生成、4,604 个提示词元和 12,496 个输出词元。九条通过筛选的实际轨迹均按原生分词重跑判据，并逐条验证通过。[筛选明细与每个实际分歧词元（公开摘要）](math_qk_verified_transfer_selection.public.json)

## 自然轨迹上学到的局部效果

自然程序、已给签名程序、自然算术分别抽取 56、49、315 个实际预测位置。教师臂在训练首分歧上将 Code 真实词元相对 Math 拒选词元的平均优势从 **−0.243→+3.172** 和 **−0.122→+3.844**。同一批正确轨迹与拒选位置的交叉熵臂提高到 **+4.480** 和 **+4.198**。两个模型都能在拟合样本上提高分歧词元的优势。

两个候选八张 BF16 权重的实际总平方位移为 **18.47401** 和 **18.47277**，相差 **0.0067%**，单张最大偏差为 0.039%。实际改变 123,953,478 和 124,279,385 个坐标。对应更新方向的余弦落在 0.833–0.948。两者最终的算术保护损失分别为 0.000352 和 0.000480。数学保护还随每条自然轨迹储存一个用于索引停止状态分布的占位词元，该位置只使用原 Math 的软分布监督，占位 ID 本身不当作正确答案。[逐矩阵能量、方向与训练损失](math_qk_verified_transfer_fit.json)

## 新题上的自然执行与完成

| 指标 | 原 Math3.1 | 原 Code | 经过验证的教师分布 | 同剂量交叉熵 |
| --- | ---: | ---: | ---: | ---: |
| 开发数学原数字 / 12 | 8 | 7 | 7 | 7 |
| 开发数学非截断正确 / 12 | 6 | 6 | 5 | 6 |
| 开发自然程序执行 / 5 | 2 | 2 | 1 | 1 |
| 开发已给签名程序执行 / 5 | 3 | 3 | 2 | 2 |
| 独立数学原数字 / 12 | 6 | 8 | 9 | 5 |
| 独立数学非截断正确 / 12 | 4 | 6 | 4 | 3 |
| 独立自然程序执行 / 5 | 1 | 1 | 1 | 0 |
| 独立已给签名程序执行 / 5 | 3 | 3 | 3 | 3 |

开发中教师臂和同剂量对照丢的是相同两道程序。自然程序 `dove-bricks` 从 Math 可执行的函数退化为例子注释早停。已给签名的 `harvest-dowel` 两臂都写出了函数体并在执行时答错。教师臂开发代码合计相对 Math 差 **−20 个百分点，题级配对 95% 区间 [−50, 0]**。独立组教师臂和两位原教师的四道通过集合逐题相同，同剂量臂少一道。通过筛选的教师自然续写确实比锚点更好，权重编辑仍未通过冻结的新题晋级条件。[完整逐题、置信区间和生成回执](math_qk_verified_transfer_scores.json)

独立数学原数字的三道新增中，`quay-shifts` 新增一次正确自然停止，`orchid-carriers` 和 `pepper-sign` 两题在原 Math 与候选上都触顶，并且双方文本都已经给出可验算等式或明确正确数值。后两题的变化只体现在原提取器最后取到正确数值。另有 `raven-numbers` 从 Math 的正确自然停止变成候选原答案正确但触顶，抵消新增的自然定稿。因此原数字从 6/12 到 9/12 的同时，非截断正确仍为 4/12。[相同轨迹判分与停止记录](math_qk_verified_transfer_scores.json) · [可验算数值证据规则](../../scripts/math_natural_finalization.py)

## 在参与拟合的提示上重新自由生成

训练轨迹的首分歧优势提高之后，用同一批九个原提示让实体重新贪心生成。两臂六道程序的文本全部逐字相同。两者都比原 Math 多通过 **3/3** 道已给签名程序，但各只恢复 **1/3** 道自然程序。三条 Math 保护轨迹在两臂都正确自然完成。

唯一恢复的自然程序 `teal-tongues` 在第一个生成词元就是 `def` 与 `#` 的分歧，两臂都逐字复现了 Code 的正确实现。另两题的实测分歧发生在初始例子内部。两份候选在 `jasper-counts` 已改出和 Code 一致的首个例子期望值，下一段仍继续写例子后触发早停。这两题说明在已见的固定前缀上提高正确词元优势，模型在后续自由生成中仍可能无法跨过函数入口。该重放用于解释拟合内的行为。[九条提示的重放回执](math_qk_verified_fit_replay.json)

## 复现

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.math_qk_verified_transfer freeze
for name in olmo-math31 olmo-code; do
  .venv/bin/python -m scripts.math_qk_verified_transfer screen "$name" --device cuda:4
done
.venv/bin/python -m scripts.math_qk_verified_transfer select
.venv/bin/python -m scripts.math_qk_verified_transfer construct --device cuda:4
for name in olmo-math31 olmo-code math31-code-qk-verified math31-code-qk-verified-ce; do
  .venv/bin/python -m scripts.math_qk_verified_transfer evaluate "$name" --device cuda:4
done
.venv/bin/python -m scripts.audit_math_qk_verified_replay aggregate
for name in math31-code-qk-verified math31-code-qk-verified-ce; do
  .venv/bin/python -m scripts.audit_math_qk_verified_replay replay "$name" --device cuda:4
done
.venv/bin/python -m scripts.audit_math_qk_verified_replay summarize
~~~

两份权重在 `/tmp/dry_disutil_20261218/math_qk_verified_transfer/`。筛选、自然评估、训练提示重放的 94、176、18 条真实输出位于 `results/ifeval_fusion/math_qk_verified_transfer/`。汇总入口复用先前评分器，传入本轮只读锁的快照以避免解析前序锁时的递归调用，保留冻结生成器的原有文件指纹。[汇总与重放入口](../../scripts/audit_math_qk_verified_replay.py)
