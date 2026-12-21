# Code3.1 中间算术分岔的只读可行性检验

从原 Code3.1 出发，测试 Math3.1 能否通过少量确证的推导中间分岔提供可写入原权重的纠错信号。72 道筛选题只得到 2 个满足“Code3.1 未完整答对、Math3.1 自然答对且明确写出最终值”的题，均没有在同一前缀上形成预设的相反数字偏好。有效构造点为 0，低于预先要求的 3。没有进行权重写回、生成候选或使用正式测试。

## 筛选与固定口径

- 从 GSM8K 官方训练划分的 7,473 条中，固定哈希选择 72 条。入围要求至少三处可复算参考等式、标准提示不超过 160 词元，并排除与已登记的旧正式、旧诊断、保留题和已设新题共享连续 8 词片段的题。官方 GSM8K 测试与 HumanEval 的旧问题只用于去重，训练题的作者参考解用于筛选题型。其标准答案用于自然轨迹评分，并从局部数字改写中排除。
- 另写 8 道可执行程序作保护池。独立编写两组各 12 道算术题与 6 道 Python 函数补全题。后一组仅验证自然教师基线和已锁定候选。提示来自原协议的数学模板和裸 Python 函数签名，Math/Code 上限 512/384，固定贪心、分层 RoPE、原数值评分和执行器。冻结前逐条核对共同 tokenizer 与 Code3.1、Math3.1 原生 tokenizer 的提示 ID，三者一致。
- Code3.1 先生成筛选题和保护程序。只在 Code3.1 未得到非截断正确数值的筛选题上生成 Math3.1。筛选成本含两臂 12,529 个输入词元和 47,008 个输出词元，单独计入，不与闭式拟合假设的 2,048 词元上限混记。

| 自然生成 | 评测数 | 数值正确 | 完整正确 | 截断 |
|---|---:|---:|---:|---:|
| Code3.1 全部筛选数学题 | 72 | 45 | 38 | 31 |
| Math3.1 仅 Code3.1 未完整正确的题 | 34 | 9 | 2 | 32 |

“完整正确”要求原数值评分正确且未达到词元上限。两道 Math3.1 完整正确的题均有保守识别器可确认的明确最终值。其余 7 道 Math3.1 数值正确题均截断，留作截断统计。Code3.1 的 8 道程序保护题中 7 道通过独立执行。

## 写回之前的证据

优先在 Code3.1 的自然续写中找可复算却写错的中间等式。要求局部真值和错误值均与全题最终值不同、分岔距输出结束至少 16 个词元，且正确与错误的两个整数各占一个词元并共享同一原样前缀。只在这类具备双教师反向偏好的题不足三道时，允许在对应 Math3.1 真正生成的正确等式前缀上，检验 Code3.1 是否偏好错误整数而 Math3.1 偏好等式真值。两个方向均要求正确或错误词元为本臂 top-1，并领先另一词元至少 0.125 logit。

Code3.1 自然轨迹中合格的中间错等式为 0，来自 Math3.1 的可比较中间等式有 2。两个前缀合计 982 词元。执行成功的四条 Code 程序和三条严格完整的 Code 数学自然轨迹共 893 个保护词元。参考原生 BF16 前向复现了其中 482/483 个已生成续写词元。

补跑原前缀的只读核验显示，两侧都已把正确词元排第一。`7+4=11` 的正确数字相对第二名在 Code、Math 分别领先 14.17、14.63 logits。`440−39=401` 分别领先 7.80、7.47 logits。供体整题完成得更好与这两个局部数字决策同时成立。证据只定位到分岔之外，尚不足以判断差异来自如何走到等式、前后条件的推导，还是何时给出终稿。

如能取得三道合格题，预先规定的最小范数闭式映射只修改既有的局部正确数值与竞争数值的输出行。用原 Code3.1 自然成功轨迹的隐藏向量张成保护子空间，从各分岔使用的隐藏向量中投影去除该子空间，再以行差的带符号 Gram 解岭回归。原模型 7,298,011,136 参数，现有矩阵形状和终止词元均固定。正向计算需至少让两道构造题的精确 BF16 输出翻转，并保持保护轨迹可复现的自然 top-1。负向镜像按同一组选定行匹配实际 BF16 平方位移，容许相对差不超过 1%。本轮未达数据支持门槛，保留为尚未经过实体评测的假设。

## 新题的教师基线

| 组别 | 教师 | 数值正确 / 12 | 完整且明确最终值 / 12 | 截断 / 12 | 程序执行通过 / 6 |
|---|---|---:|---:|---:|---:|
| 开发 | Code3.1 | 7 | 3 | 9 | 4 |
| 开发 | Math3.1 | 8 | 3 | 9 | 4 |
| 独立 | Code3.1 | 8 | 7 | 5 | 4 |
| 独立 | Math3.1 | 6 | 4 | 8 | 4 |

Math3.1 相对 Code3.1 在开发组的完整且明确最终值胜负为 2 比 2，差值 0 个百分点，逐题配对 bootstrap 95% 区间为 [−33.33, +33.33] 个百分点。独立组为 0 比 3，差值 −25 个百分点，区间为 [−50, 0]。独立组三道失去严格正确的题全部由 Code3.1 非截断变为 Math3.1 截断。程序两组内各自均为相同的四道通过。样本量只支持这小组的行为归因，代码区间 [0, 0] 仅是这六道逐题结果完全一致造成的样本内自助法结果。

## 复现

共同协议 SHA-256 为 `b51e9914b46ed6a41b21ce0837aeb8b40ae2d513d01e6850a8a9005fee9e4342`，构造规则为 `cc0e21fdb546a20ab77fc018c550e974a5b496165a9ded70b8c6ffe650bab555`。Code3.1 官方 revision 为 `1ca3bb30f0e51b7ef05f7d0fefcf0e6b14eefc90`，Math3.1 为 `364820b002fc8e81d11a81c7fc9dd6b49c83cd05`，本地 `source.json` 以及 tokenizer 均写入锁文件。筛选 Code 和 Math 逐题原始轨迹 SHA-256 分别为 `7709e33a94bbbe010b77d34a80215cba1cb9f4a099d1ec7ba014f2a8036b339a` 与 `833b82d0c6e773a3a8cbd0836e0a6a6b9cf1bbb929bf9d67916a9fd0c2161c13`。

[构造和评测配置](../../configs/code31_intermediate_repair.json) · [协议锁（公开摘要）](code31_intermediate_repair_lock.public.json) · [构造锁](code31_intermediate_repair_fit_lock.json) · [可行性记录](code31_intermediate_repair_fit.json) · [精确前缀复查](code31_intermediate_repair_prefix_audit.json) · [新题配对评分](code31_intermediate_repair_scores.json)

```bash
export PYTHONPATH=src:.
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
.venv/bin/python scripts/code31_intermediate_repair.py freeze
.venv/bin/python scripts/fit_code31_intermediate_repair.py freeze
.venv/bin/python scripts/code31_intermediate_repair.py discovery olmo-code31 --device cuda:4
.venv/bin/python scripts/code31_intermediate_repair.py discovery olmo-math31 --device cuda:4
.venv/bin/python scripts/fit_code31_intermediate_repair.py fit --device cuda:4
for group in development independent; do
    for teacher in olmo-code31 olmo-math31; do
        .venv/bin/python scripts/code31_intermediate_repair.py "$group" "$teacher" --device cuda:4
    done
done
.venv/bin/python scripts/score_code31_intermediate_repair.py audit --device cuda:4
.venv/bin/python scripts/score_code31_intermediate_repair.py score
```
