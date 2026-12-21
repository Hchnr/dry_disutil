# TF-OPD 的新版等参少样本对照

使用同底座的 OLMo 3.1 Code 和 Math 两位教师构造 **7,298,011,136 参数的 BF16 学生**。同时保留两位完整教师，并用全部参数的固定 50/50 直接插值作同参、零构造样本对照。候选沿用 TF-OPD 的等权输入二阶矩、0.9 相关系数、四组层输入及独立输出头。嵌入和 RMS 增益合并为 `Math + Code − Base`。直接插值对所有张量统一取中点，两种方案各只做一次最终 BF16 舍入。[官方方法](https://arxiv.org/html/2610.22236v2) · [Code 3.1 固定权重](https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Code/tree/1ca3bb30f0e51b7ef05f7d0fefcf0e6b14eefc90) · [Math 3.1 固定权重](https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Math/tree/364820b002fc8e81d11a81c7fc9dd6b49c83cd05) · [构造及开发锁（公开摘要）](plan.public.json)

与原论文使用同一对 3.1 教师。原论文的保留轨迹为 175 条数学和 92 条代码，评测精度为 FP16。本轮为项目的 10 条 BF16 少样本实体对照。旧版项目对照使用 OLMo 3 Code，教师版本和开发题与本轮均有差别。[论文实验与实现细节](https://arxiv.org/html/2610.22236v2) · [项目旧版 TF-OPD 对照](../tf_opd_low_data/README.md)

## 独立开发实测

| 指标 | Code 3.1 | Math 3.1 | 50/50 直接插值 | 新版 TF-OPD |
| --- | ---: | ---: | ---: | ---: |
| SVAMP 原数字正确 / 48 | 38 | 32 | 37 | 33 |
| SVAMP 未截断正确 / 48 | 34 | 27 | 31 | 30 |
| MBPP 执行通过 / 32 | 17 | 16 | 15 | 17 |
| 原数字与代码等权宏分 | 66.15% | 58.33% | 61.98% | 60.94% |
| 未截断数学与代码等权宏分 | 61.98% | 53.13% | 55.73% | 57.81% |

TF-OPD 的原数字和未截断宏分分别低于最强教师 **5.21、4.17 个百分点**，按任务分别重采样并取每次较强教师的配对 95% 区间为 **［−12.50, +1.56］、［−11.98, +3.13］**。相对 Code 3.1，原数字新增 2 道、丢 7 道，代码新增和丢失各 1 道。它保住 Code 的代码通过总数，数学与宏分未达预定晋级要求。[四臂配对分数和预锁门槛判定](scores.json)

相对同参直接插值，TF-OPD 保住原 15 道代码并多执行通过 2 道，同时失去 4 道原数字正确，没有新增数字正确题。原数字宏分差为 **−1.04 个百分点［−6.77, +4.69］**，未截断宏分差为 **+2.08［−4.69, +8.85］**。这次表现为在数学和代码之间改变得失，两项宏分的区间均跨零。原全量 GSM8K、HumanEval 和旧 88 道题留给通过开发门槛的候选。Code 3.1 原生逐题（本地文件 `results/ifeval_fusion/tf_opd_code31_reference/develop_code.json`） · Math 3.1 原生逐题（本地文件 `results/ifeval_fusion/tf_opd_code31_reference/develop_math31.json`） · 直接插值原生逐题（本地文件 `results/ifeval_fusion/tf_opd_code31_reference/develop_half.json`） · TF-OPD 原生逐题（本地文件 `results/ifeval_fusion/tf_opd_code31_reference/develop_tf_opd.json`）

## 构造来源与开发题

仅从 GSM8K 官方训练题和 MBPP 原始训练编号 601–974 中各选 16 道。按事先冻结的哈希顺序各贪心生成一次。数学只取数字正确且真实以 EOS 结束的续写，代码只取未触顶且用全部三个官方断言二次执行通过的词元前缀。每域最多保留前六条，少于四条终止。题库与 GSM8K 测试、GSM1k 全部原题、正式 HumanEval、旧 88 道题及既往锁定题目做了规范化全文、数字掩码全文和连续八词筛查。先锁构造和评分，再运行教师和候选。[官方 GSM8K 训练版](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) · [官方 MBPP 数据](https://huggingface.co/datasets/google-research-datasets/mbpp) · [所有构造题与指纹（公开摘要）](plan.public.json)

首轮精确前缀检查只接收三条代码。训练题 682 的第 28 个原生词元同时含末尾闭括号和三次换行，评分截到下一行 `print` 前时多去掉了一个换行，导致逐字截取退回到闭括号前。新回执允许精确词元前缀相对评分片段多出纯尾随空白，并重跑全部三个断言。该题通过，其他九条选中轨迹逐值保持原样。此次修改只解决截断边界，无新增教师采样，原四条下限维持。[原失败回执（公开摘要）](fit.public.json) · [修复后构造锁（公开摘要）](fit_verified.public.json) · [边界处理](../../../scripts/tf_opd_code31_boundary_fix.py)

| 教师 | 筛查条数 | 筛查提示词元 | 筛查生成词元 | 合格条数 | 保留条数 | 回放提示词元 | 回放续写词元 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Math 3.1 | 16 | 1,656 | 7,086 | 8 | 6 | 572 | 2,415 |
| Code 3.1 | 16 | 780 | 2,912 | 4 | 4 | 230 | 411 |
| 合计 | 32 | 2,436 | 9,998 | 12 | 10 | 802 | 2,826 |

筛查使用 2,436 个提示词元并生成 9,998 个续写词元，另有 8 次记录的 EOS 事件。闭式构造实际用 **3,628 个输入词元、10 次无填充前向、零次反向**。各域 Gram 先按本域回放词元数归一化，再等权合并。筛查词元与回放词元是两个计算口径，同一词元可在两步中复用。直接插值的构造只读权重。数学原始筛查（本地文件 `results/ifeval_fusion/tf_opd_code31_reference/trace_math31.json`） · 代码原始筛查（本地文件 `results/ifeval_fusion/tf_opd_code31_reference/trace_code.json`） · [直接插值实体收据](half.json)

两片并行构造分别耗时 106.6 和 111.8 秒，PyTorch 活跃分配峰值约 2.00 GiB，计时含本地读写，另计教师前向。129 组统计覆盖 225 张权重，检查的首分块最大相对方程残差为 **1.11 × 10⁻¹²**。相对基座的融合增量在写成 BF16 前后方向余弦为 **0.92541**。舍入残差平方和相对双精度融合增量能量为 **15.44%**，gate/up 约 **24.85%/24.86%**，注意力 O 投影为 **7.08%**。这给出了舍入影响的权重尺度，生成实验只有一个存储精度。[新版 TF-OPD 实体收据](tf_opd.json)

开发比较用 48 道未评过的 SVAMP 与 32 道 MBPP 官方验证题，均与构造题保持同样的隔离。数学标签与原作者算式核对，代码参考先独立执行。筛查时原 ASDiv 多步候选池已经没有符合历史隔离条件的新题，正式预锁在任何模型生成前使用 SVAMP。四个模型使用相同的原生分层 RoPE、Code 3.1 普通词元坐标、BF16 贪心、数学 512 和代码 384 词元上限。普通提示在两位教师分词器中逐条一致，排除了 11 个保留别名号。晋级要求是数学原数字和未截断正确数超过 Code 3.1，代码执行通过数至少相当，两个领域的等权宏分超过两位教师和直接插值。[SVAMP 固定发布](https://github.com/arkilpatel/SVAMP/tree/78e727689e1c1bebfc4be39c446898e8e10b0518) · [资格与逐题锁（公开摘要）](plan.public.json)

另启动一组少样本方法间的正式同题对照。把已经固定的 10 条轨迹 TF-OPD 实体逐值打包为相同权重，继承低频倒数增益实体在 1,319 道 GSM8K 与 164 道 HumanEval 上的实际提示、原生 BF16 解码与评分协议。既有开发门槛不变，本次额外运行提供项目同题方法参照。 [正式方法对照与复跑](formal_reference/README.md)

## 复跑

在仓库根目录依次冻结候选、生成训练续写、冻结通过的词元、采集二阶矩、求解并导出。教师的两组轨迹、输入采集及权重分片均可在设备租约下并行。`half` 可在 CPU 上单独运行。

```bash
export PYTHONPATH=src:.
export HF_HUB_OFFLINE=1
.venv/bin/python scripts/tf_opd_code31_reference.py freeze
flock -n /tmp/dry_disutil_20261218/cuda2.lease .venv/bin/python scripts/tf_opd_code31_reference.py trace --role math31 --device cuda:2
flock -n /tmp/dry_disutil_20261218/cuda3.lease .venv/bin/python scripts/tf_opd_code31_reference.py trace --role code --device cuda:3
.venv/bin/python scripts/tf_opd_code31_reference.py fit  # 记录原边界错误后达到的三条代码，返回非零
.venv/bin/python scripts/tf_opd_code31_boundary_fix.py fit
flock -n /tmp/dry_disutil_20261218/cuda2.lease .venv/bin/python scripts/tf_opd_code31_boundary_fix.py capture --role math31 --device cuda:2
flock -n /tmp/dry_disutil_20261218/cuda3.lease .venv/bin/python scripts/tf_opd_code31_boundary_fix.py capture --role code --device cuda:3
flock -n /tmp/dry_disutil_20261218/cuda2.lease .venv/bin/python scripts/tf_opd_code31_boundary_fix.py part --part 0 --device cuda:2
flock -n /tmp/dry_disutil_20261218/cuda3.lease .venv/bin/python scripts/tf_opd_code31_boundary_fix.py part --part 1 --device cuda:3
.venv/bin/python scripts/tf_opd_code31_boundary_fix.py join
.venv/bin/python scripts/tf_opd_code31_reference.py half
for role in code math31 tf_opd half; do
  flock -n /tmp/dry_disutil_20261218/cuda2.lease .venv/bin/python scripts/tf_opd_code31_reference.py develop --role "$role" --device cuda:2
done
.venv/bin/python scripts/tf_opd_code31_boundary_fix.py score
```
