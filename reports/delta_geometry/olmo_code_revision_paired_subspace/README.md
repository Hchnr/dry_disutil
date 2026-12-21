# 用旧版 Code 的真实成功路径筛选一维更新

新版 Code 3.1 与旧版 Code 在同题上各有独有正确。上一轮把旧版所有独有 BF16 坐标复制到新版中，实际写入平方位移 12.83，未通过独立筛查。本轮以新版权重为锚，只改第 32 层 FFN 下投影。候选和对照均为 **7,298,011,136 参数**，使用保留相同输出方向的等实际 BF16 位移控制。[两版互补与全坐标迁移](../olmo_code_revision_complementarity/README.md) · [本轮冻结协议（公开摘要）](plan.public.json)

## 轨迹与构造

先锁定 56 道新数学题，其中 28 道来自 GSM8K 官方训练、28 道来自此前未用的 SVAMP。定义真实倒挂为旧版数字正确并以 EOS 结束，新版答错或达到长度上限。对于按冻结次序最早出现的至多四条倒挂，重放其实际旧版轨迹，在首个旧、新词元分叉和旧版正确终点提取状态。分叉支持的目标是旧版真实发出的词元，终点支持的目标使用协议中第一个 EOS 编号。数学标签用于确认真实生成有没有答对。正式 GSM8K 测试、GSM1k 与 HumanEval 的题目只进入排除查重。[冻结构造与查重来源（公开摘要）](plan.public.json) · [官方 GSM8K](https://github.com/openai/grade-school-math) · [官方 SVAMP](https://github.com/arkilpatel/SVAMP)

用新版 Code 实际执行通过的独立程序轨迹、旧版正确路径的早期状态、新版错误或触顶路径的末端、新版已正确结束的数学状态，构造最后一层 FFN 输入的保护空间。当前批次的官方 MBPP 题经过已用题面核对后所剩很少。12 道保护程序为新编，并用全部参考断言校验。真实盲筛由另 36 道未用 SVAMP、5 道保留的作者 MBPP 训练题和 19 道独立新编程序组成。数学上限 512、代码上限 384，完整教师、候选、对照共用题目和原生分层 RoPE，实体只读盲筛。[冻结构造、保护及盲筛（公开摘要）](plan.public.json) · [官方 MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp)

对末层 FFN 输出之后的两道 RMS 归一化计算目标词元相对竞争词元分差的一阶作用。以目标状态张成的、扣除了保护空间的方向为候选，解一个小型特征值问题，选出使旧版下投影差值最能提高这一分差的一维输入方向。写回值使用实际旧版减新版差在该方向的投影，幅度上限为 Frobenius 范数 0.30，增益至多 1。对照复用输出方向，随机换成同一保护补空间中与候选正交的输入方向，随后对真实落盘位移做二分匹配。真实改权重后回放固定前缀，量化分差和保护偏差。[构造及回放实现](../../../scripts/olmo_code_revision_paired_subspace.py)

## 真正的倒挂与实际写回

56 道数学中找到 **2 道**符合规则的倒挂。旧版分别在 372 和 463 词元处正确 EOS，新版在两道上数字均正确但触顶 512。新版在 12 道保护代码上实际执行通过 5 道，构造使用这 5 条轨迹。旧版对 56 道数学处理 5,471 个提示词元并发出 23,987 个词元。新版对 56 道数学和 12 道代码处理 6,012 个提示词元并发出 19,033 个词元。正状态 4 个，保护状态 62 个。模型回放每轮 11,236 输入词元，基准和两个实际 BF16 候选各回放一遍，合计 33,708 输入词元。只在四个目标位置对两次局部 RMS 的分差求导，整模反传和训练步均为零。旧版发现原文（本地文件 `results/ifeval_fusion/olmo_code_revision_paired_subspace/trace_old.json`） · 新版发现原文（本地文件 `results/ifeval_fusion/olmo_code_revision_paired_subspace/trace_new.json`） · [状态和局部回放](fit.json)

| 写回指标 | 有轨迹支持的投影 | 随机输入方向控制 |
| --- | ---: | ---: |
| 实际平方位移 | 0.0000507791567 | 0.0000507791504 |
| 改变的 BF16 坐标 | 424,740 | 1,099,442 |
| 62 个保护位置的首选词元改变 | 0 | 0 |
| 保护位置最大 logits 绝对变化 | 0.25 | 0.25 |

两臂平方位移相差 **0.0000123%**，量化后改动坐标数不同。候选在一维供体投影系数 1 下的实际 Frobenius 范数约 **0.00713**，平方位移只占原末层下投影旧新权重差异能量 **0.245617** 的 **0.02067%**。新模型重放这两条旧版正确轨迹时，EOS 在原正确终点本来就排第一，分差为 **+2.51、+6.63**。首次真实词元分叉处，旧版词元在新版的两处分差分别为 **−0.227、−0.500**，实际写回后为 **−0.219、−0.500**，没有改变两处贪心分叉。这里可观测的障碍是能否自然走到旧版正确终点，而老轨迹已给定时新版能结束。[拟合余量与剂量审计](fit.json) · [修补实体](repair.json) · [同位移实体](control.json)

## 独立盲筛

| 评测 | 新版 Code 3.1 | 旧版 Code | 轨迹支持修补 | 同位移随机方向 |
| --- | ---: | ---: | ---: | ---: |
| SVAMP 原数字正确 / 36 | 35 | 31 | 35 | 35 |
| SVAMP 正常结束且正确 / 36 | 33 | 28 | 33 | 33 |
| 程序实际执行通过 / 24 | 11 | 11 | 11 | 11 |
| 其中官方保留 MBPP / 5 | 2 | 1 | 2 | 2 |
| 其中新编程序 / 19 | 9 | 10 | 9 | 9 |

修补和随机对照相对新版分别改变 **3 道和 2 道**数学题的生成词元，60 道题均保持原停止原因。三臂的原数字、完成数学和执行结果逐题一致，配对综合差为 **0 个百分点**。候选保住代码执行，在这个固定剂量和题集下未发现数学增益，未达到盲筛门槛。[四臂配对评分](scores.json) · 新版原生生成（本地文件 `results/ifeval_fusion/olmo_code_revision_paired_subspace/blind_new.json`） · 旧版原生生成（本地文件 `results/ifeval_fusion/olmo_code_revision_paired_subspace/blind_old.json`） · 修补原生生成（本地文件 `results/ifeval_fusion/olmo_code_revision_paired_subspace/blind_repair.json`） · 对照原生生成（本地文件 `results/ifeval_fusion/olmo_code_revision_paired_subspace/blind_control.json`）


## 复跑

```bash
export PYTHONPATH=src:.
export HF_HUB_OFFLINE=1
.venv/bin/python scripts/olmo_code_revision_paired_subspace.py freeze
flock -n /tmp/dry_disutil_20261218/cuda5.lease zsh -c '
  .venv/bin/python scripts/olmo_code_revision_paired_subspace.py trace --role old &&
  .venv/bin/python scripts/olmo_code_revision_paired_subspace.py trace --role new &&
  .venv/bin/python scripts/olmo_code_revision_paired_subspace.py fit &&
  .venv/bin/python scripts/olmo_code_revision_paired_subspace.py export &&
  .venv/bin/python scripts/olmo_code_revision_paired_subspace.py blind --role new &&
  .venv/bin/python scripts/olmo_code_revision_paired_subspace.py blind --role old &&
  .venv/bin/python scripts/olmo_code_revision_paired_subspace.py blind --role repair &&
  .venv/bin/python scripts/olmo_code_revision_paired_subspace.py blind --role control'
.venv/bin/python scripts/olmo_code_revision_paired_subspace.py score
```
