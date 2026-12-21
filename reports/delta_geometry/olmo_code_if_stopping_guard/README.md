# 在 Code 3.1 与指令教师中点上守住自然停止

改用官方 OLMo 3.1 Code 与 OLMo 3 IF。官方模型卡给出同一 7B 底座及不同的策略训练。两个本地检查点的层结构、词表 100,278 个编号和逐层 RoPE 参数逐项相同。Chat 模板文本文件不同，指令任务使用项目冻结的同一直接生成模板给所有模型。旧 Code 与 IF 在 413 道 IFEval 留出上的严格通过数是 106 与 326，新版融合与两位源教师另行同题生成。[旧教师差异](../ifeval_fusion_formal_instruction.csv) · [官方 Code 3.1](https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Code) · [官方 IF](https://huggingface.co/allenai/Olmo-3-7B-RL-Zero-IF)

## 固定锚点、构造与剂量

构造起点为两位教师各 0.5 的全模型中点，逐元素在 FP32 求中点，一次舍入 BF16。完整导出后继续使用原 Code 3.1 配置和 tokenizer。原样中点单独保留为对照，各学生均有 **7,298,011,136 参数**。旧两行读出修正了 Okay 与 Answer 的首词元竞争。本轮直接拟合正确路径各阶段的停止机会。[过去的自然入口实验](../layer_natural_entry.md) · [新模型及数据锁（公开摘要）](plan.public.json)

选取 Code 3.1 答对的已归档数学和实际执行通过的程序轨迹各 12 条。另选 12 条历史诊断中正常结束且严格答对的 IF 原生续写，提供保护状态。每题在完整路径上按固定位置采样，真实 EOS 的终点权重为 3。代码若由原示例或尾部段落规则提前停止，其最后状态仍按普通位置权重取原教师概率。每域另各留 6 条只用于真实 BF16 回放；公开正式 GSM8K 与 HumanEval 不参与构造。历史 IF 档案保存原续写文本，只有重新编码后长度一致且能逐字解码回原文的轨迹进入保护批。[轨迹、采样和证据（公开摘要）](plan.public.json)

构造批共 36 条和 9,313 个归档词元（3,365 个提示词元、5,948 个续写词元），另有 18 条和 4,894 个回放词元。Code 3.1 回放两批的数学和程序，中点回放两批的数学、程序与 IF，共 90 次单条前向，实际输入 25,177 个词元。用于拟合的数学与程序各 156 个位置，另限制 118 个 IF 状态。复用归档续写，新增教师构造生成和反向均为零。

更新的行是现有的两个 EOS 词元。对两行加同一个向量时，EOS 总概率与其余词表概率的 log odds 恰好增加该向量与当前状态的内积。目标是恢复完整 Code 3.1 在数学和程序轨迹上各非终点、终点的原停止概率，同时把中点的 IF 采样状态从可改方向中投影去除。每点目标夹在 ±2 logit 内，岭系数为相对 0.04，共同向量范数上限 0.30。匹配对照保留同一中点和 EOS 行，方向与实际拟合及保护空间都正交，逐行匹配实际 BF16 平方位移。保留原样中点，检验额外停止校正是否带来实质收益。[实际实现](../../../scripts/olmo_code_if_stopping_guard.py)

## 冻结盲测与强化标准

独立盲测含 24 道未用的官方 GSM8K 作者训练划分题、16 道参考实现通过测试的手写程序题，以及从原 128 道诊断提示之外固定选择的 48 道官方 IFEval。主分取数学原数字正确率和程序实际执行正确率的等权平均，严格 IFEval 与三任务均分为补充。晋级要求主分高于原样中点和同 BF16 位移对照，且相对重采样中最强完整教师的配对 95% 下界为正，同时程序通过率至少达到 Code 3.1。晋级后仍需经过原 GSM8K 测试、HumanEval 和共同底座 14,256 道通用题的正式资格评测。公开题是否进入源教师训练未知。[冻结盲测与门槛（公开摘要）](plan.public.json) · [官方 GSM8K](https://github.com/openai/grade-school-math) · [Google IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval)

## BF16 固定路径回放

| 未参与拟合的回放 | 原样中点 | 停止校正 | 同剂量随机 |
| --- | ---: | ---: | ---: |
| 数学停止 log odds 的教师误差 RMS，78 个位置 | 1.005 | 0.560 | 1.003 |
| 程序停止 log odds 的教师误差 RMS，78 个位置 | 0.199 | 0.181 | 0.219 |
| IF 停止 log odds 相对原中点的扰动 RMS，78 个位置 | 0.000 | 0.242 | 0.132 |

两条真实 BF16 EOS 行平方位移约为 0.025806 和 0.025796，同剂量对照逐行相对差异最多约 1.2×10⁻⁶。校正将拟合 IF 状态的扰动 RMS 保持在 0.00985，但独立状态上的扰动扩大到 0.242。这个差距界定了投影约束能保护的状态范围。固定路径上的改善衡量同一组输入状态上的停止机会，独立生成另作验证。[计数、剂量与原始回放结果](fit.json)

从成品权重直接读取，两条 EOS 行各宽 4,096，其中 4,030 和 4,065 个元素实际改变。中点两行原范数分别为 1.3556 和 0.8356，因此相同绝对剂量分别占旧行平方能量的 1.40% 和 3.69%。两行校正向量方向余弦为 0.99988，各自行与随机对照的方向余弦绝对值小于 0.00032。完整分片与权重摘要见 [中点](midpoint.json)、[校正](repair.json) 和 [随机对照](control.json)。

## 五臂独立生成

| 实体 | 数学正确（24） | 程序通过（16） | IFEval 严格通过（48） | 主分 | 每道数学平均生成词元 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code 3.1 | 18 | 5 | 17 | 53.13% | 366.08 |
| IF | 6 | 7 | 42 | 34.38% | 4.00 |
| 原样中点 | 10 | 5 | 36 | 36.46% | 4.04 |
| 停止校正 | 9 | 5 | 36 | 34.38% | 4.21 |
| 同剂量随机 | 10 | 5 | 36 | 36.46% | 4.04 |

校正的主分比最强完整教师低 **18.75 个百分点**，配对 95% 区间为 **[−31.25, −6.25]**。相对原样中点和同剂量随机对照均为 −2.08 个百分点，配对区间均为 [−6.25, 0.00]。严格指令分从 Code 3.1 的 17/48 提升到 36/48，与原样中点和随机对照逐题相同，IF 原教师达到 42/48。三任务等权分别为 Code 3.1 47.22%、IF 52.08%、原样中点 49.31%、校正 47.92%、随机 49.31%。校正未达到晋级条件，原全量正式资格评测未启动。[配对分数与原始生成 SHA](scores.json) · [逐题分数和结束原因](per_item.csv)

中点及其两个衍生模型的 24 道数学题都以真实 EOS 结束，平均只生成约 4 个词元。Code 3.1 的对应均值是 366 个词元，20 道真实 EOS，4 道到达长度上限。相对原样中点，停止校正改变了 2 道数学题的生成词元序列，少答对 1 道。程序和 IF 各有 5 道、2 道生成序列改变，逐题通过判定保持一致。两行校正拟合到了 Code 3.1 正确轨迹上的停止机会，但这一局部误差改善未恢复中点在独立提示上走入长推理轨迹的行为。[逐题生成终止与词元统计](per_item.csv)

## 复跑

首次导出在写入权重前因遗漏标准库 `ExitStack` 导入而停止。以下入口依据冻结源码的 SHA 注入这个导入，随后执行原构造，权重公式、数据和评测代码均使用原冻结版本。[恢复入口](../../../scripts/export_olmo_code_if_stopping_midpoint.py) · [恢复凭据](midpoint_runtime_fix.json)

~~~bash
export PYTHONPATH=src:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
flock -n /tmp/dry_disutil_20261218/cuda5.lease zsh -c '
 .venv/bin/python scripts/export_olmo_code_if_stopping_midpoint.py &&
 .venv/bin/python scripts/olmo_code_if_stopping_guard.py fit &&
 .venv/bin/python scripts/olmo_code_if_stopping_guard.py export &&
 for role in repair control midpoint code31 instruction; do
   .venv/bin/python scripts/olmo_code_if_stopping_guard.py blind --role "$role" || exit $?
 done'
.venv/bin/python scripts/olmo_code_if_stopping_guard.py score
~~~
