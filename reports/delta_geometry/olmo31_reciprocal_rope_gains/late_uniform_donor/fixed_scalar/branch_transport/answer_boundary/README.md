# 正确答案边界的 EOS 教师迁移筛查

测试 Code 3.1 会不会在同一条真实的、已经写出正确答案的融合轨迹上，更偏好结束词元。若 Code 在这个状态有明确优势，原方案只更新已有输出头中的 EOS 行，并保护同一题答完之前的位置和既有作者代码前缀。这需要确认两件事，原融合是否已经在限额内产出正确答案，以及两位模型是否会在同一状态选择不同的下一词元。

数据来自 GSM8K 作者训练划分。按冻结散列取 48 道拟合题、24 道前缀复核题和 64 道独立题。逐组排除题面、去数字模板和连续八词重合，并检查旧专项和正式 GSM8K。三臂用原 GSM8K 提示、相同 512 词元预算以及真实 EOS，固定融合与两位教师各有 **7,298,011,136** 参数。相对于本项目构造数据，独立题未用于拟合。教师本身曾否见过这些公开题目未知。[题面、词元、权重与运行设置（公开摘要）](protocol.public.json)

## 同一前缀的真实 BF16 结果

首先记录原融合贪心词元。再以同一批次和顺序重放，逐词验证整个答卷、终止类型与原轨迹完全一致，并从原 CUDA 图读取 **682 个**真实决策状态。用冻结的终稿语法确定正确答案的首个完整边界。同一题若在边界继续生成，以原融合的最佳非停止词元作为共同竞争项，分别测两位模型的 EOS 边际。Code 在 34 条完全相同的终稿前缀上读取 **14,331 个**输入词元。融合重放含 **37,355 个**输入及生成词元，构造阶段无梯度更新。

| 划分 | 明确正确边界 | 边界后仍生成 | 继续时的原融合 EOS 边际 | 合格迁移位置 |
| --- | ---: | ---: | ---: | ---: |
| 48 道拟合题 | 20 | 3 | −14.109 至 −12.688 | 0 |
| 24 道复核题 | 14 | 3 | −15.078 至 −7.453 | 0 |

6 处继续生成的边界全部超出预定 **1.5 logit** 剂量，且在其中 5 处，Code 对同一个竞争词元的 EOS 边际还低于融合。原本希望从自然结束更早的整题教师中找到同前缀的局部结束信号。实际在这些前缀上，两个模型都强烈偏向继续写。预锁写回门槛要求拟合至少 6 题、复核至少 3 题，本轮没有导出候选。[逐前缀边际及续写长度](continuing_boundaries.json) · [冻结阈值与停止裁决](shadow.json)

## 64 道独立数学题

| 冻结指标 | 固定融合 | Code 3.1 | Math 3.1 |
| --- | ---: | ---: | ---: |
| 原数字正确 | 47 | 46 | 38 |
| 原数字正确且真实 EOS | 40 | 40 | 28 |
| 明确的独立数字答案且真实 EOS | 26 | 30 | 28 |
| 已正确结束的比例，在 1 至 512 词元预算上取平均 | 17.57% | 21.79% | 11.31% |

融合相对最强教师的正确且 EOS 差为 **0.0 个百分点［−10.94, +10.94］**。即使在每道题首次出现预定格式的正确明确边界时强制结束，沿同一轨迹最多也只会把 **40/64 改到 41/64**。新增题在第 350 词元给了正确的明确答案，随后用完 512 词元预算。这是对已有轨迹和指定终稿语法的描述性上界。[生成哈希、配对区间、每道边界与提前结束上界](scores.json)

固定融合的独立题预检中，截取首题前 48 词元时 SDPA 对两个候选给出并列分数，Flash 在相同候选间差 **0.0625 logit**。原入口在生成之前退出。按单独冻结的恢复规则核对这处近并列和同缓存增量，另用拟合组固定输入确认两后端同首选，再以原 Flash 路径生成全部 64 题。提示、预算和实际打分均沿用最初协议。[预检恢复条件（公开摘要）](preflight_recovery.public.json)

## 复现

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -m scripts.eval_olmo31_answer_boundary freeze
.venv/bin/python -m scripts.fit_olmo31_answer_boundary freeze
.venv/bin/python -m scripts.report_olmo31_answer_boundary freeze
.venv/bin/python -m scripts.eval_olmo31_answer_boundary run fusion fit cuda:0
.venv/bin/python -m scripts.eval_olmo31_answer_boundary run fusion shadow cuda:0
.venv/bin/python -m scripts.fit_olmo31_answer_boundary capture fit cuda:0
.venv/bin/python -m scripts.fit_olmo31_answer_boundary capture shadow cuda:0
.venv/bin/python -m scripts.fit_olmo31_answer_boundary donor cuda:0
.venv/bin/python -m scripts.fit_olmo31_answer_boundary fit cuda:0
.venv/bin/python -m scripts.recover_olmo31_answer_boundary_preflight fusion cuda:0
.venv/bin/python -m scripts.eval_olmo31_answer_boundary run code independent cuda:0
.venv/bin/python -m scripts.eval_olmo31_answer_boundary run math independent cuda:0
.venv/bin/python -m scripts.report_olmo31_answer_boundary score
```
