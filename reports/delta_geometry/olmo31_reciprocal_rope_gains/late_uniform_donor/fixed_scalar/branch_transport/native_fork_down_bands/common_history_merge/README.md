# 保护历史状态的统一等参权重

同一份固定 0.75 Code/Math 融合作为锚。之前逐题留一的实验表明，单步使用 Code 的末八层下投影能翻转部分已知代码分岔，使用同一组权重重算整个前缀会改变这些收益。本轮把全部拟合前缀合并为一个固定保护空间，实际写出在整个请求里使用同一组权重的学生。[前期原生缓存对照](../README.md) · [构造冻结（公开摘要）](construction_protocol.public.json)

## 权重和数据

每层令 (W_A) 为已融合下投影，(W_C) 为 Code 3.1 的下投影，(P_mathcal H) 为原融合历史状态张成空间的投影。候选实际写入 (W_A+(W_C-W_A)(I-P_mathcal H))。第 25–32 层分别收集 **406** 个保护位置，秩均为 **379**。位置取自 10 条已有代码因果分岔的更早上下文和 12 条已正确结束的融合数学训练续写。总计重放 **1,181 个代码、5,211 个数学输入词元**，新增教师采样及梯度更新均为零。两个原生 BF16 实体都保留 **7,298,011,136** 个物理参数，修改限定在 8 张下投影。保存后逐张量回读核对。[物理文件哈希、时间与各层用量](checkpoints.json)

第 25–32 层在保护位置上的输出平方扰动，定向实体为完整 Code 差量的 **4.41%–16.12%**，同 BF16 剂量的普通缩放控制为 **93.31%–97.79%**。原缩放算法在导出前遇到 BF16 剂量跳变。物理对照在相邻两档可存权重之间，只对两档不同的元素按冻结种子选择舍入。这个方法把逐层实际平方剂量的最大相对差压到 **1.83×10⁻⁸**，匹配门槛保持原值。[各层平方扰动](checkpoints.json) · [BF16 对照恢复规则与实际剂量](control_quantization.json)

具体做法是找出目标剂量两侧最近的两个 BF16 张量 (L,H)，固定原权重 (W_A)，逐坐标计算从 (L_i) 切换到 (H_i) 时多出的平方位移 ((H_i-W_{A,i})^2-(L_i-W_{A,i})^2)。按冻结种子排列这些非负项，取累计剂量最接近目标的前缀。实测最大一层的两个离散端点相差目标剂量的 **0.953%**，涉及 **581,433** 个坐标。这些跨端点坐标以外均沿用同一个缩放结果。[逐坐标跨端点计数和剂量](control_quantization.json)

## 独立评测

在得到候选分数前，共冻结 **96 道 APPS 作者训练集的入门 Python 函数题**和 **72 道 GSM8K 作者训练题**。代码对照使用作者的隐藏断言，参考代码先经过已有的隔离执行入口。数学要求至少四步作者算式，保留数字正确和正确且真实 EOS 两种口径。两组排除已知项目中使用过的题面、归一化模板和相似题，另统一模型提示、原有词元、生成预算和原生 BF16 调度。两项等权，每次配对重采样重新取最强来源教师。[样本、检查点与评测口径冻结（公开摘要）](evaluation_protocol.public.json)

| 物理实体 | 数学数字正确 | 数学正确且真实 EOS | 代码执行通过 | 严格专项等权分 |
| --- | ---: | ---: | ---: | ---: |
| 固定融合 | 41/72 | 29/72 | 22/96 | 31.60% |
| Code 3.1 | 42/72 | 31/72 | 22/96 | 32.99% |
| Math 3.1 | 28/72 | 17/72 | 20/96 | 22.22% |
| 统一保护写回 | 48/72 | 30/72 | 21/96 | 31.77% |
| 同剂量缩放 | 44/72 | 26/72 | 21/96 | 28.99% |

相对原固定融合，数学数字正确增加 **9.72 个百分点［0.00, +19.44］**，对应逐题新增 11 道、丢失 4 道。新增的 11 道中有 9 道触及 512 词元上限。相对同剂量缩放，正确且 EOS 增 **5.56 个百分点［+1.39, +11.11］**，四道均为新增。原固定融合通过的 22 道程序中，写回保留 21 道。同独立题中每次重采样的最强教师相比，严格专项等权差 **−1.22 个百分点［−5.90, +3.65］**。按冻结门槛结果停止在本轮，原正式通用复评未启动。[五臂原生数据哈希、分项和配对区间](scores.json)

### 单独核查减法与费率题

把两份已冻结权重接到另一组 **36 道**作者训练题的原提示、批量、上限及 EOS 配置。用于训练保护空间的数学题和主 72 题均与此诊断零 ID 重叠。原融合正确且自然结束 **32/36**，保护写回 **29/36**，两臂配对差 **−8.33 个百分点［−19.44, 0.00］**。Code 和 Math 分别为 **29/36 和 25/36**。在 Code 仅生成四词元就回答错的具体病例，两份融合权重都自行算出 **150** 并正常结束，分别用 **499 和 474** 个词元。额外保护写回在这一组题的严格正例减少了三题。[四臂原生轨迹及配对区间](early_answer_rate_probe/scores.json) · [该病例只延后 Code 原生结束的对照](../../../premature_rate_train/README.md)

## 复现

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -m scripts.build_olmo31_history_preserving_code_merge freeze
.venv/bin/python -m scripts.recover_olmo31_history_merge_bf16_dose cuda:0
.venv/bin/python -m scripts.eval_olmo31_history_preserving_code_merge freeze
for role in fusion code math history_preserving dose_control; do
  .venv/bin/python -m scripts.eval_olmo31_history_preserving_code_merge run "$role" cuda:0
done
.venv/bin/python -m scripts.eval_olmo31_history_preserving_code_merge report
.venv/bin/python -m scripts.eval_olmo31_history_merge_rate_probe run fusion cuda:0
.venv/bin/python -m scripts.eval_olmo31_history_merge_rate_probe run history_preserving cuda:0
.venv/bin/python -m scripts.eval_olmo31_history_merge_rate_probe report
```
