# 反向剂量融合的 GSM-Symbolic P1 与 HumanEval+ 复验

复验使用此前封存的反向剂量融合实物。它保持单个教师的 **7,298,011,136 个 BF16 参数**，构造没有读本轮样本，也没有前向或反向更新。参照包括固定 0.75 掩码融合、完整 Code 3.1、完整 Math 3.1。所有评测协议、候选权重和既有对照的校验值均在本轮新生成前冻结。本轮题面和之前用于评估该实物的 MATH/APPS 题面经归一化核对无重合。[冻结协议（公开摘要）](protocol.public.json) · [反向实体](../opposite_rank.json) · [先前 MATH/APPS 实测](../README.md)

- 数学使用原先独立复验冻结的 **96 道 GSM-Symbolic P1**。每个模板包含两个数值变体，共 **48 个模板**。同时报告数值正确、数值正确且真实 EOS、显式答案正确且真实 EOS。新实物使用与已封存参照相同的 B16 BF16 贪心生成和 1,024 个新词元上限，缓存从 768 容量切换至 1,280 时验下一步词元。[原 P1 面板与方法](../../external/README.md)
- 程序使用 **155 道 HumanEval+**。沿用原 HumanEval 提示、B24 解码和终止条件，按既有范围排除三道可逆变换题，并在本身通过官方参考实现审计的任务上执行原断言和扩展断言。固定融合和两位教师均重跑代码独立调度。固定融合的可纳入提示生成通过旧正式档案的逐词元、逐文本及终止方式一致性核验。[代码调度审计](code_schedule_audit.json)
- 数学以模板为抽样单位，程序以任务为抽样单位。两域独立配对重采样，综合分等权。比较最佳完整教师时，在每次重采样内重新选择综合分更高的教师。该 P1 面板此前用于比较其他实体，本轮验证对象与上一轮 MATH/APPS 题面独立。

## 实测

| 实物 | P1 数值正确 /96 | 数值正确且 EOS /96 | 显式答案正确且 EOS /96 | HumanEval+ /155 |
| --- | ---: | ---: | ---: | ---: |
| 反向剂量融合 | 69 | 64 | 57 | 66 |
| 固定剂量融合 | 71 | 67 | 62 | 66 |
| Code 3.1 | 70 | 67 | 60 | 65 |
| Math 3.1 | 53 | 45 | 43 | 56 |

数学采用“数值正确且 EOS”时，反向融合相对固定融合为 **−3.13 个百分点［−7.29，+1.04］**。改用显式答案且 EOS，差值为 **−5.21［−10.42，−1.04］**，五道从通过变为未通过，新增通过为零，变化集中在此前冻结的 64 道变体。另 32 道变体的三个数学通过口径在两种融合之间逐题相同。

HumanEval+ 相对固定融合通过数相同，配对 **0.00［−1.94，+1.94］**。在 P1 数值正确且 EOS 与 HumanEval+ 的两域等权分上，相对固定融合为 **−1.56［−4.09，+0.65］**，相对每次重采样中重选的最佳完整教师为 **−1.24［−5.21，+2.66］**。若用显式答案且 EOS，等权分相对固定融合为 **−2.60［−5.21，−0.52］**。先前在 MATH/APPS 上测得的优势在这组 P1 与 HumanEval+ 上未复现。[全部逐域、分组与配对结果](comparison.json)

反向融合的 P1 模型预填与原生缓存首步校验 **96/96** 一致。对四个角色的 **384** 条 P1 生成重解码后重新执行数值与显式答案判定，全部与封存记录一致。程序侧四角色共 **644** 个生成逐条核对词元与原断言。三组参照的 161 条新生成分别与已封存正式文本及终止方式一致，其中固定融合还核对了可取回的全部原始词元；扩展断言结果来自本轮实际重判。[数学复判](math_regrade.json) · [代码基础断言复判](code_regrade.json)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
runner=scripts/eval_olmo31_channel_dose_independent.py
.venv/bin/python "$runner" freeze
.venv/bin/python -u "$runner" math --gpu 2
for role in opposite_rank fixed_masked code31 math31; do
  .venv/bin/python -u "$runner" code --role "$role" --gpu 3
done
.venv/bin/python "$runner" audit
.venv/bin/python "$runner" compare
```
