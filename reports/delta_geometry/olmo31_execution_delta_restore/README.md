# 用真实执行分歧定位 Math 差量的回撤方向

上一轮仅引入 Math 差量的完整实体在 GSM8K 原数字增加 21 道，正确且未截断增加 1 道，HumanEval 少 1 道。这个实验保留其同参原生结构，研究代码上的弱损失能否通过已有 Math 差量的局部回撤缓解。 [原等参全量结果](../olmo31_sequence_weight_balance/donor_only/formal/README.md) · [预注册（公开摘要）](protocol.public.json)

## 构造与对照

先让完整 Code 3.1 和原仅差量实体对同一批官方 MBPP 训练题真实生成，由原执行器跑三个断言。只把 Code 实际通过而候选失败的题用于触发定位。正样本以两个模型的真实生成词元首次分歧为起点，重放 Code 的完整可执行轨迹，读取候选在其后至多 48 个位置的下投影输入，另有四条两边都通过的代码。已核验的 12 条数学正轨迹提供保护子空间。第一批冻结 40 题，Code 执行通过 20 道，候选 19 道，只有 1 道满足丢失条件，低于预定的 2 道，未输出实体。 [初次构造筛查（公开摘要）](fit_protocol.public.json)

固定另加 80 道作者训练题，复用首批 40 道真实轨迹，采用同一个最少支持数、同样的特征范围和模型构造。独立的 28 道 MATH-500 和 28 道 MBPP 测试提示在追加前冻结。两个实体和均匀对照均按现有 7,298,011,136 参数加载。 [单次补测预注册（公开摘要）](extended/protocol.public.json)

特征按轨迹归一。每层先从数学激活估计秩 16 的保护子空间，在其正交补里取代码激活的前 24 个方向。对存储中实际存在的 Math 差量，仅在这些方向上回撤 65%。均匀控制在每个同样的下投影矩阵内切回同样的真实 BF16 位移，用紧邻的两个舍入端点匹配剂量。这检验的是回撤方向的作用，模型推理入口仍只读取一份原生权重。

## 真实执行支持及拟合反应

合并全部 120 道作者训练题后，Code 通过 **53** 道，原仅差量档通过 **50** 道。首轮的一道例外和补充的两道分别为 **2 个运行时异常、1 个断言失败**。两臂各读取 **5,954** 个提示词元，生成 **14,796**、**15,403** 个词元。其后回放 **19 条轨迹、7,363 个输入位置**，零反向。[训练执行及最小支持检查（公开摘要）](extended/fit_protocol.public.json)

定向档和均匀档实际 BF16 变化的平方和分别为 **0.00187260105** 和 **0.00187260029**，最大逐层相对差 **0.000136%**。在用于拟合的代码激活上，16 层残余差量响应平方和的中位数为原档 **0.0003510**、定向档 **0.0003159**、均匀控制 **0.0003450**。这衡量的是原协变量上的变化。数学子空间中的近正交性质也只约束拟合时的真实输入特征。[逐层实存剂量和响应](extended/fit.json) · [定向实体](extended/restore.json) · [均匀实体](extended/uniform.json)

## 独立自由生成

| 实体 | 严格数学 / 28 | 原数字 / 28 | 代码执行 / 28 | 严格等权综合 |
| --- | ---: | ---: | ---: | ---: |
| Code 3.1 | 15 | 18 | 9 | 42.86% |
| Math 3.1 | 9 | 16 | 10 | 33.93% |
| 原仅 Math 差量 | 14 | 16 | 9 | 41.07% |
| 定向回撤 | 14 | 18 | 9 | 41.07% |
| 同实际位移均匀回撤 | 12 | 18 | 9 | 37.50% |

定向档、均匀档、原仅差量档和 Code 3.1 通过的是完全相同的 **9** 道程序。定向档相比原仅差量档严格数学三胜三负。严格综合与原仅差量档之差 **0.00 个百分点［−8.93, +8.93］**，与均匀回撤之差 **+3.57［−7.14, +12.50］**，与配对重采样最强教师之差 **−1.79［−8.93, +5.36］**。拟合激活上的改善没有转化为独立代码执行收益。保留集未通过晋级，两个回撤实体未进入正式全量。已核对全部 **280** 段续写、锁和候选收据。[逐臂配对统计与原记录指纹](extended/scores.json)

## 复跑

冻结后的补充调度绑定由下列入口修正，保留已写入协议指纹的研究文件。第一次启动在额外训练结果产生前失败，经此入口重新启动，先前完成的三个保留集基线按同一提示 ID 和权重收据复用。[执行入口](../../../scripts/run_olmo31_execution_extension.py)

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for role in code31 donor_only; do
  python -m scripts.olmo31_execution_delta_restore train --role "$role" --device cuda:4
done
python -m scripts.fit_olmo31_execution_delta_restore --device cuda:4
for role in code31 math31 donor_only; do
  python -m scripts.olmo31_execution_delta_restore blind --role "$role" --device cuda:4
done
python -m scripts.run_olmo31_execution_extension supplement --role code31 --device cuda:4
python -m scripts.run_olmo31_execution_extension supplement --role donor_only --device cuda:4
python -m scripts.run_olmo31_execution_extension construct --device cuda:4
for role in code31 math31 donor_only restore uniform; do
  python -m scripts.run_olmo31_execution_extension blind --role "$role" --device cuda:4
done
python -m scripts.run_olmo31_execution_extension report
```
