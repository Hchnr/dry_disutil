# 固定物理形状后复评输出层投影

在旧 56 题上复用已冻结的原插值、等剂量配对写回、硬投影和两位完整教师，统一固定物理 B8、64 词元预填桶和单段 FlashAttention 归约。已发表的题目子集、提示、预算、结束词元和严格打分保留。五份实体分别生成完整答卷。本轮用同一批题检查推理路径的影响，作为复验结果。[原 56 题四臂实测](../README.md) · [固定形状的独立数值核验](../../masked_probability_qk/cold/fixed_shape_decode/README.md) · [冻结协议](protocol.json)

| 实体 | 默认 B8 算术 | 固定物理形状算术 | 默认 B8 程序 | 固定物理形状程序 |
| --- | ---: | ---: | ---: | ---: |
| 原插值 | 13/36 | **14/36** | 13/20 | 13/20 |
| 同剂量无约束 | 11/36 | 11/36 | 13/20 | 13/20 |
| 同剂量硬投影 | 12/36 | 12/36 | 13/20 | 13/20 |
| 数学端点 | 23/36 | 24/36 | 0/20 | 0/20 |
| Think | 5/36 | 5/36 | 14/20 | 14/20 |

固定形状下硬投影相对原插值的两域等权差为 **−2.78［−8.33，+2.78］** 个百分点，默认原生 B8 为 **−1.39［−5.56，+2.78］**。两种推理路径的配对差再相减为 **−1.39［−6.94，+2.78］**，区间跨零。相对按抽样重选的最强真实教师，固定形状硬投影为 **+7.22［−6.11，+19.72］**。数值控制后，硬投影仍未改善整题分数。

固定路径与原生 B8 各自逐题比较时，每份权重的程序都在 **19/20** 道上逐词一致，算术的完整轨迹有 **20–23/36** 道一致。这些分歧计量两种路径本身的差异。队列换形和换序的逐位控制另见 64 题路径的核验。[五臂逐域及配对分数](result.json)

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/eval_olmo3_fixed_shape_projection.py freeze
for role in mixed paired projected anchor think
do
  .venv/bin/python scripts/eval_olmo3_fixed_shape_projection.py run --role "$role" --gpu 0
done
.venv/bin/python scripts/eval_olmo3_fixed_shape_projection.py summarize
~~~
