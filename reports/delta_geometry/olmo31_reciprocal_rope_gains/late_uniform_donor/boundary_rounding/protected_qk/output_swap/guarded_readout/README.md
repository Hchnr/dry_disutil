# 紧凑融合的数学保护读出复核

固定前一轮的 **4.951%** 减参模型 `3ae8…` 与完整融合源 `e62b…`。移植相同的秩八读出校正，训练与影子样本、增益、岭系数和数学保护规则与等参实验相同。代码参考来自已注册的 MBPP 作者训练池，数学保护状态来自 MATH 作者训练划分。原 HumanEval 和 LBPP 均不参与拟合。逐张回读确认只有 `lm_head.weight` 发生变化，其余 **354** 个 BF16 张量逐位相同，参数为 **6,936,719,360**。[紧凑复评协议（公开摘要）](protocol.public.json) · [等参读出实验](../../../../fixed_scalar/guarded_code_readout/README.md) · [物理核验](physical_audit.json)

影子代码相对全尺寸模型的 KL 从 **0.0157834** 降至 **0.0131189**，参考答案 NLL 下降 **0.002209 nat**，全尺寸首选一致数从 **125/128** 变为 **124/128**。数学参考答案 NLL 增 **0.001104 nat**，满足预设的 +0.005 上限。[独立影子词元指标](shadow.json) · [物理回执](checkpoint.json)

## 真实程序执行

三份原生检查点执行同样的 **101** 道 LBPP 题。原紧凑通过 **15** 道，全尺寸融合通过 **13** 道，校正后的紧凑模型通过 **14** 道。相对原紧凑，校正没有新增通过题，丢失了 1 道，差值 **−0.99 个百分点［−2.97, 0.00］**。相对全尺寸，校正新增 **4** 道、丢失 **3** 道。原紧凑在这批题上的正确集合和完整融合不同，校正完整融合源的平均词元响应后，紧凑模型的程序通过数下降。[真实执行及逐题比较](lbpp_scores.json)

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
runner=scripts/eval_olmo31_compact_guarded_readout.py
.venv/bin/python "$runner" freeze
.venv/bin/python "$runner" capture --role compact --device cuda:0
.venv/bin/python "$runner" capture --role dense --device cuda:1
.venv/bin/python "$runner" build --device cuda:2
.venv/bin/python "$runner" code --role compact --device cuda:0
.venv/bin/python "$runner" code --role dense --device cuda:1
.venv/bin/python "$runner" code --role readout --device cuda:2
.venv/bin/python "$runner" report
```
