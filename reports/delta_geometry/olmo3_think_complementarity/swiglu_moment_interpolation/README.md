# 零样本 SwiGLU 函数插值

以修复词元别名的 75% Think 权重插值为对照，32 层统一使用同一规则。保留其门控、注意力、嵌入、读出和归一化。每个通道重新拟合上投影行和下投影列，目标是 25% 固定锚与 75% Think 的通道输出之和。方案直接读取权重，构造使用 **0 个词元、0 次模型前向、0 次梯度更新**。实体有 **7,298,011,136** 个 BF16 参数和 355 张权重，64 张 FFN 投影改写，其余 291 张逐位保留。输出按标准 safetensors 冷载。[构造冻结](protocol.json) · [实体逐位重读与分层结果](swiglu_moment_75.json)

## 通道内拟合

在单位高斯输入下，计算 SwiGLU 二阶矩只需两根门控向量张成的平面。用 16 点 Gauss–Hermite 积分求平面矩和其余各轴的系数。由固定门控的二阶矩白化输入后，目标为两个外积之和。在二维子空间取首奇异方向，再用原权重的 up/down 范数比例确定等价缩放，最后写入 BF16。[实现](../../../../scripts/olmo3_swiglu_moment_interpolation.py) · [显式三维积分和相同端点测试](../../../../tests/test_olmo3_swiglu_moment_interpolation.py)

独立通道的代理误差平方和从 **647.7494 降到 587.4876，减少 9.303%**。连续最优为 **580.0621**。全部 **352,256** 个通道在实际 BF16 权重下对这一代理都有改善，32 层的降幅为 **8.44%–10.64%**。代理定义在单位高斯输入、指定门控和相同编号上。通道求和后的交叉项、真实输入尺度与方向、完整生成分岔另行评估。

## 完整生成协议

重用两套项目留出，样本和结果均未参与本轮构造。主面板含 48 道数学和 32 道自编程序，另一面板含 32 道不同主题数学与 24 道自编程序。使用相同词元、分层 RoPE、BF16 原生解码、预算和评分。严格计分要求精确数学值或程序实际通过全部断言，同时自然结束。主面板复用已核对物理摘要的插值原存档，第二面板重新冷载运行插值对照。区间在域内按同题配对重采样，两域严格分等权。[评测冻结](evaluation_protocol.json)

## 相同真实激活上的完整 FFN 输出

从原插值实体的原生预填捕获各层 FFN 实际输入，共 1,015 个数学与 1,451 个程序输入词元，来自原可见面板的 16 道数学和 16 道程序。以相同输入和 FP32 算术计算四份 BF16 权重的完整 FFN 输出。目标是两端点输出的 25% 和 75% 加权和，误差平方和纳入通道交叉项。

| 同一输入 | 数学提示误差下降 | 程序提示误差下降 |
| --- | ---: | ---: |
| 单位高斯 | 12.39% | 12.45% |
| 匹配真实词元 RMS 的高斯 | 17.59% | 18.78% |
| 实际原生激活 | **30.45%** | **35.15%** |

每域全部 32 层的真实误差都下降，中位层降幅分别为 **14.36%、14.44%**。表中按实际平方损失加总，层损失较大的位置影响较大。实测确认了固定真实输入下的目标重建收益。各实体自行生成时会产生各自的输入状态和输出轨迹。[冻结诊断](activation_protocol.json) · [逐层激活结果](activation_comparison.json)

## 冷加载的完整生成结果

| 冻结题组 | 实体 | 数学严格正确 | 程序执行且 EOS | 严格等权 |
| --- | --- | ---: | ---: | ---: |
| 48 数学、32 程序 | 原 75% Think 插值 | 21/48 | 20/32 | 53.13% |
| 48 数学、32 程序 | FFN 函数插值 | 19/48 | 19/32 | 49.48% |
| 32 数学、24 程序 | 原 75% Think 插值 | 8/32 | 13/24 | 39.58% |
| 32 数学、24 程序 | FFN 函数插值 | 8/32 | 13/24 | 39.58% |

两套题组相对普通插值的等权差分别为 **−3.65［−8.85，+1.04］** 和 **0.00［−6.25，+6.25］** 个百分点。首套数学一得三失，程序零得一失。第二套数学两得两失，程序通过集合相同。两套数学共有 **79/80** 条完整生成轨迹改变，程序只有 **8/56** 条改变。首套数学的自然结束从 21 降到 19，原数字正确从 22 降到 20。首套相对本批最强完整教师的涨幅点估计为 **+7.81** 个百分点，区间 **［−3.65，+18.75］**。两套结果均支持继续使用原插值作为基线。局部真实 FFN 输出重建的改善与完整生成收益在此次权重映射中分离。[两套逐题配对](paired_results.json)

## 复现

从仓库根目录执行。先准备两位端点和已修复词元别名的原插值实体，保留在冻结构造回执的路径中。

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -m scripts.olmo3_swiglu_moment_interpolation construct --gpu 0
.venv/bin/python -m scripts.eval_olmo3_swiglu_moment_interpolation run moments math --gpu 0
.venv/bin/python -m scripts.eval_olmo3_swiglu_moment_interpolation run mixed math --gpu 0
.venv/bin/python -m scripts.eval_olmo3_swiglu_moment_interpolation run moments code --gpu 1
.venv/bin/python -m scripts.eval_olmo3_swiglu_moment_interpolation run mixed code --gpu 1
.venv/bin/python -m scripts.eval_olmo3_swiglu_moment_interpolation summarize
.venv/bin/python -m scripts.audit_olmo3_swiglu_moment_activations --gpu 1
~~~
