# 在同参原生结构中保留压缩学生的通道选择

上一轮固定掩码的 **5.0116%** 压缩学生，在原全量 GSM8K 和 HumanEval 上超过它的两位来源教师。它同时改动了 Q/K 保留坐标、原 RMS 分母的实现及 FFN 宽度。本轮让原本被减掉的位置以较小权重继续参与完整计算，检验这份选择能否在原生、等参检查点中保留专项优势。同时把上一轮零样本实验的等剂量直接差量加法扩展到正式全量。[压缩体全量结果](../math_delta_path_qk_ffn_budget/formal/README.md) · [直接加法盲测](../olmo_swiglu_function_arithmetic/README.md)

## 实体与协议

两份权重衰减实体分别从旧 Code 锚和新版 Code 3.1 锚的定向 Math 3.1 融合开始。每份保留各自原有的全部 Q/K 投影及其原 RMS 分母，旧掩码标出的 Q/K gain 乘 **0.5**，FFN 下投影的 128 个被裁列乘 **0.25**，对应的上投影和门控保留原值。未使用填充或空通道。64 张 Q/K gain、32 张下投影变化，其余张量只复制。两份实体都由原生 OLMo 入口严格重载，参数为 **7,298,011,136**。本轮构造零校准词元、零样本前向、零反向。先前的两份定向融合使用过少量真实轨迹。[旧锚实体](lift_legacy.json) · [新锚实体](lift_current.json) · [原定向融合](../math_delta_path.md)

旧锚和新锚都衰减 **77,582** 个原先活跃的 Q/K gain，以及 **16,777,216** 个下投影位置。单文件导出后，355 张张量逐位重读。两实体在同一宿主的 CPU 权重验证、写盘及逐位回读时间为 **33.51、29.03 秒**。直接差量加法此前已构造，使用同结构、同真实 BF16 位移的对照权重，此处只补测正式样本。[加法的原构造与收据](../olmo_swiglu_function_arithmetic/control.json)

正式协议锁定 **1,319 道 GSM8K、164 道 HumanEval**，复用原提示编码、贪心、BF16 分层 RoPE、生成长度和程序执行器。原数字和正确且未截断都报告。来源教师在各次题目重采样中分别按综合分重选，完整 Code 3.1 和 Math 3.1 还作为统一参照。三候选全部报告，并追加同时误差控制的区间。首次预检冻结在启动构造和评测前因分数字典遍历的静态格式修正而重锁，两份协议只有脚本哈希不同。[正式协议（公开摘要）](protocol.public.json) · [原预检（公开摘要）](preflight_protocol.public.json)

## 专项全量结果

| 实体 | GSM8K 原数字 / 1,319 | 正确且未截断 / 1,319 | HumanEval 执行 / 164 |
| --- | ---: | ---: | ---: |
| 旧 Code | 712 | 471 | 74 |
| Math 3.1 | 695 | 529 | 67 |
| 旧锚定向融合 | 769 | 607 | 73 |
| 更新版 Code 3.1 | 849 | 726 | 77 |
| 新锚定向融合 | 820 | 669 | 72 |
| 直接差量加法 | 831 | 671 | 77 |
| 旧锚衰减 | **799** | **648** | **77** |
| 新锚衰减 | 830 | 671 | 72 |

旧锚衰减相对旧 Code 和 Math 3.1 两个来源教师的最强者，在原数字与执行宏平均上提高 **4.21 个百分点［+1.66, +6.76］**。按三个正式候选控制同时误差后，区间为 **［+1.05, +7.41］**。与旧锚定向融合相比，宏平均提高 **2.36 个百分点［+0.46, +4.33］**，同时区间 **［+0.04, +4.75］**。改用未截断数学分，旧锚衰减仍领先最强的两位旧来源教师 **7.56 个百分点［+4.86, +9.39］**。旧融合的构造曾用 12,702 个新增生成输入词元、3,448 个线性化回放输入词元，另外继承早先的数学和代码筛选轨迹。衰减构造仅新增权重变换。[原构造成本](../math_delta_path.md#训练路径和评测边界) · [专项逐项配对、同时区间和原始文件指纹](scores.json)

相对更新版 Code 3.1 和 Math 3.1 的最强者，直接加法、旧锚衰减、新锚衰减的原专项综合变化分别为 **−0.68［−2.59, +1.25］**、**−1.90［−4.68, +0.92］**、**−2.24［−4.79, +0.27］** 个百分点。三者没有建立对更新版教师的优势。新锚衰减比同锚稠密体多答对 10 道原数字数学，代码通过数相同，综合差 **+0.38［−1.68, +2.51］**。[三档预先冻结的正式比较](scores.json)

预锁脚本里的同时区间将已是百分点的数值多乘了 100。归档时由独立报告入口恢复百分点单位，验证同时区间覆盖普通配对区间。保留原协议、三次推进记录和全部得分。[报告单位修正](../../../scripts/report_native_fusion_trajectories.py)

## 14,256 道原通用选择题

三个候选的原提示和拼接选项编码均与完整公共底座和 Code 3.1 逐项相同。全部三项单独及等权宏平均通过原通用非劣门槛。配对数据覆盖每个候选的 PIQA 1,838 题、ARC-Easy 2,376 题和 HellaSwag 10,042 题。

| 目标实体 | 相对公共底座宏平均及 95% 区间 | 相对 Code 3.1 |
| --- | ---: | ---: |
| 直接差量加法 | +0.034 个百分点［−0.141, +0.206］ | +0.106 个百分点［−0.010, +0.230］ |
| 旧锚衰减 | −0.087 个百分点［−0.370, +0.194］ | −0.014 个百分点［−0.298, +0.264］ |
| 新锚衰减 | +0.058 个百分点［−0.226, +0.341］ | +0.131 个百分点［−0.153, +0.414］ |

[直接差量逐项配对](utility/additive31/scores.json) · [旧锚逐项配对](utility/lift_legacy/scores.json) · [新锚逐项配对](utility/lift_current/scores.json)

## 旧锚融合的数值变体与扩展断言复核

复用事先冻结的 100 个 GSM-Symbolic 模板，各取两道异于原 GSM8K 文本的数字变体。旧 Code、Math 3.1、旧锚衰减的原数字正确分别为 **75、61、84 / 200**，正确且未截断为 **45、40、54 / 200**。匹配提示并通过参考程序沙箱核验的 158 道 HumanEval+ 扩展断言中，三臂分别通过 **63、57、63** 道。旧锚衰减的完成数学相对最强来源教师提高 **4.50 个百分点［−1.00, +9.00］**，与扩展程序执行等权后差为 **+2.25［−1.07, +5.33］**。这个额外样本未单独确认正式测试中的优势。[追加复核的数值与配对区间](robustness/scores.json) · [冻结规则（公开摘要）](robustness/protocol.public.json) · [官方 HumanEval+ 输入的兼容性核验](../olmo31_donor_topology_factorial/robustness/canonical_code_audit.json)

## 旧锚实体的原生部署

在同一共享 H100 上同时常驻旧锚学生和完整旧 Code 教师。使用相同原生 BF16 Flash 解码、CUDA Graph 与已冻结的 C4 384、PG-19 768 词元前缀，两个批量 1 条件各做 12 轮交错，固定回放后续 64 个原文词元。两模型各自重复执行的全词表 logit 向量和自由生成 ID 逐位一致。权重物理参数相同，设备模型常驻相同。学生相对教师的完整请求时间 C4 为 **−8.59%［−24.12%, +3.66%］**，PG-19 为 **−0.01%［−10.71%, +12.88%］**。两区间都跨零，此轮没有确认稳定速度变化。首词在两个前缀中方向相反，分别为 **−40.44%** 和 **+69.51%**，反映了本次测量的条件和波动。[冻结输入、同卡计时及显存记录](native_runtime/paired.json)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -m scripts.eval_native_fusion_trajectories freeze
for role in lift_legacy lift_current; do
  .venv/bin/python -m scripts.eval_native_fusion_trajectories build --role "$role"
done
for role in additive31 lift_legacy lift_current; do
  .venv/bin/python -m scripts.eval_native_fusion_trajectories run --role "$role" --device cuda:0
  .venv/bin/python -m scripts.score_native_fusion_utility run --role "$role" --device cuda:0
  .venv/bin/python -m scripts.score_native_fusion_utility report --role "$role"
done
.venv/bin/python -m scripts.report_native_fusion_trajectories
.venv/bin/python -m scripts.bench_native_fusion_legacy --device cuda:0
```
