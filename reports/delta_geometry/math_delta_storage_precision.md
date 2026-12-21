# 定向融合的落盘精度与推理精度

冻结原定向融合的 112 张投影、0.625 插值系数及 88 道算术与程序保留题。把同一个 FP32 插值结果直接写成 FP16，得到一份 **7,298,011,136 参数**的学生。所有未选中张量使用相同的 Code 权重转 FP16。对照把已有 BF16 学生载入 FP16，两个学生以相同 FP16 算子、缓存和生成设置运行。另在同卡重复原生 BF16 定向学生，以及 FP16 的两位教师。数学按原数字提取及自然结束且正确分别计分，代码使用真实测试执行。[先于结果的冻结协议](math_delta_storage_precision_lock.json) · [原定向构造](math_delta_path.md)

## 逐权重误差

先从原教师权重重算 FP32 插值，逐值比对其 BF16 写回与既有定向实体，112 张投影均完全相同。将新 FP16 分片另行重载，确认所有 355 个张量逐值等于导出值。两个部署实体的权重均占 **14,596,022,272 字节**。在参与插值的 3,238,002,688 个权重里，直接写 FP16 与先写 BF16 再转 FP16 有 **54.421%** 不同。

| 投影 | 两种 FP16 载入值不同占比 | BF16 落盘后转 FP16 的误差平方和 | 直接 FP16 落盘的误差平方和 |
| --- | ---: | ---: | ---: |
| Q | 53.46% | 15.009% | 0.00106% |
| K | 54.43% | 14.253% | 0.00106% |
| V | 57.27% | 14.503% | 0.00104% |
| O | 57.45% | 14.763% | 0.00105% |
| gate | 53.32% | 16.367% | 0.00102% |
| up | 53.73% | 16.316% | 0.00102% |
| down | 54.38% | 16.198% | 0.00103% |
| 合计 | 54.421% | 15.718% | 0.00103% |

最后两列的分母是 FP32 插值相对于原 Code 权重的位移平方和。两组权重差异发生在原始权重中的小幅改动上，其对生成的作用由相同 FP16 推理条件的直接对照检验。逐张量实体清单（本地文件 `results/ifeval_fusion/math_delta_path/storage_precision/directional-fp16.json`）

## 同卡自由生成与执行

| 权重处理和运行 | 算术原数字 / 64 | 算术自然结束且正确 / 64 | MBPP 执行通过 / 24 |
| --- | ---: | ---: | ---: |
| 定向融合，BF16 落盘与原生 BF16 推理 | 51 | 47 | 7 |
| 定向融合，BF16 落盘与 FP16 推理 | 53 | 47 | 7 |
| 定向融合，直接 FP16 落盘与 FP16 推理 | 56 | 50 | 6 |
| 原 Code，FP16 推理 | 49 | 39 | 7 |
| Math 3.1，FP16 推理 | 51 | 43 | 5 |

原生 BF16 同卡复跑与既存结果的 **88/88** 条续写逐词元及结束方式一致。同用 FP16 推理，减少插值的落盘误差后，算术原数字和自然完成都多答对 **3 道**，配对差均为 **+4.69 个百分点［−1.56, +12.50］**，代码少通过 **1 道**且没有新增通过。数学与代码等权分差为 **+0.26 个百分点［−5.47, +5.47］**。同样的 BF16 权重在两种推理精度下，有 **35/64** 道算术续写逐词元一致。固定 FP16 推理后改落盘精度，一致数为 **9/64**。几何误差降低和生成变化有直接实测，88 题对综合质量进一步提高的证据不足。机器摘要中的 `gsm8k` 和 `humaneval` 是复用的统计字段名，实际题目来自 ASDiv、SVAMP 和 MBPP。[配对结果](math_delta_storage_precision_scores.json)

## 复算

```bash
export PYTHONPATH=src:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.audit_math_delta_storage_precision export
for role in native bf16_target_fp16_runtime fp16_target_fp16_runtime code_fp16_runtime math31_fp16_runtime; do
  .venv/bin/python -m scripts.audit_math_delta_storage_precision run --role "$role" --device cuda:1
done
.venv/bin/python -m scripts.audit_math_delta_storage_precision report
```
