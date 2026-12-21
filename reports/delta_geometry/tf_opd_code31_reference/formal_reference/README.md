# 新版两位教师的同参 TF-OPD 全量方法参照

这一臂使用已经归档的 10 条轨迹、3,628 个回放词元的本地 TF-OPD 实体。两个原生 BF16 权重分片重新打包为单文件，**355** 个张量逐位一致，计数仍为 **7,298,011,136**。这份权重只在项目内作少样本方法参照，论文的完整采样预算仍按原工作报告。原开发得分和晋级判定也保留。 [原构造及数据成本](../README.md) · [逐位打包回执](checkpoint.json) · [TF-OPD 论文](https://arxiv.org/html/2610.22236v2)

使用新版低频倒数增益模型已经锁定的 **1,319** 道 GSM8K 与 **164** 道 HumanEval。两边原始提示、完整分词序列、BF16 解码设置、生成上限、代码执行口径和自举种子相同。比较同时汇总数学原数字与正确且真实 EOS，代码均取实际执行，两项等权。相对最强教师及通用质量仍使用各自的原项目门槛。 [全量生成协议（公开摘要）](protocol.public.json) · [配对评分协议](comparison_protocol.json)

| 全量同题指标 | 10 条轨迹 TF-OPD | 低频倒数增益学生 | 后者减前者及 95% 配对区间 |
| --- | ---: | ---: | ---: |
| GSM8K 原数字正确 | 745 / 1,319 | **892 / 1,319** | **+11.14 个百分点［+8.42, +13.72］** |
| GSM8K 正确且自然 EOS | 572 / 1,319 | **750 / 1,319** | **+13.50［+11.07, +15.92］** |
| HumanEval 执行 | 76 / 164 | 79 / 164 | +1.83［−1.22, +4.88］ |
| 原专项等权分 | 51.41% | **57.90%** | **+6.49［+4.47, +8.58］** |
| 正确 EOS 数学与代码等权 | 44.85% | **52.52%** | **+7.66［+5.72, +9.68］** |

差距主要来自数学。参数量和评测相同，两份构造的数据预算各自记录。TF-OPD 这份实体使用 **3,628 个回放位置**，倒数增益学生当前的供体继承此前合计 **256,392 个回放位置**，增益更新本身用零新增位置。这是项目本地少样本复现的比较，论文原始样本预算和报告得分另见其来源。 [完整配对结果](comparison.json) · [两个实体的数据口径](../../olmo31_reciprocal_rope_gains/formal/README.md) · [论文方法](https://arxiv.org/html/2610.22236v2)

对这份 10 轨迹实体直接应用同一条零新增数据的倒数规则，修改原生增益中的同一批 **4,204** 个坐标。当前新实体已通过原通用验收，另行记录它与未编辑 TF-OPD 的全量专项结果。 [移植回执与同一权重的通用评测](reciprocal_transfer/README.md)

## 复核

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/bench_olmo31_tf_opd_formal_reference.py freeze
flock /tmp/dry_disutil_20261218/cuda1.lease .venv/bin/python \
  scripts/bench_olmo31_tf_opd_formal_reference.py run --device cuda:1
.venv/bin/python scripts/report_olmo31_tf_opd_formal_reference.py report
```

最后一条命令读取两组完整原生输出并验证协议、权重、任务 ID 和解码入口。 [原生运行脚本](../../../../scripts/bench_olmo31_tf_opd_formal_reference.py) · [配对汇总脚本](../../../../scripts/report_olmo31_tf_opd_formal_reference.py)
