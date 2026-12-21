# 固定 6% Q/K 掩码的输出投影修复

在 OLMo 3 7B 的 Cross6 检查点上，固定两侧 Q/K 掩码和全部 **6,860,128,256** 个参数，只修改同层的 O 投影。两个开发集均未证实权重高斯闭包能改善困惑度。用 128 个真实 token 做一次教师前向和 32 次学生注意力重放后，PG-19 PPL 降低 0.090%，仍远离本项目的 +2% 保质门槛。 [逐项配对结果与权重哈希](attention_output_repair.csv)

| 同掩码修复 | 构造 token | PG-19 PPL 相对 Cross6 | C4 PPL 相对 Cross6 |
| --- | ---: | ---: | ---: |
| 权重矩，自身注意力质量 0.25 | 0 | −0.002% [−0.015%, +0.012%] | +0.004% [−0.005%, +0.013%] |
| 权重矩，只拟合上下文方向 | 0 | −0.0004% [−0.015%, +0.015%] | +0.008% [+0.001%, +0.016%] |
| 真实前缀，固定教师残差输入 | 32 | −0.020% [−0.076%, +0.028%] | −0.006% [−0.033%, +0.019%] |
| 真实前缀，固定教师残差输入 | 128 | −0.090% [−0.139%, −0.036%] | −0.022% [−0.047%, +0.001%] |

Cross6 的 PG-19 和 C4 PPL 分别比完整教师上升 5.52% 和 3.14%。表中区间按 PG-19 50 篇、C4 128 篇的相同文档配对重抽样 10,000 次。所有学生均用 BF16、滑动层普通 RoPE、全局层 YaRN 复评。真实校准使用独立 WikiText-2 训练集首篇的指定前缀。两档分别进行一次教师前向，并在原教师每层的同一输入、相同旋转表和因果掩码下调用学生注意力模块。两档均不运行反向或更新 Q/K。 [原开发结果](layered6.md)

## 从少量 Q/K 交互误差到 O 投影

零校准方式用权重传播出的层输入均值与协方差。对 Query 和 Key，用二阶矩近似原归一化分母。当前 token 条件下，历史位置 Value 的高斯指数倾斜形成线性项 \(VC K^\top\bar R Q x/\sqrt d\)。\(\bar R\) 按因果窗口中每种相对位置的出现次数平均，滑动层和全局层分别使用原旋转频率与 YaRN 缩放。将该项与自身 Value 的线性项相加，并保留历史 Value 均值。用按头的岭回归估计 O 投影的修正，同时惩罚对原 Value 变异及均值的影响。每个头的权重改变量被限制在原 O 投影范数的 5% 内。

有限窗高斯恒等式的独立诊断显示，2,048 token 下预测误差与真实分支误差方向几乎正交。实际误差的约 96% 投影来自正文位置注意力重分配。用同一短前缀的真实注意力输出替代闭包后，PG-19 上能修复一小部分误差，C4 的变化区间跨零。两种结果都支持优先改善 Q/K 掩码在长上下文中的交互保留。 [有限窗口与真实正文诊断](stein_softmax/README.md)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
base=/tmp/dry_disutil_20261218/query_layered_frontier/cross6
out=/tmp/dry_disutil_20261218/query_attention_fold
python scripts/fold_attention_output_repair.py --pruned "$base" \
  --moments results/query_stein_softmax_native/moments --output "$out/folded6"
python scripts/calibrate_attention_output_repair.py --pruned "$base" \
  --tokens 128 --output "$out/real128"
```

闭包的另一个对照加 `--self-mass 0`，真实短前缀加 `--tokens 32`，分别指定新的输出目录。权重矩通过 [分支诊断的复跑命令](stein_softmax/README.md#复跑) 生成，构造只读取逐层权重矩文件。评分采用 [Cross6 的开发配置](layered6.md)，并在两个任务中提供同一教师、Cross6 与修复学生。
