# 用正交变换补偿被删的 RoPE 平面

在 OLMo 3 7B 的 **6.00003% 减参**档上，固定两侧删减掩码和 **6,860,128,256** 个参数。把部分被删 Query 方向转移到保留坐标后，解析估计的 attention logit 平方误差降低了 2.20%–2.45%。实际语言建模 PPL 的变化绝对值均低于 0.06%，三种修复在 PG-19 上均未改善点估计。 [模型摘要与配对区间](orthogonal_repair.csv)

| 同掩码修复 | 预计 logit 误差变化 | PG-19 开发 PPL 相对原裁剪学生 | C4 开发 PPL 相对原裁剪学生 |
| --- | ---: | ---: | ---: |
| 各向同性输入矩，正交修复 | −2.199% | +0.038% [0.000%, 0.076%] | −0.030% [−0.052%, −0.009%] |
| 词嵌入二阶矩与单位阵各半，正交修复 | −2.450% | +0.025% [−0.010%, +0.062%] | −0.020% [−0.043%, +0.001%] |
| 各向同性输入矩，线性最小二乘 | −2.321% | +0.060% [+0.019%, +0.102%] | −0.032% [−0.059%, −0.006%] |

PG-19 和 C4 的开发样本分别为 50 篇、128 篇。基线是同一预算的跨层输出度量纯 Q/K 裁剪学生，PPL 为 12.8542 和 12.3938。配对比较按文档重采样 10,000 次。构造读取零校准 token，无教师前向和反向。矩阵估计把可见位置对按出现次数加权，使用各层实际 RoPE 频率及滑动窗口。所有实测路径都使用滑动层普通 RoPE、全局层 YaRN。[原预算对照](layered6.md)

## 修复的计算对象

固定精确的原归一化分母，采用独立输入的二阶矩近似，期望 logit 平方误差对 Query 行变换 \(R\) 为二次式。设 \(G\) 为原 Query 权重在该输入矩度量下的行 Gram，\(H\) 为保留 Key 旋转后与自身的期望内积，\(B\) 为保留 Key 与原 Key 的交叉项，\(T\) 为原 Key 的对应完整项。将 Query 侧实际增益和掩码折入这三项后，最小化

\[
\langle G, R^\top H R-R^\top B-B^\top R+T\rangle_F.
\]

用岭方法得到线性修复的方向，取其反对称部分，并用 Cayley 变换探索原权重附近的正交变换。每头只用权重代理目标在固定步长 0、0.125、0.25、0.5、1 中选择，包含原压缩模型。正交性保证裁剪前的 \(\|RW_qx\|_2^2=\|W_qx\|_2^2\)。物理导出时再用等秩记录近似新删去行的 RMS 能量，因此低秩补偿和 BF16 的误差仍存在。无正交约束的线性对照沿用原来的 RMS 补偿行。[解析实现](../../src/drydistill/rope_repair.py) · [逐项与显式位置枚举对照](../../tests/test_rope_repair.py)

CoPE 也把含 RoPE 的 Q/K 恢复写成耦合的二次问题。其论文用校准激活估计输入并在稀疏权重上重建，也观察到局部 logit MSE 改善后 PPL 的收益很小且不一致。这里检验的是只读权重情况下、保持投影 RMS 能量的固定结构裁剪。现有结果支持在该预算用任务分数验证局部代理的改进幅度。 [CoPE 附录 B.4、C](https://arxiv.org/html/2612.14972v2#A3)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
base=/tmp/dry_disutil_20261218/query_layered_frontier/cross6
out=/tmp/dry_disutil_20261218/query_rope_repair
python scripts/repair_rope_planes.py --pruned "$base" --output "$out/rotated6" \
  --report results/query_rope_repair/rotated6.json
```

加入 `--embed-prior .5` 生成词嵌入矩档，加入 `--unconstrained` 生成线性对照。各档分别指定独立的输出与报告。用 [6% 开发评分协议](layered6.md) 中的 `compression_nll.py` 命令，在两个开发集上用同样的输入对照 `cross6`。
