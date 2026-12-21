# OLMo 2 7B 端到端对角权重矩

固定 [4.032687% 完整权重矩候选](../olmo2_ffn_gaussian_fold_4pct/README.md) 的参数预算和 Q/K 起点。每层删掉 256 个 FFN 通道，宽度由 11,008 变为 10,752，实际导出 7,004,286,976 参数。使用原始权重切片，校准 token、教师模型前向、反向次数均为 0。原生 2K 两域独立复评通过 +2% PPL 增幅上界。

先前的 [E 对照](../olmo2_ffn_diagonal_control/README.md) 仍以完整协方差传播来计算输出敏感度。本轮在所有层之间只传递残差均值与逐坐标方差，用同样的逐坐标状态计算每层输出敏感度和 FFN 通道分数。

## 构造

令残差为均值 `μ`、逐坐标方差 `v`。从所有词嵌入行的均值与方差初始化。Attention 使用原有的固定自位置质量 `s=0.25` 和 8 个独立上下文分量。对权重变换 `A = O V`，估计输出均值 `A μ`，以及方差 `(s² + (1−s)²/8) · (A⊙A) v`。应用局部 post-RMS 增益后，向新残差方差加入来自同位残差的交叉项，其归一化前形式为 `2 s · diag(A)⊙v`。

FFN 先以 24 阶 Gauss–Hermite 积分计算每个 SwiGLU 通道的二阶矩，积分保留同一通道 gate 和 up 的协方差。令 `L` 为这些通道对残差的一阶期望导数、`D` 为下投影、`B = D L`。输出方差取 `(B⊙B)v` 加上经 `D⊙D` 汇聚的各通道剩余方差，另保留残差交叉项，其归一化前形式为 `2 diag(B)⊙v`。用同一个局部 post-RMS 导数估计各下投影列的输出敏感度，乘以通道二阶矩得到排序分数。

持久的残差矩状态从一个 4,096 维均值和一个 4,096×4,096 协方差矩阵缩为两个 4,096 维向量。每层仍计算 Attention 与 FFN 的权重变换矩阵。

## 开发集验证

质量使用和完整候选相同的原生 OLMo 2 BF16、SDPA、2K 文档位置及 PPL 配对 bootstrap。开发集两域相对教师的 95% 区间上界均须不超过 +2%，条件满足后才能按同门槛进入独立 PG-19 和 C4。

| 开发集 | 教师 PPL | 全矩折叠 PPL | 对角无折叠 PPL | 对角相对教师及配对 95% 区间 | 对角相对全矩折叠及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PG-19，50 篇 / 97,678 token | 11.2280 | 11.3923 | 11.3647 | +1.217% [+1.016%, +1.439%] | −0.242% [−0.409%, −0.071%] |
| C4，128 篇 / 222,399 token | 11.0752 | 11.2205 | 11.2175 | +1.285% [+1.136%, +1.480%] | −0.027% [−0.139%, +0.092%] |

[开发结果](development.csv)、[逐篇 NLL](per_document.csv)、[同预算配对结果](budget_paired.csv)

全矩折叠与对角无折叠同时改变传播和折叠。[全矩无折叠对照](../olmo2_ffn_full_nofold_control/README.md) 固定原全矩删除集合、保留原始 FFN 切片。单独去掉折叠的配对变化为 PG-19 −0.00008% [−0.01747%, +0.01682%]、C4 −0.00259% [−0.01031%, +0.00507%]。两者均使用原始切片时，对角传播相对完整传播的变化为 PG-19 −0.242% [−0.407%, −0.074%]、C4 −0.024% [−0.137%, +0.094%]。

## 独立留出验证

| 留出集 | 教师 PPL | 全矩折叠 PPL | 对角无折叠 PPL | 对角相对教师及配对 95% 区间 | 对角相对全矩折叠及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PG-19，100 篇 / 198,697 token | 11.0935 | 11.2655 | 11.2349 | +1.275% [+1.103%, +1.471%] | −0.271% [−0.392%, −0.153%] |
| C4 第二分片，128 篇 / 224,231 token | 11.0884 | 11.2380 | 11.2414 | +1.380% [+1.234%, +1.564%] | +0.031% [−0.084%, +0.145%] |

评分前核对了 259 个非 FFN 权重及 96 个 FFN 张量。非 FFN 权重逐元素相同，FFN 张量逐元素等于本层保留通道在原矩阵中的切片。候选权重 SHA-256 为 `420a071e3caa442a56ca9a4b09dcc976b8f754b2ed16a6baa15a9abf9f2bb21b`。

[留出结果](holdout/summary.csv)、[逐篇 NLL](holdout/per_document.csv)、[留出判定](holdout/decision.json)、[实际权重校验](export_audit.json)

## 权重排序耗时

在同一张 H100 与同一个已加载的教师上运行完整协方差排序和逐坐标排序。两者均计算嵌入矩和逐层矩，每层选择 256 个删除通道，计算阶段均无折叠。各预热一次，然后以交替顺序做 6 组配对。GPU 有共享负载，下表只报告此次交替观测中的构造阶段。

| 排序方法 | CUDA 事件中位耗时 | 墙钟中位耗时 | 超过常驻模型的峰值分配 |
| --- | ---: | ---: | ---: |
| 完整协方差 | 838.3 ms | 839.7 ms | 1.581 GiB |
| 逐坐标方差 | 320.7 ms | 323.0 ms | 1.012 GiB |

每组全矩耗时与对角耗时之比的中位数为 **2.65 倍**，范围为 2.35–2.74 倍。一次实际对角导出中，基座权重校验、加载教师、读和切片、写盘及校验分别用时 24.8、4.8、9.9、42.4 秒，冷启动排序的 CUDA 耗时为 0.69 秒。额外峰值来自排序运行的 PyTorch 分配统计。

计时中的全矩排序逐层复现了冻结的删除掩码。对角传播和全矩共删除 2,823/8,192 个相同的通道，每层交集中位数为 65.5/256。把全矩残差方差的对角值作为参照，对角闭包的逐层相对 L2 偏差中位为 0.988。这是两个权重闭包之间的差距，配对 PPL 体现最终模型的真实影响。

[配对计时原始记录](profile.json)、[逐层矩差异和通道交集](layer_comparison.csv)

## 复现

[冻结方案](plan.json)、[构造校验](preconstruction.sha256)、[评分前校验](predevelopment.json)、[独立留出冻结](holdout/freeze.json)

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
plan=reports/query_compact/olmo2_ffn_diagonal_propagation/plan.json
out=results/olmo2_ffn_diagonal_propagation
mkdir -p "$out"
sha256sum "$plan" scripts/olmo2_ffn_diagonal_propagation.py scripts/olmo2_ffn_gaussian_fold.py \
  scripts/score_olmo2_ffn_gaussian_fold.py src/drydistill/weight_moments.py > "$out/preconstruction.sha256"
.venv/bin/python -u scripts/olmo2_ffn_diagonal_propagation.py --plan "$plan" --device cuda:3 export
.venv/bin/python -u scripts/score_olmo2_ffn_gaussian_fold.py --plan "$plan" --device cuda:3
.venv/bin/python -u scripts/olmo2_ffn_diagonal_propagation.py --plan "$plan" --device cuda:3 profile
.venv/bin/python -u scripts/score_olmo2_ffn_gaussian_holdout.py --plan "$plan" --device cuda:3 freeze
.venv/bin/python -u scripts/score_olmo2_ffn_gaussian_holdout.py --plan "$plan" --device cuda:3 score
.venv/bin/python scripts/report_olmo2_ffn_budget.py \
  --reference reports/query_compact/olmo2_ffn_gaussian_fold_4pct/plan.json --expanded "$plan"
```
