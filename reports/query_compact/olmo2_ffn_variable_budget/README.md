# OLMo 2 7B 的 4.722% 同预算变宽 FFN

固定 [已验证的 4.033% 对角档](../olmo2_ffn_diagonal_propagation/README.md) 的 Q/K 压缩，以及它每层已删除的 256 个 FFN 通道。额外删除全局 4,096 个 FFN 通道，实际保存 **6,953,955,328 个参数**，相对教师减参 **4.722292%**。与 [均匀追加的单项排序对照](../olmo2_ffn_joint_budget_unary/README.md) 使用相同总参数和原始 FP32 保留切片。构造使用 0 个校准 token、0 次模型前向和 0 次反向。变宽档在两组开发集均产生更高的困惑度，未通过预定的 +2% 门槛。

## 冻结分配

每层计算一次完整的既定对角排序，逐层核对前 256 个与已验证档、前 384 个与均匀追加档的冻结删除集合相同。按这份固定顺序，将其后的 256 个通道组织为 16 个连续块。每块含 16 个通道，块代价是其通道分数和除以本层全部通道分数和。在全局依次选最小的可用下一块，每层最多追加 256 通道，直到恰好分配 4,096 个名额。排序、层号及块顺序确定同分时的选择。

| 实际 FFN 宽度 | 每层新增删除通道 | 层数 |
| ---: | ---: | ---: |
| 10,752 | 0 | 15 |
| 10,736 | 16 | 1 |
| 10,512 | 240 | 1 |
| 10,496 | 256 | 15 |

第 1–11 层维持旧删减量，包含在均匀档静态诊断中尾部代价较大的第 3、4 层。两档新增删除集合共用 2,064 个通道，另有 2,032 个删除名额换到了其他层。归一化新增代价之和为 0.001708，对应均匀档为 0.019732，相差 91.34%。这两个数是同一权重代理上的估计。

[分层宽度与代价](allocation.csv)、[16 通道边际](marginal_blocks.csv)、[构造冻结](plan.json)

## 原生评测

专用加载器从原生 OLMo 2 模型构造各层的 gate、up、down 形状，严格加载 BF16 权重，沿用 compact Q/K、FP32 RoPE 频率和原生 SDPA。原生评分脚本 SHA 保留在协议里。候选记录另带变宽适配器 SHA。评分前在同一个均匀检查点上用固定的 257 个合成 token 验证原生及变宽加载器输出，比较的 802,816 个 BF16 logits 逐元素相同。另逐张量检查候选物理形状及 FP32 权重切片。

在原 PG-19 开发集 50 篇及 C4 开发集 128 篇上做同文档、同 token、2K 配对评分。10,000 次文档 bootstrap 沿用原种子。两个域的相对教师 PPL 增幅 95% 区间上界均不超过 +2%，才进入原 PG-19 测试集与 C4 第二分片，使用同一门槛。

| 开发集 | 教师 PPL | 4.033% 对角 PPL | 4.722% 均匀 PPL | 4.722% 变宽 PPL | 变宽相对教师及配对 95% 区间 | 变宽相对均匀及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PG-19，50 篇 / 97,678 token | 11.2280 | 11.3647 | 11.4626 | 11.4919 | +2.350% [+2.082%, +2.650%] | +0.256% [+0.158%, +0.359%] |
| C4，128 篇 / 222,399 token | 11.0752 | 11.2175 | 11.3165 | 11.3547 | +2.524% [+2.259%, +2.873%] | +0.337% [+0.241%, +0.449%] |

对照保持层内排序，只调整了追加删除的位置。变宽档比均匀档的逐篇 NLL 更高的文档数为 PG-19 39/50 篇、C4 99/128 篇。直接将各层新增代价恢复到原始单通道分数再求和，变宽档为 0.001174，均匀档为 0.079525，表观代价降低 98.52%。归一化和原始分数的聚合都偏好变宽档，真实困惑度在两个域均偏好均匀档。这组实测检验的是整体跨层分配，无法把差异单独归因到某个层。

候选权重 SHA-256 为 `09d66d461191468cb351255d220bc32df456d46ad6438910cc6a011c95c16dc6`。96 个 FFN 张量与原权重的保留切片逐元素相同，259 个非 FFN 张量逐元素相同。首次评分因结果目录创建遗漏而在写出前停止，修复目录创建后重新跑完两域并保存结果。

[双域结果](development.csv)、[等预算配对](paired.csv)、[逐篇 NLL](per_document.csv)、[文档差距分布](document_delta_summary.csv)、[两种静态代价](static_diagnosis.json)、[门槛判定](development_decision.json)、[物理审计](physical_audit.json)、[BF16 适配器核对](adapter_parity.json)

## 复现

[构造校验](preconstruction.sha256)、[评分器校验](prescoring.sha256)、[评分前收据](predevelopment.json)

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
plan=reports/query_compact/olmo2_ffn_variable_budget/plan.json
out=results/olmo2_ffn_variable_budget
mkdir -p "$out"
sha256sum "$plan" scripts/olmo2_ffn_variable_budget.py scripts/olmo2_ffn_diagonal_propagation.py \
  scripts/olmo2_ffn_gaussian_fold.py scripts/olmo2_plane_validation.py \
  src/drydistill/weight_moments.py > "$out/preconstruction.sha256"
.venv/bin/python scripts/olmo2_ffn_variable_budget.py --plan "$plan" --device cuda:6
.venv/bin/python scripts/score_olmo2_ffn_variable_budget.py --plan "$plan" --device cuda:6 development
```
