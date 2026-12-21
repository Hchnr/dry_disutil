# OLMo 2 7B 零文本 FFN 扩张档

使用 [3.343081% 方案](../olmo2_ffn_gaussian_fold/README.md) 的权重矩排序、两通道局部折叠和同一个 2.653% Q/K 起点，将每层 FFN 裁剪量从 128 翻倍到 256，宽度从 11,008 减到 10,752。实际导出 7,004,286,976 参数，比教师少 **4.032687%**。在 3.343081% 的两种同预算对照评分前锁定这一个扩张档。构造使用 0 个校准 token、0 次模型前向和 0 次反向。两个独立 2K 语料均通过 +2% 的配对区间上界门槛。

原生 OLMo 2 BF16、2K 口径保持一致。先在原 PG-19 开发集与 C4 开发集配对评分。如果两域的相对教师 PPL 增幅 95% 区间上界均不超过 +2%，进入同门槛的 PG-19 与 C4 独立留出。

## 开发集

| 数据 | 教师 PPL | 3.343% PPL | 4.033% PPL | 相对教师变化及配对 95% 区间 | 相对 3.343% 变化及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PG-19，50 篇 / 97,678 token | 11.2280 | 11.3039 | 11.3923 | +1.463% [+1.253%, +1.678%] | +0.782% [+0.662%, +0.915%] |
| C4，128 篇 / 222,399 token | 11.0752 | 11.1441 | 11.2205 | +1.312% [+1.195%, +1.450%] | +0.686% [+0.613%, +0.764%] |

[开发结果](development.csv)、[相对 3.343% 的配对区间](budget_paired.csv)、[逐篇 NLL](per_document.csv)、[开发门槛判定](development_decision.json)

## 独立留出集

| 数据 | 教师 PPL | 3.343% PPL | 4.033% PPL | 相对教师变化及配对 95% 区间 | 相对 3.343% 变化及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PG-19，100 篇 / 198,697 token | 11.0935 | 11.1734 | 11.2655 | +1.550% [+1.388%, +1.732%] | +0.825% [+0.738%, +0.917%] |
| C4 第二分片，128 篇 / 224,231 token | 11.0884 | 11.1665 | 11.2380 | +1.349% [+1.220%, +1.497%] | +0.640% [+0.573%, +0.713%] |

这多移除了 50,331,648 个权重，在原生 2K 独立口径下相对 3.343% 档付出约 0.64%–0.83% 的额外 PPL。

[独立结果](holdout/summary.csv)、[逐篇 NLL](holdout/per_document.csv)、[独立门槛判定](holdout/decision.json)

## 复现

候选 SHA-256 为 `d2c0b23226a6b14053be801c01422b55b4f694f4a49c00b58b1e8e98d9a15fd9`，构造约 101.3 秒，峰值显存分配 15.20 GiB。评分前逐元素检查了两个检查点的非 FFN 张量。

[构造冻结](plan.json)、[构造脚本校验](preconstruction.sha256)、[评分前校验](predevelopment.json)、[独立留出冻结](holdout/freeze.json)

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
plan=reports/query_compact/olmo2_ffn_gaussian_fold_4pct/plan.json
result=results/olmo2_ffn_gaussian_fold_4pct
mkdir -p "$result"
sha256sum scripts/olmo2_ffn_gaussian_fold.py "$plan" scripts/olmo2_plane_validation.py \
  scripts/query_layered_frontier.py src/drydistill/weight_moments.py > "$result/preconstruction.sha256"
.venv/bin/python -u scripts/olmo2_ffn_gaussian_fold.py --plan "$plan" --device cuda:6
.venv/bin/python -u scripts/score_olmo2_ffn_gaussian_fold.py --plan "$plan" --device cuda:6
.venv/bin/python -u scripts/score_olmo2_ffn_gaussian_holdout.py --plan "$plan" --device cuda:6 freeze
.venv/bin/python -u scripts/score_olmo2_ffn_gaussian_holdout.py --plan "$plan" --device cuda:6 score
.venv/bin/python scripts/report_olmo2_ffn_budget.py \
  --reference reports/query_compact/olmo2_ffn_gaussian_fold/plan.json --expanded "$plan"
```
