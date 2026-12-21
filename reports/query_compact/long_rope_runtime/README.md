# 分层 RoPE 下的 8K 困惑度

OLMo 3 的训练配方只在全局注意力层使用 YaRN。项目固定的 Transformers 5.6.2 向每层传递同一套 YaRN 旋转张量，上游随后恢复了分层配置。本实验显式在滑动层使用普通 RoPE，在全局层沿用模型的 YaRN。权重、分词器和输入在前后两个运行时中相同。补丁兼容当时的旋转张量精度，这里的变化是区分两类注意力层。[OLMo 3 训练配方](https://arxiv.org/html/2512.13961v2#S3.SS6.SSS4) · [上游恢复按层策略](https://github.com/huggingface/transformers/pull/46911) · [项目适配](../../../src/drydistill/olmo_rope.py)

## 异常定位与复跑

先在相同教师权重上排查数值。一个 8K 样本的融合交叉熵与 PyTorch 交叉熵逐 token 最大差小于 0.000002。固定目标文本逐步增长可见历史时，三本书都在约 1.8K–2.3K 历史附近出现明显劣化。强制 math SDPA 和显式构建原生掩码都复现该变化。用较短输入整体平移位置编号时 PPL 变化很小。改为分层 RoPE 后，三个原样本的困惑度分别从 **189.46、59.58、166.38** 恢复到 **13.69、7.13、17.21**。数值核查（本地文件 `reports/query_compact/long_rope_runtime/numerical_audit.log`） · 后端对照（本地文件 `reports/query_compact/long_rope_runtime/backend_audit.log`） · 掩码与编号（本地文件 `reports/query_compact/long_rope_runtime/context_audit.log`） · 固定目标历史长度（本地文件 `reports/query_compact/long_rope_runtime/fixed_target_audit.log`） · 逐层改动（本地文件 `reports/query_compact/long_rope_runtime/layer_rope_audit.log`）

从 PG-19 测试的 100 本书按固定 ID 哈希取 48 本，使用新抽取的长文本。每个窗口最多 8,192 个 token，保留模型原生滑动窗口和全局注意力；每对相邻窗口共享一个 token，共评分 509,362 个目标 token。三个学生沿用先前冻结的实体权重，各自在长篇输入上均执行相同评分。所有结果均使用零校准构造的检查点。

| 模型 | 参数 | PPL | 相对教师，配对 95% 区间 |
| --- | ---: | ---: | ---: |
| 教师 | 7,298,011,136 | 10.3334 | — |
| Q/K 低增益裁剪，减参 2.691% | 7,101,612,032 | 10.3327 | −0.007% [−0.013%, −0.001%] |
| Q/K 加 FFN，减参 3.982% | 7,007,404,032 | 10.4476 | +1.105% [+1.054%, +1.159%] |
| 权重矩 Q/K 平面裁剪，减参 5.012% | 6,932,262,912 | 10.5031 | **+1.642% [+1.548%, +1.737%]** |

旧共享 YaRN 口径中教师 PPL 为 72.9304。它与纠正后的分数对应不同的运行时，不宜合并。表中数据取同一本书配对重采样 10,000 次。2,048 token 的 PG-19 和 C4 独立复评另有原数据和协议。这次长文本复查针对同样的模型和新的窗口长度。[8K 汇总](layer_rope_8192.csv) · [逐书数据](layer_rope_8192_per_book.csv) · [旧口径](shared_yarn_8192.csv) · [冻结模型和资料](source_freeze.sha256) · [程序哈希](scorer_freeze.sha256) · [2K 独立确认](../frontier_layer_rope.md)

## 复跑

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python scripts/prepare_pg19.py --split test --output data/pg19_long --characters 45056
python scripts/long_book_nll.py --olmo-layer-rope --context 8192 --books 48 --device cuda:0 \
  --output results/query_compact/long_nll_layer_rope \
  --models teacher=data/models/olmo-base \
    qk=artifacts/query_compact_qk/qk_gain_r16 \
    wide=/tmp/dry_disutil_20261218/query_compact/ffn_qk_wide \
    five=artifacts/query_compact_frontier/plane_moment_qk_only_5_r9
```
