# OLMo 3 7B 的 5.098% 零文本档独立复评

从开发集选定的 **5.097823%** 档有 **6,925,971,456** 个参数，较教师少 **372,039,680** 个。它直接继承此前 **5.011615%** 档的全部 128 个 Q/K 投影与归一化增益张量。在原 Q/K 压缩之外，它从 20 个 FFN 层移除共 512 个中间通道，减少 6,291,456 个参数。按权重导出的注意力和 FFN 二阶矩分配宽度，构造使用 0 个校准 token，执行 0 次教师前向或反向。 [开发结果及方案](layered6.md) · [开发选型冻结记录](layered6_dev_freeze.json)

32 层的平均 FFN 宽度为 10,992。12 层缩到 10,976，集中在第 10–20 层和第 30 层。8 层保留 10,992，其余 12 层保留原宽 11,008，包括前八层和最后一层。 [逐层宽度及代价](layered6_ffn_budget.csv)

独立复评前已封存三套检查点、评分脚本、数据与协议的 SHA256。PG-19 使用未参与选型的测试集，C4 使用与开发集不同的第二分片。8K 协议取 PG-19 测试集内固定的 48 本书，使用长窗口与新抽取的文本片段。它检验上下文长度，和 2K 的 PG-19 测试共享书籍。沿用滑动层普通 RoPE、全局层 YaRN。历史日志上的 RoPE 适配器指纹不同，本轮把三套权重在相同源版本下同时重评。 [封存协议](layered_ffn_holdout_protocol.json) · [评分前 SHA256 清单](layered_ffn_holdout_freeze.sha256)

| 固定语料 | 教师 PPL | 5.0116% PPL 增幅及 95% 区间 | 5.0978% PPL | 5.0978% PPL 增幅及 95% 区间 |
| --- | ---: | --- | ---: | --- |
| PG-19 测试 100 篇，2,048 token | 12.0621 | +1.421% [+1.293%, +1.549%] | 12.2479 | +1.540% [+1.412%, +1.670%] |
| C4 第二分片 128 篇，2,048 token | 11.6497 | +1.249% [+0.872%, +1.725%] | 11.8064 | +1.345% [+0.959%, +1.833%] |
| PG-19 测试 48 篇，8,192 token | 10.3334 | +1.642% [+1.548%, +1.737%] | 10.5186 | +1.792% [+1.694%, +1.891%] |

两个独立 2K 语料与 8K 长文复查的配对区间上界均低于预定的 +2%。相对同输入下的旧 5.0116% 档，新增减参 6,291,456 个。对应的 PPL 增幅在 PG-19 2K 上为 +0.117% [+0.091%, +0.145%]，C4 2K 上为 +0.095% [+0.069%, +0.123%]，PG-19 8K 上为 +0.147% [+0.132%, +0.162%]。8K 评分覆盖 509,362 个目标 token。区间按书或网页配对重抽样 10,000 次。

三个语料的教师和旧 5.0116% 档逐篇 NLL 均与原日志一致，最大绝对差为 0。这里确认的是普通语言建模困惑度。 [独立评测汇总](layered_ffn_holdout.csv) · [逐篇 NLL](layered_ffn_holdout_per_document.csv)

## 复跑

~~~bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
sha256sum -c reports/query_compact/layered_ffn_holdout_freeze.sha256
models=(teacher=data/models/olmo-base
        frozen5=artifacts/query_compact_frontier/plane_moment_qk_only_5_r9
        tail_transport5098=/tmp/dry_disutil_20261218/query_layered_frontier/tail_transport5098)
out=results/query_layered_ffn_holdout
python scripts/compression_nll.py --fused --olmo-layer-rope --context 2048 --tokens-per-batch 16384 \
  --logits-chunk 4096 --device cuda:3 --task wiki_pg19_test --data data/pg19 \
  --output "$out/pg19_2048" --models "${models[@]}"
python scripts/compression_nll.py --fused --olmo-layer-rope --context 2048 --tokens-per-batch 16384 \
  --logits-chunk 4096 --device cuda:7 --task wiki_c4_confirmation --data data/query_frontier_confirmation \
  --output "$out/c4_2048" --models "${models[@]}"
python scripts/long_book_nll.py --olmo-layer-rope --context 8192 --books 48 --chunk 2048 --device cuda:3 \
  --output "$out/pg19_8192" --models "${models[@]}"
python scripts/report_query_layered_ffn_holdout.py
~~~
