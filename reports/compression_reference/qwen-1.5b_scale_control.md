# Qwen2.5-1.5B 尺寸对照

锁定的基座修订为 `8faed761d45a263340a0528343f099c05c9a4323`。下载的单份 Safetensors 权重为 3,087,467,144 字节，已核验官方 LFS SHA256 `a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796`。按实际张量尺寸合计 **1,543,714,304** 个参数，严格重载所得参数量相同。模型有 28 层，隐藏宽度 1,536，原 FFN 宽度 8,960，输入和输出嵌入共享。[官方检查点](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323)

该检查点的 `tokenizer.json` 与 Qwen2.5-0.5B 基座逐字节相同。两者生成的四段校准序列共有 2,048 个 token，序列摘要完全一致。开发集也使用相同提示和 token。1.5B 的完整教师在 WikiText-2 验证集上 PPL 为 **9.5554**（60 篇文本，262,150 个预测位置），在 ARC-Challenge 验证集上为 **45.15%**（135/299）。这两项是教师参照。[分数与样本数](qwen-1.5b_teacher_validation.json)

| 整模减参目标 | FFN 对齐单位 | 最接近的统一宽度及减参率 | 达到目标的最大统一宽度及减参率 | 达到目标的最大逐层宽度总和及减参率 |
| ---: | ---: | --- | --- | --- |
| 5% | 128 | 8,320，5.349% | 8,320，5.349% | 234,112，5.005% |
| 5% | 256 | 8,448，4.279% | 8,192，6.419% | 233,984，5.043% |
| 10% | 128 | 7,808，9.628% | 7,680，10.698% | 217,344，10.011% |
| 10% | 256 | 7,680，10.698% | 7,680，10.698% | 217,344，10.011% |

只裁剪 FFN 中间通道时，每层每少一个通道就少 4,608 个参数。相同宽度总和对应相同整模预算，无论通道怎样分配到各层。逐层对齐、全局预算可把预算逼近预定减参率。比如 256 对齐时，至少减参 5% 的等宽模型需要减 6.419%，异宽模型可以减 5.043%。[按实读权重推算的结构和参数表](qwen-1.5b_widths.json)

```bash
export PYTHONPATH=src
python scripts/fetch_models.py qwen-1.5b
python scripts/ffn_width_budgets.py data/models/qwen-1.5b
python scripts/compression_nll.py --fused --device cuda:0 \
  --output results/v002_benchmark/qwen-1.5b/wiki_validation \
  --models teacher=data/models/qwen-1.5b
python scripts/compression_nll.py --fused --device cuda:0 \
  --data data/compression_arc --task arc_challenge_validation \
  --output results/v002_benchmark/qwen-1.5b/arc_validation \
  --models teacher=data/models/qwen-1.5b
```
