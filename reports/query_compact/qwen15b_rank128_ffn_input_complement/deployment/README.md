# 3.080678% Qwen 输入补写的本地部署

发布目录包含原有 Qwen 张量、词表、配置和 tokenizer，以及 868 B 的 `qwen_input_complement.json`。两份原张量文件合计 2,992,353,592 B，未增加存盘参数。资格验证版和发布版的模型文件指纹相同。直接从目录推导词表残差字典、精确父词和 FP32 输入投影，不再需要实验环境的预展开张量或完整教师。

```python
from drydistill.qwen_input_complement import load_qwen_input_complement

model = load_qwen_input_complement(checkpoint_dir, "cuda:1")
output = model(input_ids=input_ids, use_cache=True)
```

加载器核对词表、配置和主干文件指纹，也核对从原张量推导出的字典、父词库和残差比例。默认执行已完成质量验证的输入补写。可选入口复用已验证的 Qwen 词表预填与单词元重构，通过调用端的真实词元序列保留近似输入的有效批形。逐状态验证包含原 32 步强制与自由生成、全部 BF16 logits、所有预测 ID 和 28 层有效 KV。

重载后的系数、共享基、词表映射、精确行、输出残差索引与增益及输入投影，均与质量记录使用的入口逐值一致。真实词元的小测覆盖 B1 精确、B1 近似、B2 全精确、B2 全近似及两个混合顺序，所有输入向量逐位一致。EN/RU 和含真实近似词元的 C4/RU 两组 B2 真实请求，各做 32 步强制与自由生成。原生重载和固定形状优化路径都通过检查。每条路径合计核对 38,895,616 个 BF16 logits、256 个预测 ID 和 112 对完整有效层级 KV。[发布收据](release_receipt.json) · [逐位验证（公开摘要）](exactness.public.json)

## 同卡真实请求时间

H100 CUDA 1，B2×320 词元、续写 32 步，完整教师 A、同一完整教师 B、发布原生入口与同权重优化入口各自在 24 个四臂排列中轮换。EN/RU 使用每臂实际自由生成的词元重放，C4/RU 使用包含真实 8 个近似前缀词元与 1 个近似续词的原归档固定序列。下面是配对中位数与 95% 区间。两组的教 A/A 区间均在 ±5% 内，保留对应的教师比较。

| 请求 | 项目 | 优化相对发布原生 | 优化相对完整教师 | 教师 +5% 上限 |
| --- | --- | --- | --- | --- |
| EN/RU | 完整请求 | −7.95% [−9.05%, −6.81%] | +5.48% [+4.53%, +7.12%] | 未过 |
| EN/RU | 首词 | −10.56% [−14.64%, −6.23%] | +1.12% [−0.51%, +4.25%] | 通过 |
| C4/RU 混合 | 完整请求 | −8.91% [−11.37%, −7.46%] | +5.09% [+4.85%, +5.54%] | 未过 |
| C4/RU 混合 | 首词 | −4.88% [−10.12%, −0.93%] | +10.69% [+7.66%, +15.28%] | 未过 |

实际驻留的学生参数和缓冲共 2,997,520,064 B，教师共 3,087,429,120 B。该精确入口在两组上均比同权重原生入口缩短完整请求，仍有相对教师的整请求差距。所有数据均来自本次 3.080678% 实物的同卡实验。[同卡计时原始记录和配对区间（公开摘要）](timing.public.json)

同样的可选入口可用如下方式接入现有 Qwen 生成逻辑。`host_ids` 和 `input_ids` 需来自同一次分词，首轮用预填的向量，后续使用缓存及词元 ID。

```python
from drydistill.qwen_input_complement import BatchedInputComplement
from drydistill.qwen_parent_residual_kernel import FusedParentResidualOutput

vocabulary = model.get_input_embeddings()
logical = vocabulary.logical_rows.cpu().tolist()
prefill = vocabulary.prefill(input_ids.contiguous(), host_ids, logical)
model.set_input_embeddings(BatchedInputComplement(vocabulary).eval())
model.set_output_embeddings(FusedParentResidualOutput(model.get_output_embeddings(), True).eval())
output = model(inputs_embeds=prefill, use_cache=True)
```

真实逐词交付采用同卡四臂对比，和前述设备端积累输出的计时分别记录。所测两组逐词请求整段均满足教师 +5% 上限，混合提示首词仍未过。[流式部署与原始计时](actual_streaming/README.md)

面向设备端解码的无损缓存另行记录。它覆盖全部近似物理行，保存原 BF16 数值与少量批形补丁。两个原请求的固定与自由续写均完成逐位复核。[无损缓存、分布和位级核验](packed_decode_cache/README.md)
