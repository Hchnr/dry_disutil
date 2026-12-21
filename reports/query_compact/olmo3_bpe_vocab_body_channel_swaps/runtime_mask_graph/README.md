# 固定 OLMo 3 7B 实体的原生与静态图解码对照

学生固定为权重 SHA-256 以 `c4282737f122` 开头的 7.396698% 物理减参实体，共 6,758,199,296 个参数。继续使用原冻存英语、阿拉伯语、日语、中文的四份原文。同一原文各档都通过精确字节往返，学生各路径共用同一模型对象、词表、逐层 FFN 形状与紧凑 Q/K 权重。教师按自己的原生词表编码。[实体锁与原配对计时](../wiki40b_mask_only/native_device_pairs.json)

## 原 16 对测量

| 指标 | 完整教师中位 | 学生中位 | 逐对比值的中位变化 |
| --- | ---: | ---: | ---: |
| 分词端 CPU | 1.060 ms | 1.208 ms | +13.45% |
| Prefill CUDA | 108.511 ms | 126.554 ms | +9.57% |
| 原始请求到首词 | 113.797 ms | 131.868 ms | +10.10% |
| 逐词 CUDA 事件 | 29.925 ms | 38.409 ms | +30.01% |
| 逐词墙钟 | 29.926 ms | 38.410 ms | +30.01% |

原测试在 cuda:0 进行，另有进程占用约 22,450 MiB。设备在开始和结束时分别为 75% 和 100% 利用率。学生在 16 对中都较慢，教师先跑的八对中位差是 +34.85%，学生先跑的八对中位差是 +23.61%。两种逐词间隔接近，把差距定位在首词之后的完整 CUDA 时间线。CUDA 事件跨度仍包含发送算子间隙和共享设备的调度等待，原记录无法拆出 FFN、注意力或权重读取各自的贡献。

## 同设备执行路径

学生首先尝试已有的 head-major 静态 KV 和 CUDA Graph，再尝试保持原生投影归一化的静态 packed 或静态 Flash 路径。每个候选都先核对四份原文各 33 个贪心词元。通过的路径与教师原生、学生原生、教师静态 Flash 四臂同卡交错计时。所有路径使用相同的原生 prefill，静态路径在首词后把 KV 写入固定缓存。稳态单步和包含缓存转换的单步均单列。在另一次有分段 CUDA 事件的探测中，分别统计注意力、其中的 Q/K 投影、FFN、输出头和其余开销。[独立计时实现](../../../../scripts/bench_fixed_olmo_mask_graph.py)

新 cuda:2 默认配置的 16 对把学生原生相对教师原生的稳态单步差距复现到 **+37.29%**。分段探测的中位时间如下。Q/K 投影区间包含在注意力行里。所测 CUDA 事件包含算子间的发送间隙，探针的开销也包含在这组数字中。[四臂原始计时、分段探测与 GPU 状态（公开摘要）](paired.public.json)

| 原生分段，毫秒/步 | 完整教师 | 固定学生 |
| --- | ---: | ---: |
| 整步（含探针） | 29.390 | 40.706 |
| 注意力 | 17.658 | 28.704 |
| 其中 Q/K 投影 | 3.126 | 12.498 |
| FFN | 4.560 | 4.313 |
| 输出头 | 0.331 | 0.274 |
| 三大模块之外 | 6.983 | 6.881 |

两个中位整步的差为 11.316 ms，Q/K 投影的中位差为 9.373 ms。紧凑投影除减小矩阵外，还为原生注意力恢复零填充坐标、估计 RMS 分母并执行额外的运算。当前实测支持把主要差距定位到 Q/K 投影，FFN 的中位耗时反而较低。分段中位数各自统计，差值用于定位量级。

全 head-major 图把同一学生的中位单步从 34.463 ms 降到 13.649 ms，计入请求级缓存转换后为 13.728 ms。它通过了最初四份原文的贪心对照，在正式交错中只通过 14/16 次。两次失配出现在英语原生生成发生分叉时。固定 cuBLAS 工作区和 PyTorch 确定性设置后，head-major、静态 packed、静态 Flash 在四份原文上都至少有一份无法逐词重现原生输出，因而不将全图加速列为保持输出一致的执行路径。[默认四臂（公开摘要）](paired.public.json) · [确定性复核](deterministic_pairs.json)

英语原生的首次分叉出现在第 10 个生成词元，两个 ID 为 7097 和 5623，前 9 个词元相同。固定同一权重、原文和已生成前缀，在另一张 H100 上重放该位置 8 次。前两名始终是这两个 ID，6 次完全并列于 10.375，2 次仅相差 0.0625，即该数值区间的一个 BF16 间隔。这个范围解释了原生贪心对小数值变化的敏感性。历史配对保存的是生成 ID，logit 差来自固定前缀复测。[原生分叉位重放](english_native_branch_probe.json)

## 仅重放原生 Q/K 投影

可切换路径为 64 个紧凑 Q/K 模块分别捕获 batch 1、单词元的原生前向。图内使用原权重和原运算顺序，实际注意力、动态 KV 缓存、FFN 和输出头仍经原生入口，多词元 prefill 使用普通前向。切换上下文退出后恢复普通前向，开启期间同一模型实例限定同一 CUDA 流串行推理。64 个紧凑投影在核验输入上与普通前向逐位相同。另一张 H100 上独立重载后，用公开的 `model.generate` 对英日两份原文分别执行普通、开启、退出恢复三种模式，生成的 8 个贪心词元逐一相同。[可切换实现](../../../../src/drydistill/compact_projection_graph.py) · [原生生成 API 实测](generate_api_smoke.json)

| 确定性三臂，四原文各 4 次，每次 32 个稳态单步 | 原生 prefill CUDA 中位 | 请求到首词中位 | 稳态墙钟中位 |
| --- | ---: | ---: | ---: |
| 教师原生 | 73.790 ms | 79.662 ms | 34.325 ms/步 |
| 学生原生 | 105.794 ms | 108.801 ms | 59.603 ms/步 |
| 学生仅 Q/K 图 | 112.836 ms | 119.915 ms | 36.237 ms/步 |

学生仅 Q/K 图相对同一学生逐对中位 **−39.39%**，相对原生教师逐对中位 **+2.45%**。在这 16 次交错中，保持前缀后生成的 **528/528 个贪心 ID 一致**。独立分段探测中，学生 Q/K 投影中位从 30.611 降至 8.354 ms，注意力从 51.309 降至 24.286 ms。新增图的 CUDA 分配为 34,604,032 字节，约 33.0 MiB。该收益在固定 cuBLAS 工作区和 PyTorch 确定性条件下测得。首词没有显示收益，设备在测试期与其他进程共享。[确定性 16 对、分段探针与显存（公开摘要）](qk_graph_pairs.public.json)

## 128 步请求复核

在同一张 H100 用原英语、日语各四次交错复跑，首词后延续 **128 步**。各组继续使用同一原文和各自原生词表。固定 cuBLAS 工作区及确定性运算后，两个学生原生提示各自在重复请求中稳定，图重放与原生在 8/8 个请求、**1,032/1,032 个贪心 ID** 一致。[128 步交错原始记录（公开摘要）](qk_graph_long_pairs.public.json)

| 确定性三臂，已驻留权重及已录制图 | 原生 prefill CUDA 中位 | 请求到首词中位 | 稳态墙钟中位 | 完整请求墙钟中位 |
| --- | ---: | ---: | ---: | ---: |
| 教师原生 | 61.126 ms | 66.380 ms | 34.752 ms/步 | 4.527 s |
| 学生原生 | 128.010 ms | 132.865 ms | 60.595 ms/步 | 7.895 s |
| 学生仅 Q/K 图 | 117.430 ms | 119.727 ms | 35.639 ms/步 | 4.654 s |

逐对中位显示，图重放相对学生原生降低 **41.56%** 稳态步时和 **40.96%** 端到端请求时间。相对完整教师，稳态步时仍高 **2.89%**，端到端请求仍高 **3.24%**。端到端包括分词、首词和随后的 128 步，图录制是独立的一次性成本。两份原文的首词结果方向不一致，多词元 prefill 在两种学生路径调用同一原生实现。[逐请求数据（公开摘要）](qk_graph_long_pairs.public.json)

首次构造 64 个图并同步的墙钟成本为 **668 ms**。增量 CUDA 活跃分配 **33.0 MiB**、增量保留显存 **162.0 MiB**，捕获峰值增量活跃分配 **33.1 MiB**。两种学生路径的单请求临时显存中位都为 **468.3 MiB**，这里不包含预先驻留的图和参数。设备仍被其他进程共享，这组短上下文、batch 1、确定性配置的数值仅覆盖本次测量。[录图、显存、GPU 状态及测量协议（公开摘要）](qk_graph_long_pairs.public.json)

## 每层合并 Q/K 图的对照

同一层的 Q 和 K 读同一个残差输入。将两次原生投影放在同一张图中，Q 调用先触发录制的双投影，随后在收到同一个输入对象的 K 调用中取出配对结果。其他输入形状继续使用普通实现。使用同一紧凑学生在另一张共享 H100 上测英日两个原文各 4 次、每次 128 步，32 张成对图和 64 张独立图分别都逐词复现了 **1,032/1,032** 个原生学生 ID。成对图比独立图的单步耗时逐对中位低 **1.15%**，比该卡的学生原生低 **39.48%**，比原生完整教师高 **4.48%**。首词耗时相对独立图变化 **+0.10%**。[四臂逐请求数据（公开摘要）](paired_qk_128.public.json) · [成对实验实现](../../../../scripts/bench_compact_qk_pair.py)

在单独的设置实验中，每次都用新进程重载同一学生，先用相同形状热身 Q/K，然后按“独立、成对、成对、独立”顺序计时。独立图的同步捕获为 **198.94、195.26 ms**，成对图为 **147.03、190.31 ms**，两档中位数相差 **14.43%**。成对图的活跃分配少约 **0.25 MiB**。样本为每档两次，这些数字对应已经热身的录图过程。[独立第 1 次](capture_order/1.json) · [成对第 1 次](capture_order/2.json) · [成对第 2 次](capture_order/3.json) · [独立第 2 次](capture_order/4.json) · [设置实验入口](../../../../scripts/audit_compact_qk_capture.py)

## 独立入口

在初始化 CUDA 前设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 和 `PYTHONPATH=src:scripts`。正常重载实体后构造一次图对象，并按需开启同一 CUDA 流上的原生生成。下面以 Student 现有可见词表为请求入口。

```python
from pathlib import Path

import torch

from compression_nll import load_checkpoint
from drydistill.bpe_visibility import VisibleBPE
from drydistill.compact_projection_graph import CompactProjectionGraphs
from drydistill.olmo_rope import olmo_layer_rope

checkpoint = Path("/tmp/dry_disutil_20261218/olmo3_bpe_visibility/vocab_body_swap_sliced")
device = "cuda:2"
torch.use_deterministic_algorithms(True)
torch.cuda.set_device(device)
model = load_checkpoint(checkpoint, device)
tokenizer = VisibleBPE.from_pretrained(checkpoint)
graphs = CompactProjectionGraphs(model)
text = "This native request keeps the same model and vocabulary."
ids = tokenizer.encode(text, add_special_tokens=False).ids
prompt = torch.tensor([[model.config.eos_token_id, *ids]], device=device)

with torch.inference_mode(), olmo_layer_rope(model, enabled=True), graphs.active():
    generated = model.generate(
        input_ids=prompt,
        attention_mask=torch.ones_like(prompt),
        pad_token_id=model.config.eos_token_id,
        do_sample=False,
        max_new_tokens=32,
    )
```

原生路径与仅 Q/K 图的交错测量可分别使用 `scripts/bench_fixed_olmo_qk_graph.py` 和 `scripts/bench_fixed_olmo_qk_graph_extended.py`，传入 `--device cuda:2 --output` 以及新的输出路径。
