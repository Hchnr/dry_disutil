# 保留符号位的 32B 无损 Key 缓存

沿用 **30,792,293,480 参数**的共享输出行成品和同权分段图。每头 RoPE 平面的两个 K 归一化增益均为零时，有限激活经过旋转后在两轴都为 BF16 零。零的正负符号可随位置和旋转角改变。缓存保留其他 BF16 值，将这些轴每 16 个符号位合在一个 16 位字里。原生 `DynamicCache` 保持长度、滑窗淘汰和 V 存储行为，进入原 SDPA 前恢复含符号位的完整 K。该方案只改变请求缓存表示，权重文件与已验收模型相同。 [冻结协议](protocol.json) · [逐层实际布局](layout.json) · [缓存实现](../../../../../../../../../scripts/olmo32b_exact_signed_key_cache.py)

合成探针对混合正负零的非连续输入逐位检查 **5,861,376** 个 K 值，包括多次追加和滑窗淘汰。实物检查用单张 H100 的 PG-19 单请求、C4 双请求和超过 4,096 滑窗的 PG-19 单请求，比较实际 24 步全部 BF16 读出、交付 ID、64 层在原长度与掩码口径下的有效 K/V。耗时对照使用相同模型和相同计算图，仅改变 K 的缓存表示，稠密缓存用两臂 A/A 监控测量波动。 [合成探针](signed_fixture.json) · [冷载原生逐位复核](parity.json) · [耗时原始记录](rounds.json)

## 实际节省

64 层的 65,536 个 K 坐标中有 **17,262** 个在各自 RoPE 平面的两轴均满足零增益条件。K 每个位置跨层写入 **48,274 个 BF16 元素和 1,102 个 16 位符号字**。布局索引在模型实例上一次保存，共 512 KiB。三种请求都逐位复现完整输出和有效 K/V，常驻缓存按实际底层张量存储字节数统计。PG-19 3,584 样本最终的 62,264,034 个可省 K 坐标包括 **9,619,593 个负零**。保留这些符号使规约之前的所有原生缓存比特都可复现。 [逐层宽度](layout.json) · [实际缓存字节和零符号](parity.json)

| 前缀与批量 | 原 K/V 字节 | 新 K/V 字节 | 实际减幅 | 整请求变化 |
| --- | ---: | ---: | ---: | ---: |
| PG-19，1 × 3,584 | 945,553,408 | 828,975,168 | **12.329%** | +2.680%［+2.659%, +2.707%］ |
| C4，2 × 1,280 | 683,147,264 | 598,921,344 | **12.329%** | +2.693%［+2.642%, +2.741%］ |
| PG-19，1 × 4,608 | 1,108,803,584 | 972,186,874 | **12.321%** | 仅验证滑窗淘汰的缓存和输出 |

包括压缩和展开临时区，较两个稠密臂的中间水平，前两组请求的 CUDA 峰值额外分配各少约 **107 MB** 和 **71 MB**。恢复完整 K 会增加少量时间。两个计时形状的首词分别增加 **0.293%** 和 **0.477%**，词间中位数分别增加 **4.046%** 和 **3.564%**。在 4,608 词元检查中，滑窗层继续只保留末尾窗口，全局层保留完整请求历史。 [配对时间](timing.json) · [实际逐轮峰值](rounds.json) · [审计回执](outcome.json)

两种缓存沿用同一图执行路径。双请求第一次送入输出头的末位置切片不连续，因此可选输出图只覆盖这组的后 23 步，首词的输出头仍按原生调用。缓存压紧测量包含首词和后 23 步，分段解码图及输出头回退在两个缓存对照中一致。 [分段图调度](../split_request_runtime/README.md)

## 复现

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 \
  PYTHONPATH=src:scripts:. .venv/bin/python scripts/bench_olmo32b_exact_signed_key_cache.py \
  --gpu 7 --output /tmp/olmo32b-signed-cache-replay
```

自有请求可直接使用缓存接口。每次请求由 `create()` 生成私有缓存。在单卡上 `load_candidate` 同时接收同一个设备作为模型两半的放置位置。模型在首次前向前已经一次性还原 Q/K 增益，循环内使用原生模型入口。

```python
import torch
from tokenizers import Tokenizer

from olmo32b_exact_shared_output_rows import OUT, ROLE, load_candidate, shared
from olmo32b_exact_signed_key_cache import SignedKeyCache
from open_olmo32b_cached_packed_gain import cache_gains

device = torch.device("cuda:7")
torch.cuda.set_device(device)
checkpoint = OUT / ROLE
tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
ids = tokenizer.encode("Explain how to count the words in a list.", add_special_tokens=False).ids
tokens = torch.tensor([ids], device=device)

with torch.inference_mode():
    model = cache_gains(load_candidate(checkpoint, [device, device]))
    cache = SignedKeyCache(model).create()
    generated = []
    with shared.olmo_layer_rope(model):
        for _ in range(24):
            current = model(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = current.past_key_values
            tokens = current.logits[:, -1].argmax(-1, keepdim=True)
            generated.append(tokens.item())
    print(tokenizer.decode(generated))
```
