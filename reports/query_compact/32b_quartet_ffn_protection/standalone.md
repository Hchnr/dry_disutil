# OLMo 32B 4.045168% 独立权重包

本地包位于 `/tmp/dry_disutil_20261218/olmo32b/quartet_ffn_protection/standalone`。它包含完整的 **30,929,622,016** 个 BF16 参数、14 个实际权重分片、707 个张量、索引、分词器与原生推理配置。按实际存储计，BF16 张量使用 **61,859,244,032 B**，另有 safetensors 头和配置。14 个分片都是独立文件，没有链接指向原教师或原覆盖层。导出逐张量比对实际 BF16 位，加载时核对文件哈希和物理形状。[独立导出收据](standalone_export.json)

加载器直接使用独立目录中的全部张量，专用形状清单恢复各层的紧凑 Q/K 和逐层 FFN 宽度。分层 RoPE 使用项目现有原生入口。同一实物需要使用项目加载器与形状清单。权重包放到另一可读目录后可用对应路径加载。

```python
import torch
from export_olmo32b_quartet_standalone import load_standalone
from drydistill.olmo_rope import olmo_layer_rope

model = load_standalone(checkpoint_directory, ["cuda:0", "cpu"])
with torch.inference_mode(), olmo_layer_rope(model):
    result = model.generate(input_ids=input_ids, max_new_tokens=16)
```

从仓库根目录运行时可使用 `PYTHONPATH=src:scripts:.`。输入 ID 使用包内的原分词器。示例的 CUDA 与 CPU 分层加载需有足够可用显存。

已在 CPU 和 H100 原生模型入口各做两条前缀与实际单步解码，完全从独立目录读取权重。校验器在这个阶段拒绝打开目录外的任何 safetensors，然后另装载原已验实物的覆盖层入口进行同设备比较。每种设备的 **3,008,340** 个全词表输出、两次交付 ID 与两次各 **64 层**的有效 KV 均逐位一致。H100 的验证将后段权重留在主机内存，实际算子仍在 GPU 执行。[CPU 核验](standalone_native_parity.json) · [H100 核验](standalone_native_parity_cuda.json) · [重载实现](../../../scripts/export_olmo32b_quartet_standalone.py) · [测试入口](../../../scripts/check_olmo32b_quartet_standalone.py)
