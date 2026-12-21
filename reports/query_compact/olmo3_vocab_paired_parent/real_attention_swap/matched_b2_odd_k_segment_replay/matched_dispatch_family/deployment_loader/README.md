# 原生 OLMo 推理的可选奇宽 K 加载入口

`load_paired_parent_vocab_with_odd_k` 复用原双父节点词表加载器，由调用者显式指定运行时清单。默认加载器及原模型权重均保持原行为。已注册形状只包括本型号 H100 上实测的 B2×640 和 B2×1280。加载器核对实际 checkpoint 的权重、配置、词表和父节点文件摘要，以及软件、驱动、设备与确定性浮点策略。对每条主动登记的 CUDA 流逐层记录原生 CUDA 内核、CTA 和 K 分段，另用 BF16 全投影逐位核对。不同归约族、形状、Q/K 修复配置、非连续张量、未准备的流、训练或自动混合精度都会回到原路径。B2×640 第一层仍走原生的 FP32 工作区归约；单步解码也保持原路径。[模型和两条形状清单](manifest.json) · [短形状派发反事实](../short_b2_portability/README.md)

输出及信号量按每次调用在当前 CUDA 流分配。显式用 `model.odd_k_runtime.prepare_stream(graph=True)` 预验证非默认捕获流后，才在该流的 CUDA Graph 捕获中启用；没有预验证的流继续执行原生投影。该入口不替换进程全局 `torch.nn.functional.linear`，也不在不同请求或图池之间保存共享缓冲。这里记录的是正常原生模型的加载、推理和逐位一致性，之前独立 CUDA 图池的并发测试仍保留其原报告。[并发图池实测（公开摘要）](../short_b2_portability/request_and_concurrency/result.public.json)

## CUDA6 实测

原生 SDPA 使用同一实体、相同原始文本、分层 RoPE 及 EOS 屏蔽。两组各跑固定续写与自由续写，实际各出现 14、15 层替换，共比较 **256** 个完整词表 BF16 向量，以及全部交付 ID 和 32 层有效 K/V。两组均逐位一致。记录表明所有被登记的层在单步解码时走原生 K 路径。收据中 `eager` 和 `graph` 沿用通用比较器字段，在这四组全路径测试中分别表示停用和启用替换的原生推理。[冻结运行条件（公开摘要）](protocol.public.json) · [逐位检查（公开摘要）](result.public.json)

另在非默认流登记 CUDA Graph 能力。两种形状的全部 29 个形状与层组合在原生捕获派发检查中通过。调用同一部署入口捕获第 32 层并回放，两种形状都真实选择已登记内核，连同保留坐标和能量补偿槽的 K 输出逐位一致。在同一流完成登记前，实测调用原生分支。这组没有测端到端速度，长 B2 的 +5% 仍沿用原独立低干扰门。[长请求时延验收状态](../low_interference_confirmation/README.md)

## 使用方式

当前本地包位于 `/tmp/dry_disutil_20261218/olmo_odd_k_segments/deployment_bundle`，含清单及两个经过核验的 `.so`。已有审计二进制时可重新生成自包含包。运行时按清单相对路径加载核，无需实验脚本和报告目录。

~~~bash
PYTHONPATH=src:scripts:. python -m scripts.export_olmo_odd_k_runtime --output /tmp/olmo_odd_k_bundle
~~~

~~~python
import torch

from drydistill.olmo_odd_k_runtime import load_paired_parent_vocab_with_odd_k
from drydistill.olmo_rope import olmo_layer_rope

torch.cuda.set_device(6)
torch.use_deterministic_algorithms(True)
model = load_paired_parent_vocab_with_odd_k(
    checkpoint_path, "cuda:6", manifest="/tmp/olmo_odd_k_bundle/manifest.json"
)
with torch.inference_mode(), olmo_layer_rope(model):
    generated = model.generate(input_ids=input_ids, max_new_tokens=32)
~~~

`input_ids` 由原分词器生成并放在模型设备上。`model.odd_k_status` 给出总体状态，`model.odd_k_runtime.certification` 给出逐流、逐形状及逐层的校验结果。当前作用范围是使用原生紧凑 K 模块的推理入口，已经自行直接调用 Q/K 矩阵乘的可选运行时仍按各自实现执行。
