# Qwen2.5-1.5B 3.109334% 独立发布包

正式通过质量门的 **1,495,715,072 参数**检查点已复制到独立目录 `/tmp/dry_disutil_20261218/qwen15b_rank128_ffn_matched_merges/release`。完整目录 **3,005,004,588 字节**，其中张量 **2,991,468,856 字节**，新增清单 **868 字节**，新增张量和参数均为零。文件没有软链，不与正式源目录共享 inode。已在另一个工作目录通过离线 strict load 实际运行。 [发布哈希和文件大小](release_receipt.json) [独立离线装载回执](standalone_reload.json)

已核实可沿用旧解码清单的条件。新旧 `vocabulary.safetensors` 和 `tokenizer.json` 字节相同，151,936 个逻辑 ID 的映射、124,635 个原样词表行、25,170 个秩 128 词表行及残差解码格式均不变。输入补偿所依赖的第 1 层输入 RMSNorm 增益和 Q、K、V 四张 BF16 张量逐位相同。发布包重建的词典、父词银行和尺度通过原指纹约束，固定的 **786,432 字节** FP32 输入投影和原生输出因子也与 3.109334% 正式入口逐位相同。 [前置权重条件](old_manifest_applicability.json) [新清单](qwen_input_complement.json) [运行张量核对](exactness.json)

## 两组真实 B2×320 原生请求

英语／俄语组两段前缀及档案续词均为原样词元。C4／俄语组的两个前缀有 **8、0** 个近似词元，档案强制续词有 **1、0** 个。两组实际重新读取 ID 映射确认。 [分词触发条件与冻结输入](protocol.json)

| 位置 | 独立发布包对正式评测入口 |
| --- | --- |
| 两组完整预填 | **1,280 个位置，194,478,080 个 BF16 logits** 逐位相同。每组 28 层的有效 KV 逐位相同。 |
| 每组 32 步 forced 与 fixed-budget free | **256 个位置，38,895,616 个 BF16 logits** 逐位相同。预测 ID 以及各模式 28 层的有效 KV 相同。 |
| 普通 EOS 贪心 | 两组各 8 步实际生成 ID 和完整词表 logits 相同。 |
| 可选快速入口 | 同时通过 hinted prefill、融合词表输出、固定 B2 输入和标准缓存输入的两套四模态复核。 |

旧快速入口在新实体上的上述检查为位级功能验证。后续在同一发布实体上做了两组四角色交错的真实贪心计时，快速入口相对同权原生改善，但对完整教师的配对上界仍超过 +5% 门槛。 [完整位级报告](exactness.json) [本实体时延](balanced_b2_greedy/README.md)

## 本地调用

```python
from pathlib import Path

import torch
from tokenizers import Tokenizer
from drydistill.qwen_input_complement import load_qwen_input_complement

path = Path("/tmp/dry_disutil_20261218/qwen15b_rank128_ffn_matched_merges/release")
device = "cuda:0"
tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
model = load_qwen_input_complement(path, device)
ids = tokenizer.encode("请用一句话回答。", add_special_tokens=False).ids
tokens = torch.tensor([ids], device=device)
full_ids = model.generate(tokens, attention_mask=torch.ones_like(tokens), max_new_tokens=16)
continuation_ids = full_ids[:, tokens.shape[1]:]
```

可用校验脚本的 `standalone` 模式从非源目录再次加载。将 `--path` 指向发布目录，并用 `--out` 指定新的探针回执路径。 [发布和校验脚本](../../../../scripts/release_qwen15b_3109334_input_complement.py) [正式加载器](../../../../src/drydistill/qwen_input_complement.py)
