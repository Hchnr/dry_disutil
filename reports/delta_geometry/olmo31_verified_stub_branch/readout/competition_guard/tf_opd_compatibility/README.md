# 10 轨迹 TF-OPD 的固定词表兼容性

按两套评测的统一 tokenizer SHA 要求，`tf_opd_10trace` 未登记。TF-OPD 的原生文件 SHA 为 `a8c8767b8e1e295680be0cd1f6b758c6329df18aaa985fd5ccd730a52d43ac9b`，而独立代码与紧凑算术规约都要求 `73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca`。两个评测注册表保持原样，未生成任何输出。

| 既有冻结题册 | 原生 TF-OPD 分词与现有输入 ID 一致 | 输入使用改名词元 | EOS ID 与解码文本一致 |
| --- | ---: | ---: | ---: |
| 独立代码两措辞 | 72/72 | 0/72 | 2/2 |
| 紧凑算术两措辞 | 72/72 | 0/72 | 2/2 |

两 EOS 为 100257 和 100265，分别解码为 `<|endoftext|>` 和 `<|im_end|>`。词表共有 100,278 个 ID。不同的是 100256 以及 100266–100275，共 11 个保留标记。题册一侧记为 `<|extra_id_0|>` 到 `<|extra_id_10|>`。TF-OPD 一侧依次为 `<|system|>`、`<|user|>`、`<|assistant|>`、`<think>`、`</think>`、`<functions>`、`</functions>`、`<function_calls>`、`</function_calls>`、`<answer>`、`</answer>`。共同输入与 EOS 仍留下一个实测问题，生成时如果写出这些 ID，两档的正文、围栏或答案解析可能看到不同文本。当前收据只验证输入与词表，可由独立原生 tokenizer 协议另测保留符号发出频率与得分影响。

## 核验的实物和预算

本地正式参照把已存的两个原生 TF-OPD 分片逐值打包为单份权重。CPU 重新读取当前单片权重，SHA256 为 `8b8c70f759c9f35be96d520a52b8c8db395f8627d2f0185d6cebc18ffc4ee5c9`，表头实测 355 个 BF16 张量、7,298,011,136 个参数。它和两行稠密件、原正文稠密写回同参，比 0.466% 窄体多 34,013,184 个参数。

TF-OPD 固定筛查 32 条生成轨迹，保留 6 条算术和 4 条代码，闭式求解以 3,628 个回放输入词元和零反向传播构造权重。本项目原正文写回使用 8 个旧函数的 49 处正文分歧，并保护 1,728 个代码和 13,485 个算术决策。这个比较匹配稠密参数预算，两个方法用的是不同构造样本和计数口径。

```sh
PYTHONPATH=src:scripts:. .venv/bin/python -B -m scripts.audit_olmo31_tf_opd_competition_compatibility
```

[逐位打包权重原始回执](../../../../tf_opd_code31_reference/formal_reference/checkpoint.json) · [两分片构造收据](../../../../tf_opd_code31_reference/tf_opd.json) · [CPU 兼容性回执](compatibility.json) · [复核入口](../../../../../../scripts/audit_olmo31_tf_opd_competition_compatibility.py)
