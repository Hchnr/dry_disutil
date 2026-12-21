# APPS 扩展拟合集的原生基线和单词元反事实

使用先前冻结的 APPS 扩展拟合集 `[192:384]` 共 **192 道**。按原顺序核验题号、提示 SHA、参考实现和隐藏断言，逐项排除原 96+192 道拟合、64 道开发和 96 道盲测。此处执行的是扩展拟合集，结论不作为独立盲测收益。两臂分别为全尺寸固定列融合 `33a0a644ffb5…` 与完整 Code 3.1，均 **7,298,011,136** 参数。使用原 B12、896 上下文、384 新词元上限、原 tokenizer 和贪心调度。[冻结扩展切片和检查点](protocol.json) · [运行入口](../../../../../../scripts/eval_olmo31_fusion_branch_transport_extension.py)

## 完整原生基线

两臂均通过 **49/192**，双通过 **47** 道、双失败 **141** 道、各独过 **2** 道。两道 Code 独过均有原规则要求的早期发出分岔。

| 题 | 首个不同发出位置（从 0） | 融合词元 / Code 词元 | 原融合判定 |
| --- | ---: | --- | --- |
| `apps-train-04152` | 3 | 624 / 366 | 异常 |
| `apps-train-03698` | 19 | 78605 / 79556 | 语法失败 |

两臂各执行 **19,988** 个提示词元；融合发出 **24,847** 个，Code 发出 **24,217** 个。原始逐题词元、停因和实际执行结果保存在 `/tmp/dry_disutil_20261218/olmo31_fusion_branch_transport_extension/`。融合归档 SHA `14211f6f6976…`，Code 归档 SHA `f0a3e17fe47c…`。含加载和真实评分的记录用时分别约 **72 秒**与 **115 秒**，来自不同 GPU。

## 严格支持规则

对 Code 独过且首个发出词元分歧早于位置 96 的题，按原融合完整队列重放。保留 CUDA Graph 里的实际 BF16 头部输入和 logits 张量引用，按原 slot 与 cache length 读取分岔位置；如果分歧发生在第一个发出词元，则读取原生预填末位的头部输出。重放后做一对原生续写，两臂使用同一共同前缀，各只固定一个分岔词元。严格支持要求原题完整发出序列、停因和执行结果复现，固定原融合词元的控制完整复现原失败，固定 Code 词元的续写通过隐藏断言，且固定前缀单独未通过。原位置的同批 BF16 头部重算还须与原生输出逐位相同。[规则锁](protocol.json)

## 实测新增一条严格支持

全部 **192/192** 道复现原始融合队列的发出词元、停因、隐藏断言判定与完成顺序。两个候选的原生 BF16 头部都能以相同批形状重算出完全相同的全词表 logits。两案固定 Code 词元后都通过，只有 **`apps-train-03698`** 同时满足全部门槛。[完整支持回执与两条反事实](support.json)

| 题 | 原生融合减 Code logit | 强制原融合词元 | 强制 Code 词元 | 严格结果 |
| --- | ---: | --- | --- | --- |
| `apps-train-04152` | +0.03125 | 仍是异常；第 43、46 位与原序列不同 | 46 词元真实 EOS，通过 | 排除，控制输出未完全复现 |
| `apps-train-03698` | **0.0** | 384 词元完全复现，语法失败并触顶 | 259 词元真实 EOS，通过 | **保留** |

`03698` 的原生图第 **1,110** 次重放、slot **7**、cache length **155**，实发融合词元 78605 对应 ` conson`，Code 备选 79556 对应 ` vowels`；两者的 BF16 logit 都是 **11.4375**。完整原生头部输入和 100,278 个 logits 以 BF16 写到回执所指的 `support.safetensors`。独立 CPU 核验了接受态的键、维度和逐张量存储摘要。[特征键与校验值](support.json)

反事实两臂共消耗 **472** 个提示及强制前缀词元、发出 **689** 个新增词元；同调度融合重放另发出 **24,847** 个。支持阶段在 GPU2 含加载耗时 **82.17 秒**。本轮提供一条可复用原生状态，没有读开发集分数或修改模型权重。

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
runner=scripts.eval_olmo31_fusion_branch_transport_extension
.venv/bin/python -u -m "$runner" freeze
flock -n /tmp/dry_disutil_20261218/cuda2.lease .venv/bin/python -u -m "$runner" run fusion cuda:2
flock -n /tmp/dry_disutil_20261218/cuda0.lease .venv/bin/python -u -m "$runner" run code cuda:0
# 上面两条基线命令可并行；两份完成回执均落盘后取严格支持。
flock -n /tmp/dry_disutil_20261218/cuda2.lease .venv/bin/python -u -m "$runner" support cuda:2
```
