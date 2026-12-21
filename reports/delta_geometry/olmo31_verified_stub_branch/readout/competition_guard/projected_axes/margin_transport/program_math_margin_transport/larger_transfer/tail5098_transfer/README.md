# 5.098% 压缩主干上的完整读出头配对

选用既有 `tail_transport5098`，实际 **6,925,971,456** 个参数，比 7,298,011,136 参数的原稠密模型少 **372,039,680** 个。该模型用同一个 OLMo 3 分词器、32 层、4,096 维残差和完整输入词表。原 WikiText-2 困惑度相对同源教师增加 0.894%，三项通用准确率宏平均相对变化 +0.226 个百分点［−0.054，+0.518］。同一权重在原 PG19、C4、8K 试验保持语言建模验收。[原压缩质量](../../../../../../../../../query_compact/quality_gate.md) · [独立正文和长窗](../../../../../../../../../query_compact/layered_ffn_holdout.md)

该压缩主干从 OLMo Base 派生。当前两行和分差读出头从 Math3.1 派生。全量 tokenizer 摘要一致，两个源头均为 BF16 100,278×4,096。原生基础头和两行父头在 38 个有效修改行上的相对 L2 差为 8.7004%，单行最大为 39.94%。原基础头因此不能作为同一 38 行移植的逐位父头。实验向相同主干分别写入完整两行头与完整分差头，随后比较这两个固定实物。原主干 Q/K 坐标、变宽 FFN、完整输入表、规范化和其余张量保持原值。

旧 5.011615% FFN128 联合实物在其冻结全量 GSM8K 与 HumanEval 已获得 796/1,319 和 77/164。其 tokenizer 与当前每个共同词的 ID 相同，100,000 条 merge 相同，但 11 个特殊 ID 的字符串含义不同。更大的 6.14565% 同 tokenizer 实物使用了成对映射的输入表和辅助权重，需要另外的原生载入路径。同样支持普通加载的 6.00003% 通用认证件，在既定 PG19、C4 和 8K 短文的 +2% PPL 上界均未达标。[旧 FFN128 结果](../../../../../../../../math_delta_path_qk_ffn_budget/formal/README.md) · [6.14565% 单教师物理证据](../../../../../../../../../query_compact/olmo3_vocab_paired_parent/real_attention_swap/README.md) · [6.00003% 通用和独立正文](../../../../../../../../../query_compact/history_cross_confirmation/README.md)

## 可复现对照

从仓库根目录使用下列入口。分差臂和两行臂分别执行，头之外每一个模型分片字节均与原 5.098% 主干逐字节对照。评估使用已冷验实物、原冻结题、题内配对、未变的生成上限及严格停止条件。

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -m scripts.export_olmo31_tail5098_head_pair export
.venv/bin/python -m scripts.eval_olmo31_tail5098_head_pair code24 run --role two_line_tail5098 --group original_break --gpu 0
.venv/bin/python -m scripts.eval_olmo31_tail5098_head_pair code24 run --role two_line_tail5098 --group direct_break --gpu 1
.venv/bin/python -m scripts.eval_olmo31_tail5098_head_pair code24 run --role margin_transport_tail5098 --group original_break --gpu 0
.venv/bin/python -m scripts.eval_olmo31_tail5098_head_pair code24 run --role margin_transport_tail5098 --group direct_break --gpu 1
.venv/bin/python -m scripts.eval_olmo31_tail5098_head_pair code24 report
```

[构造及案例摘要锁](protocol.json)

两份独立 BF16 目录各有 **13,864,035,484** 字节。每个模型分片在完整输出头之外有 **13,030,507,192** 字节与原 5.098% 主干逐位一致。逐位读回的两版完整输出头各为 821,477,376 字节，模型对只在冻结的 38 行内不同。两个实物均通过 `load_variable` 的严格 CPU 冷载及实际参数复核。[检查点回执](checkpoints.json)

实减参数按张量拆分为 Q 投影 **181,522,432**、K 投影 **184,225,792**、FFN **6,291,456**。Q/K 两侧均保留 9 行分母补偿，FFN 宽度按层取 10,976、10,992 或 11,008。输入嵌入保持 100,278×4,096，V/O 保持原 4,096×4,096 形状。原压缩拟合权重与映射一并继承，评估无需估计新的 Q/K 或 FFN 方向。

## 原 Code24 冷载结果

| 固定读出头 | 原措辞 | 直接措辞 | 严格合计 | 两措辞都通过 |
| --- | ---: | ---: | ---: | ---: |
| 原两行 | 3/24 | 6/24 | 9/48 | 3/24 |
| 分差迁移 | 3/24 | 6/24 | 9/48 | 3/24 |

分差头新增两条严格通过，丢失两条，配对差 **0.00** 个百分点，95% 区间 **［−8.33，+10.42］**。生成词元与终止原因有 **28/48** 完全一致。其余 20 条轨迹的首个分岔均涉及被冻结的输出行。四条严格标签变化最早在第 13、23 或 40 个生成位置开始分岔。相比 1.612% 同源 Math3.1 正向主体上相同读出头的 4→12，本次 OLMo Base 上联合测试的代码增益消失。两次接收主干的预训练后权重与压缩预算都不同，实验只确认这次主干替换下的头效应。[原 Code24 配对](code24/comparison_two_line_tail5098_margin_transport_tail5098.json)

## 第四套原算术冷载结果

| 固定读出头 | 原措辞严格通过 | 重排措辞严格通过 | 合计严格通过 | 自然 EOS |
| --- | ---: | ---: | ---: | ---: |
| 原两行 | 2/36 | 0/36 | 2/72 | 54/72 |
| 分差迁移 | 2/36 | 0/36 | 2/72 | 52/72 |

分差版和两行版的严格标签逐题一致，配对差 0.00 个百分点，95% 区间［0，0］。两份 5.098% 实物相比自身的低基线均达到相同的统计判据，但绝对严格正确率只有 **2.78%**。同样的输出头放在 1.612% Math3.1 派生主干时分别为 **34/72** 和 **33/72**。在本次 5.098% 主干上，大多数错误已经自然结束，其中两行版 52 条、分差版 50 条；延长生成上限不能解释这批自然结束的错误。此次实验同时改变主干来源与缩宽预算，可以确认已验证的输出头无法单独把数学能力带过来。 [原算术同拓扑配对](fourth/comparison_two_line_tail5098_margin_transport_tail5098.json) · [旧 1.612% 直接对照](../matched_fourth/comparison.json)
