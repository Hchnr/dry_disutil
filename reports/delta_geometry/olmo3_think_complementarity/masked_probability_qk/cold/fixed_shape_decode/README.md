# 固定物理形状后复验 7B 的教师融合

上一轮在同一份权重上变更原生 B1、B4、B8 队列时，批大小、预填填充、缓存邻居一起改变了数学轨迹和部分程序的近并列分差。本轮沿用两个原样的 7B 权重实体和已评过的 40 道数学、24 道程序。先检验同一提示的固定输入形状能否挡住这些数值变化，再比较完整生成。构造与评估均保持相同分词器及 **7,298,011,136** 个参数。[原生批形对照](../prefix_cross_batch/README.md) · [本轮冻结协议](protocol.json)

## 执行路径

逻辑队列容量与实际计算宽度独立。任一提示按自身长度向上对齐到 64 词元桶，同组预填始终补足 8 个物理行。预填在独立暂存 KV 中计算，随后按目标槽索引写入正在服务的 KV。补齐行只能在暂存中写入。逐词解码也始终用 8 路计算图，不活跃逻辑行设为长度零。FlashAttention 固定使用一段 K/V 归约。选词由相同 BF16 输出的原生最大值决定。注册的最大提示桶为 192 词元，32 层额外预填暂存占 **768 MiB**，逻辑 B4 每步也执行 8 个物理行。该路径用于控制算术条件。[固定形状实现](../../../../../../src/drydistill/olmo_fixed_shape_decode.py) · [推理批次不变性的原始工程分析](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)

## 验证范围

使用旧拟合与监控材料中冻结的 8 条历史。目标提示在 B1、B4、B8 更换槽位与同批邻居，其已生成词元保持相同。检查预填后、完整固定历史后的全部有效 K/V，以及每一步的完整 BF16 词表。另用同样输入测量默认原生路径。完整生成沿用旧 64 题，B8 正序，B4 反序，记录实际词元和结束状态，原有题目与评测规则保持一致。

## 同历史核验

每份权重在 B1 对 B4 及 B1 对 B8 的各次比较中，均核对 **22,963,662** 个完整词表 BF16 logits、**188,481,536** 个预填 K/V 值及 **246,415,360** 个完成时 K/V 值。固定形状的四次比较全部逐位一致。B4 更换了六条历史所在的槽，B8 更换了七条。默认路径在同样对照中产生大量 BF16 差异，逐位不变性来自完整的固定形状路径。[原插值实测](mixed_history_proof.json) · [前缀后验实测](prefix_posterior_history_proof.json)

同一批固定历史中，两份权重的默认 B8 与固定形状在这三种核验字段均逐位一致。默认 B4 的预填有效 KV 仍与固定形状逐位相同，强制生成前缀后，完成时的缓存会变化。这个对照定位到逐词解码也会引入差异，即使预填缓存和后续输入词元相同。[B1、B4、B8 的原生与固定形状摘要](mixed_history_proof.json)

## 完整轨迹复评

对两份权重分别反转队列顺序并把逻辑容量从 8 减到 4。每份 **64/64** 道题的完整交付词元、结束状态与打分都逐题一致。对照原生 B8 时，两份权重各有 **42/64** 道词元和结束均一致。

| 检查点 | 固定形状数学（B4、B8 相同） | 固定形状程序（B4、B8 相同） |
| --- | ---: | ---: |
| 原插值 | 17/40 | 12/24 |
| 前缀后验 | 17/40 | 14/24 |

写回在数学上二得二失，程序二得零失。两域等权的配对差为 **+4.17［−2.50，+12.08］** 个百分点。程序点增益能够在固定算术下复现，数学点增益消失，综合区间跨零。这组旧题适合检查推理混淆，独立泛化仍按新题评测。[两种逻辑容量的逐题配对](result.json)

两位完整教师也通过了相同八条历史的 B1、B4、B8 逐位核验，再用和学生完全相同的固定 B8 路径作答。数学端点在数学、程序分别严格通过 **28/40、3/24**，Think 为 **10/40、12/24**。后验实体的等权得分为 **50.42%**，相对每次重采样重选的最强完整教师为 **+9.17［−5.00，+20.42］** 个百分点。[实际端点得分与配对](actual_teachers/result.json) · [数学端点逐位见证](actual_teachers/anchor_history_proof.json) · [Think 逐位见证](actual_teachers/think_history_proof.json)

## 复跑

H100 80 GB，驱动 535.183.06，PyTorch 2.12 开发构建，FlashAttention 2.7.4，Transformers 5.6.2。冻结文件指向上轮已保存的模型及题册。

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/eval_olmo3_fixed_shape_decode.py freeze
for role in mixed prefix_posterior
do
  .venv/bin/python scripts/eval_olmo3_fixed_shape_decode.py prove --role "$role" --gpu 0
  for batch in 8 4
  do
    .venv/bin/python scripts/eval_olmo3_fixed_shape_decode.py score --role "$role" --batch "$batch" --gpu 0
  done
done
.venv/bin/python scripts/eval_olmo3_fixed_shape_decode.py summarize
.venv/bin/python scripts/eval_olmo3_fixed_shape_teachers.py freeze
for role in anchor think
do
  .venv/bin/python scripts/eval_olmo3_fixed_shape_teachers.py run --role "$role" --gpu 0
done
.venv/bin/python scripts/eval_olmo3_fixed_shape_teachers.py summarize
~~~
