# OLMo 尾部嵌入的平衡双子空间

在已冻结的同一批 21,248 个原始 BF16 输入嵌入行上，比较原秩 512 嵌入和两组独立低秩因子。唯一划分规则是取全局第一条未保留主轴，也就是按特征值降序的第 513 轴，使轴上绝对值最大的分量为正，再按未中心化的行投影取中位数平衡分组。投影较低和较高的两组各 10,624 行，分别独立取秩 440 与 441。因子元素由 **12,976,128** 降至 **12,968,320**，少 **7,808** 个元素。这里核算的是嵌入因子，按原逻辑 ID 路由两组所需的元数据和推理开销未测。[唯一冻结划分和来源](protocol.json) · [原单侧嵌入](../olmo3_vocab_tail_sides/README.md)

重构误差为 $\lVert E-\widehat E\rVert_F^2/\lVert E\rVert_F^2$。同时比较 FP32 谱解、因子落盘 BF16 后以 FP32 做乘积，以及直接用 BF16 乘积恢复嵌入。各组词形用原 tokenizer 单独解码词元，再按 ASCII 字母、数字、其他符号、非 ASCII 和字节替代字符分组。实验只读取权重与词元字典，没有新数据、模型前向或新 checkpoint。

## 实测权重误差

| 计算方式 | 原秩 512 | 平衡双组秩 440/441 |
| --- | ---: | ---: |
| FP32 谱解 | 62.832506% | **62.538652%** |
| BF16 因子，FP32 乘积 | 62.832711% | **62.538858%** |
| BF16 因子，BF16 乘积 | 62.832806% | **62.538958%** |

BF16 落盘因子的平方重构误差下降 **0.293853 个百分点**，相对降 **0.468%**。两组分别下降 0.294520 和 0.293190 个百分点。原锚点的 100,278×4,096 嵌入权重核实与官方完整教师逐位相同。[完整统计](relative_weight_error.csv) · [源权重一致性](source_equivalence.json)

整体收益集中在 19,546 个含 ASCII 字母的词元，其 BF16 因子误差从 **63.199410%** 降到 **62.810955%**。其余 1,702 个 ASCII 词元的误差从 **57.075237%** 增到 **58.266708%**。两半中含字母词元分别为 9,794 和 9,752 行，因此这次切分没有把两类 ASCII 词形直接分隔。该指标衡量输入权重在因子化后的重构，实际 PPL 和端到端模型表现尚无本轮证据。[分类与两个半组](relative_weight_error.csv)

## 复跑

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/audit_olmo_split_tail_spectrum.py freeze
flock -n /tmp/dry_disutil_20261218/cuda7.lease .venv/bin/python -u scripts/audit_olmo_split_tail_spectrum.py run
```
