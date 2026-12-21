# Qwen2.5-1.5B 等掩码 SwiGLU 输出折回

原多域 FFN 掩码同参通过两套 OPUS 六语评测和英语项目通用验收，原 C4 独立上界仍超过严格 +2%。再按 C4 局部风险换 50 对通道只能小幅改善 Web，并造成俄语回退。本实验固定原多域平衡实体的 FFN 掩码和多语词表，测试把被删通道的部分输出折回已有 down 投影权重。在同一掩码上做闭式拟合，无反向传播和新增权重参数。[多域掩码](../qwen15b_multilingual_ffn/README.md) · [英语锚定换槽](../qwen15b_anchored_ffn/README.md)

原七域训练轨迹及先前追加的 C4 train 合计 7,168 个上下文位置。按预先确定的文档窗口切分成 4,608 个拟合位置和 2,560 个审计位置。每层从真实多域学生 SwiGLU 入口读入保留通道激活，并用教师原 gate/up 切片在同一个输入上重建 64 个已删通道。按拟合域等权相关性选 256 个已有接受列。用标准化的闭式岭回归预测删除激活，再乘其原下投影，直接回写这些保留列。单列改变量范数最多为原范数的 3%，整层改变量最多为原 Frobenius 范数的 0.3%。

在保留的训练窗口中实际以 BF16 重跑局部线性层。只有 C4 探针误差下降至少 5%、八域至少六域改善、各域恶化最多 1%、域等权平均误差下降至少 3% 的层，才写入已有 BF16 down 权重。独立 C4 使用此前未评测的官方 validation shard 05。OPUS validation 剩余合格文档按固定哈希取每语最多 48 篇，印地语只剩 24 篇，日语只剩 47 篇。两者全部保留。候选若没有任何层达到训练探针门槛，则没有新实体晋级。[冻结方案](plan.json)

## 实测结果

**28 层中有 0 层通过联合门槛。** C4 保留探针有 26 层局部误差下降，逐层相对误差变化的中位为 **−1.126%**。只有第 2 层达到 C4 改善至少 5% 的门槛，其 C4 局部误差下降 **5.819%**、八域等权下降 **7.503%**，但俄语保留探针误差上升 **5.449%**，超过事前规定的 +1%。八域至少六域改善的条件有 28 层达到，等权平均至少改善 3% 有 9 层达到，各域最大恶化不超过 1% 有 27 层达到。没有新权重实体，128 篇独立 C4 和 263 篇新 OPUS 文档没有打开评分。[原生 BF16 逐层审计](training_audit.json)

最多 256 个既有列上的闭式折回通常能减少一部分局部误差，但这次在保留训练窗口得到的 Web 改善很小。两个不同干预都在第 2 层出现了较高的俄语局部风险。原英语锚定换槽在该层有最多的 13 对交换及全网最高的俄语训练风险比，本轮达到 C4 局部门槛的这一层同样损伤俄语。这是两个代理测量的共同定位，整模俄语回退由哪个层引起还没有单层干预的验证。[换槽逐层数据](../qwen15b_anchored_ffn/construction.json)

## 复跑

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
trial=/tmp/dry_disutil_20261218/qwen15b_fold_ffn
mkdir -p "$trial/cuda_cache" "$trial/triton_cache"
curl --fail --location 'https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-validation.00005-of-00008.json.gz?download=true' -o "$trial/c4_validation_shard05.gz"
export CUDA_CACHE_PATH="$trial/cuda_cache" TRITON_CACHE_DIR="$trial/triton_cache"
.venv/bin/python scripts/score_qwen15b_multilingual_ffn_fold.py freeze
.venv/bin/python -u scripts/score_qwen15b_multilingual_ffn_fold.py run
```
