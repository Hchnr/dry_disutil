# 820 个更新坐标的原生实体复验

前一轮在同一个计算进程中，用两道已拟合题验证了按更新幅度取每行前 410 个坐标的回退规则。本轮冻结这一规则，保存新的 BF16 实体，重载后检查它在整道适配题册、独立留出和两道更早修复上的影响。[原坐标回退实验](../readout_coordinate_ablation.json) · [实体复验协议](protocol.json)

两行各自按 BF16 完整写回与原权重的绝对差排序，平手优先保留列号较小的坐标。保留处逐字节复制完整写回的 BF16 值，其余坐标复用原学生。对落盘文件独立重算排序并核对允许改变的字节，比较原学生其余张量及辅助文件。坐标排序与写回只使用两个冻结的权重检查点。[实体清单与物理核验](physical.json)

实际改动仅为输出头第 **422** 和 **10839** 行各 **410** 个 BF16 坐标。其余 **356** 个权重张量逐字节一致。整模物理参数量仍为 **6,933,386,752**，与完整写回和原学生相同。该规则压缩的是写回改动的支持集，产物与原模型一样以完整 BF16 权重供原生推理加载。

三份权重在每组题内部同卡重新加载、重新生成。ADAPT 与两道旧修复均在 GPU 1，CHECK 在 GPU 3，组内沿用原生 BF16 SDPA、左填充四行批和 768 词元贪心上限。对轨迹的比较包含实际终止词元，严格执行仍要求自然终止并通过全部断言。

## 同卡自由生成结果

| 题组 | 原学生严格通过 | 完整写回严格通过 | 820 坐标严格通过 | 稀疏与完整写回逐词一致 | 稀疏与原学生逐词一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ADAPT | 2/12 | 4/12 | 4/12 | 10/12 | 7/12 |
| CHECK | 3/12 | 3/12 | 3/12 | 10/12 | 8/12 |
| 两道旧修复 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |

全部 **78** 次生成均自然终止。稀疏实体完整保留了两道拟合修复的生成词元，ADAPT 新增的通过题仍只有 `filter_sensor_patch` 和 `nth_distinct_tile_arrangement`，比原学生提高 **16.67 个百分点**，逐题配对重采样 95% 区间为 **［0.00，41.67］**。CHECK 的通过题号三臂完全相同。固定规则用完整写回 **12.0%** 的改动坐标保住了本题册上的严格执行结果，ADAPT 与 CHECK 各有两条生成轨迹仍有变化。[逐题配对及真实 EOS 回执](paired.json)

CHECK 上，稀疏与完整写回有分歧的两题，也恰好是完整写回同卡重跑时已出现波动的 `fifo_inventory_sales` 和 `first_sensor_intersection`。后者在旧的完整写回回执中触顶，本次三臂均自然终止，且均未通过断言。原学生同卡重跑在 `fifo_inventory_sales` 上也有词元波动，所有旧、新原学生的严格判定一致。[完整写回重跑核对](archived_full_check_recheck.json) · [原学生重跑核对](archived_parent_recheck.json)

## 复跑

需要本地冻结的原学生和完整写回检查点。复跑从仓库根目录启动，两个评测进程可分别用 GPU 1 和 GPU 3 执行。[执行入口](../../../../../scripts/eval_olmo3_execution_panel_sparse_readout.py)

```bash
export PYTHONPATH=src:scripts:.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -m scripts.eval_olmo3_execution_panel_sparse_readout export
.venv/bin/python -m scripts.eval_olmo3_execution_panel_sparse_readout evaluate --gpu 1
.venv/bin/python -m scripts.eval_olmo3_execution_panel_sparse_readout evaluate --gpu 3
.venv/bin/python -m scripts.eval_olmo3_execution_panel_sparse_readout compare
```
