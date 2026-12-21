# 将开发归档中的一次正确分叉写入权重

以已通过独立重载的 `joint_b1_b4_causal_archive_graft` 为起点，完整保留原有 4,542 个分叉位置及各自的 logit 间隔下限。新增 `alternate_zone_counts` 的同一对 B1/B4 实测正确序列。B4 维持原始开发归档的四个提示及顺序，同时保护两条已经自然通过的同行轨迹。剩下一条原生失败题保留在批次中，作为无约束的填充项。

| B4 位置 | 任务 | 约束 |
| --- | --- | --- |
| 0 | `tiled_ballot_margins` | 113 token 原生正确轨迹，带 EOS |
| 1 | `alternate_zone_counts` | 111 token 单次释放正确轨迹，带 EOS |
| 2 | `trim_repeated_sections` | 只保留原始提示及同行位置 |
| 3 | `nonempty_diagonal_totals` | 98 token 原生正确轨迹，带 EOS |

拟合只允许改动起点已有的输出行。编译成功要求在物理 BF16 权重重新加载后验证全部新旧位置，然后在原生 B1/B4 贪心生成中逐条检查注册轨迹、正确性及 EOS。新增任务在两个形状都必须在 128 token 预算内完成。原有 B1 的短错误成本保护仍须通过。

自由生成保留每个已注册批次。早期修复组的最后两个任务仍使用原始 B2，新增任务使用独立的真实 B4。最终报告记录每批任务及其顺序。

首次模型更新修正了新任务的两个分叉，却在两个原本正确的 B1 位置压低了应该获胜的同一行 1797。将这两个旧位置加入求解后，拟合中的原生 BF16 全词表读取满足了全部 4,975 个位置，其中新增位置 433 个。

物理写入只改动输出层的 1797 行，共 2,389 个 BF16 坐标，行差的 L2 范数为 0.006061，相对原行的 L2 范数为 0.4456%。另 356 个张量保留相同的物理字节，模型仍为 6,933,386,752 个参数。

在另一块 H100 上单独加载后，新增任务的 B1 和 B4 自由生成都精确复现 111 token 的正确轨迹，末 token 为 100257，六条原始断言全部通过。[归档定点复核（公开摘要）](focused_native_gpu2.public.json)

GPU4 的独立物理重载通过全部 4,975 条位置约束，逐条核对目标 token、全词表赢家和原有 logit 间隔下限，未发现失败或不可编辑冲突。[独立重载收据](reloaded.json)

| GPU4 无干预自由生成 | 严格正确 | 精确复现注册路径 | 新任务生成长度 |
| --- | --- | --- | --- |
| B1 | 19/19 | 20/20 | 111 token，自然 EOS |
| B4 分组 | 22/22 | 25/25 | 111 token，自然 EOS |

原 B1 短错误对照仍在 65 token 生成 EOS，符合原预算。新增任务从起点模型的 101-token 错答变为 111-token 正解，说明一次可竞争选择能够通过很小的权重改动固化。结果来自已有开发与构造归档，无新增独立测试或训练数据。[精确自由生成收据](free_exact_groups.json)

[单次释放的原始轨迹（公开摘要）](../archive_prefix_bridge/earlier_dev_code/verified_releases.public.json) · [冻结编译协议](protocol.json) · [拟合收据](fit.json) · [物理差异](physical_delta.json)

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
export PYTHONPATH=src:scripts:.
.venv/bin/python -m scripts.olmo3_compile_alternate_zone_archive fit --gpu 4
.venv/bin/python -m scripts.olmo3_compile_alternate_zone_archive verify --gpu 4
.venv/bin/python -m scripts.eval_olmo3_alternate_zone_archive_groups
```
