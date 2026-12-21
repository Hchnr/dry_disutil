# 同调度重放的原生分岔状态核验

已恢复全部 **3 道**先前实测救回题的原生增量解码状态。`apps-train-04018` 的融合输出 `[`（58）和 Code 教师的备选 ` ==`（624）的 BF16 logit **同为 8.375**，原生 `argmax` 输出编号 58。完整 **96 道 seed 及 192 道 fit** 与历史原生轨迹的输出词元、停因、隐藏断言结果及完成顺序均一致。恢复这条状态之后仍只有 3 道，原冻结训练最低要求为 4 道。[seed 同调度回执](seed.json) · [fit 同调度回执](fit.json)

审计使用冻结全尺寸融合实体、原 B12、上下文 896、384 生成上限和整个原 seed/fit 队列。CUDA Graph 捕获时保留 `lm_head` 的输入及完整输出张量引用，回放后按该题的原生 slot 与 cache length 读取原位置。这些引用不在图内插入复制或其他计算。将同一批原生 `lm_head` 输入再次送入同一个 BF16 头，可直接区分增量隐藏态与头部计算变化。另保留同题共同前缀的单例重新预填作描述性对照。[锁及目标位置](protocol.json) · [原生观测脚本](../../../../../../../scripts/audit_olmo31_fusion_branch_transport_native_state.py)

| 分组与题号 | 原发出位置（从 0） | 融合 / Code 词元 | 原生融合减 Code logit | 单例重新预填的分差 | 单例重预填隐状态相对差 |
| --- | ---: | --- | ---: | ---: | ---: |
| seed `apps-train-03939` | 35 | 702 / 2834 | +0.0078125 | +0.109375 | 1.554% |
| seed `apps-train-04018` | 27 | 58 / 624 | **0.0000000** | 0.0000000 | 0.794% |
| fit `apps-train-02836` | 29 | 16830 / 1577 | +0.0625000 | +0.0625000 | 0.701% |

三道题各自重做同 B12 头部计算，**100,278 / 100,278** 个词元的 BF16 logit 逐项相等。对同一原生隐藏态改用单行矩阵乘法，三题分别有 **65、76、116** 个词元的 BF16 logit 改变，三案的竞争词分差保持。03939 重算整前缀会改变隐藏态及竞争词分差。04018 的单例重新预填也得到并列，早先混合批重预填丢失该样本的具体计算差异仍需另查。本审计比较的是完整同调度重跑的结果。历史文件记录的是发出词元和判分，未存历史全词表 logits。[逐词元浮点与轨迹哈希](seed.json) · [fit 逐词元证据](fit.json)

原执行证据中，03939 在拼接胜负返回字符串分岔，原轨迹未通过断言；04018 在 `if s` 后分岔，原轨迹语法失败；02836 在宽高字符串转换处分岔，原轨迹未通过断言。三题此前均实测为只强制一个 Code 词元后续写才通过。此次记录隔离了原分岔增量状态和竞争词分差，没有重新选择样本或写回权重。[seed 反事实记录](../seed_forks.json) · [fit 反事实记录](../fit_forks.json)

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
runner=scripts/audit_olmo31_fusion_branch_transport_native_state.py
.venv/bin/python -u "$runner" freeze
flock -n /tmp/dry_disutil_20261218/cuda4.lease .venv/bin/python -u "$runner" seed --device cuda:4
flock -n /tmp/dry_disutil_20261218/cuda4.lease .venv/bin/python -u "$runner" fit --device cuda:4
```

完整 BF16 张量保存于各回执中的 `head_states` 路径，并各有 SHA-256。实跑含加载 seed **77.36 秒**，fit **106.83 秒**。两组合计消耗 **27,943** 个提示词元，发出 **34,296** 个词元，运行 **3,468** 次图重放。审计不产生新的模型实体，也不读取开发或盲测记录。
