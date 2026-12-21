# 单次 EOS 干预的长预算精确延伸

保留原 80 条提示顺序、batch 24、模型、分词器和原有停止规则。只把三道历史过早错答的上限从 512 增至 1,536，其他 77 条保持原上限。两臂共用 1,664 词元上下文。自然对照在大缓存中完整复现了原 80 条序列和结束方式。三道延迟续写的首次 EOS 位置、原错误前缀、完整 BF16 logits 摘要和既有延迟轨迹的前 512 个词元全部精确重现。[本轮预算锁](protocol.json) · [短档原生证据（公开摘要）](../scores.public.json)

| 题目 | 原自然错答 | 延迟后已算出的正确值 | 1,536 上限内的实际结局 |
| --- | ---: | ---: | --- |
| `author-train-1115` | 96 | 48 | 第 1,302 词元后真实 EOS，最后方框为 48 |
| `author-train-3649` | 1,230 | 1,158 | 反复写出正确数值，到上限时最后声明不完整 |
| `author-train-7421` | 120 | 160 | 反复写出正确数值，到上限时最后声明不完整 |

三道题各只在原位置替换一次 EOS `100257` 为最高非终止 ID `271`（两个换行）。1115 接下来用原模型自行推导并提交正确值。另两道已经推导出正确值，第二阶段持续复述，冻结的最后显式答案解析没有给出完整终稿。在该预算中，单独延长自然生成预算仍是 0/3，延迟一次 EOS 后严格通过 1/3。保持延迟并只延长预算让此前的 0/3 变成 1/3，没有改变屏蔽之后的词元排序。[三道完整原生续写与矩阵校验（公开摘要）](scores.public.json)

两臂原生队列共分别生成 29,709 和 34,068 个词元。Python 脚本独立重解码并重算严格结果。未更新权重。固定预算锁为 `054d2e35512308ce28de062de6949d0f42eca72392520c95538e5efc46950988`，数据证据 SHA-256 为 `593e6af408a98719f5c86222b27997901ef6507be7d1eacf24600cc610d1fa5c`。[复现脚本](../../../../../../../../scripts/audit_olmo31_archived_train_terminal_budget.py)

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u -m scripts.audit_olmo31_archived_train_terminal_budget freeze
flock -n /tmp/dry_disutil_20261218/cuda0.lease .venv/bin/python -u -m scripts.audit_olmo31_archived_train_terminal_budget run
```
