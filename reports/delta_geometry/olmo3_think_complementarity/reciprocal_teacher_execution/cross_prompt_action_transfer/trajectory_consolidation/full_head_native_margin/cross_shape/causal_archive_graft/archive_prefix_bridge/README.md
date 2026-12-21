# 归档程序的原生前缀释放

## 规则

用现有 OLMo 3 7B graft 为主模型。在原始 support 和早期构造归档中选取已有原生贪心轨迹、通过执行测试并自然生成 EOS 的程序。回放 B1 和 B4 的实际模型前向，B4 固定同行及顺序。候选首处分叉或后续真实分叉只有同时满足以下条件才可以替换一个 token。

- donor token 在当前全词表排前 8，且与当前获胜 token 的 BF16 logit 差至多为 3。
- donor token 属于已冻结的可编辑行，或者当前获胜 token 可编辑且 donor token 是分数最高的不可编辑选项。
- 每次试验至多替换 2、4 或 6 次。达到剂量、遇到首个不合格分叉或走到 donor 的终点时立即恢复贪心。EOS 只允许模型自行生成。

提示词与 token 序列来自历史归档。只允许对声明前字面内容一致的空白格式作对齐。成功要求通过原始隔离执行测试、自然 EOS 和现有完整性检查。等剂量对照采用同一模型、同一前缀、同一替换位置，改用其它仍满足限幅的可编辑 token。找不到这样的 token 时将对照记为未匹配。

## 首批结果

当前 graft 的这批四个候选中，两题在 B1、B4 都自然正确，两题在两个形状都失败。两道失败均在第一次分叉超出冻结条件，实际强制次数为 0。

| 程序 | 当前 graft 自然结果 | 第一处分叉 |
| --- | --- | --- |
| `cross_inventory_class_matches` | B1/B4 都失败，65 token 自然 EOS | 位置 18，1797 获胜、donor 为 2163。B1 排名 12，差 6.4375；B4 排名 14，差 6.5。 |
| `ordered_audit_response_pairs` | B1/B4 都失败，自然 EOS | 位置 17，4260 获胜、donor 为 5731。B1/B4 仅差 0.375/0.25，但二者都属于不可编辑行，且 4260 是分数最高的不可编辑选项。 |
| `aligned_build_manifest` | B1/B4 都严格通过，126 token 自然 EOS | 保留自然轨迹。 |
| `apply_atomic_stock_moves` | B1/B4 都严格通过，77 token 自然 EOS | 保留自然轨迹。 |

`ordered_audit_response_pairs` 的 B4 自然生成与零次干预重跑在后续位置 144 分叉，分别长 169 与 170 token，均失败。首个审计位置 17 的前缀一致，重跑在该位置实际获胜的仍是 4260。

## 旧模型找到的严格轨迹

对 `cross_inventory_class_matches`，两个旧模型有更晚的有效分叉。在真实 BF16 全词表前向中，三个可释放分叉的两个 token 恰好同分。每次只换一个 token，随后模型自行生成完全相同的正确输出，共 79 token，末 token 为 EOS 100257。`family_l2` 的 B1 直接自然产生这条路径。

| 旧模型及形状 | 自然结果 | 单次释放 | 最强备用可编辑 token 的排名和 logit 差 |
| --- | --- | --- | --- |
| `family_l2` B4 | 78 token，自然 EOS，执行失败 | 位置 43，从 11 到 304，均为 19.25 | 27，13.03125 |
| `family_guarded` B4 | 执行失败，达到 768 token 上限 | 位置 28，从 11 到 284，均为 15.6875 | 30，7.0625 |
| `family_guarded` B1 | 81 token，自然 EOS，执行失败 | 位置 32，从 320 到 11381，均为 18.875 | 6，3.6875 |

三组备用 token 都不满足已冻结的近竞争条件，三组同剂量对照均未匹配。旧 `family_l2` 的 B1 自然路径与 B4 释放路径提供了一组可以直接测试的正确重放目标。当前 graft 在更早的偏移 18 进入另一条轨迹，若将这条旧轨迹编入 fit，需要重新验证现有重放约束和自由生成。

[冻结协议（公开摘要）](protocol.public.json) · [原始结果（公开摘要）](outcome.public.json) · [旧模型 B1/B4 独立路径及源摘要（公开摘要）](family_l2_cross_inventory_witness.public.json) · [单步对照资格（公开摘要）](single_action_foils.public.json)

## 早期开发归档复查

在更早的原始 16 题开发集上，按旧 B8 顺序的连续半批运行真实 B4。当前 graft 自然严格通过 13 题。3 道失败中，2 道有冻结、通过测试且自然 EOS 的旧 donor。第三道 `circular_dispatch` 没有合格 donor，未尝试替换。

- `alternate_zone_counts` 的 B1 和 B4 都自然生成 101 token 后答错。只在偏移 23 将可编辑赢家 1797 替换为全词表第二名、分数最高的不可编辑 token 18797，两个形状都在 111 token 自然 EOS，并通过全部执行测试。B1 的间隔为 0.25，B4 为 0.125。替换后的完整序列、BF16 logit 和自然反例经独立重载复现。两种形状最强备用可编辑项均为 2218，排名 55，logit 差 8.1875，同剂量对照未匹配。
- `trim_repeated_sections` 在两个形状都生成 122 token 后答错。三个旧 donor 的首个分叉相同。偏移 26 的两个 token 同为 21.75，都不可编辑，实际替换 0 次。

本轮得到 1 个当前模型上新增的严格正确程序，B1 和 B4 各需一次替换。所有筛查均未找到需要两次或更多替换且成功的程序路径。

[开发归档冻结协议（公开摘要）](earlier_dev_code/protocol.public.json) · [开发筛查（公开摘要）](earlier_dev_code/outcome.public.json) · [独立复验及两条完整轨迹（公开摘要）](earlier_dev_code/verified_releases.public.json)
