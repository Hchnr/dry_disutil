# 教师 FFN 迁移的联合验收

主试验的代码和算术共同使用物理写回前的 **7,298,011,136 参数**密集 role_readout_fit 作成对参照。若后续还有 **7,263,997,952 参数**的 0.466% 紧凑版，使用 role_readout_fit_compact 作独立的同拓扑迁移对照。模型登记核对分片、参数量、完整配置及分词器摘要。代码 24 和代码 36 的密集父件已有完整双措辞回执，第四套算术使用相同密集父件。旧紧凑回执只属于紧凑对照。[冻结协议](protocol.json)

| 面板 | 底层任务数 | 原生形状 | 预先固定的验收口径 |
| --- | ---: | --- | --- |
| 代码主面板 | 24 | BF16 B8，提示槽 448，生成上限 1,024 | 两种措辞平均的严格通过率配对 95% 下界高于 0 个百分点。同题两种措辞都严格通过的点估计提高，配对 95% 下界至少为 0。 |
| 第四套算术 | 36 | BF16 B8，提示槽 192，生成上限 2,048 | 两种措辞平均的严格通过率配对 95% 下界至少为 −5 个百分点。 |
| 代码确认面板 | 36 | BF16 B8，提示槽 448，生成上限 1,024 | 单列严格结果、两措辞均过及相同配对区间。主门固定为代码 24 与第四套算术。 |

代码的严格通过要求一次完整输出恰好一个 Python Markdown 代码块、隔离执行满足所有原断言及自然 EOS。算术的严格通过使用原精确有理数解析器判断明确标记的整数答案，并要求自然 EOS。报告同时保留各措辞的通过、得失及区间，用原协议种子按任务 ID 配对重抽样 30,000 次，两种措辞和同一题始终一起重抽样。[原代码解析与格式规则](../../../../scripts/audit_olmo31_contract_strict_format.py) · [原算术评分](../../../../scripts/eval_olmo31_ffn_tie_replication.py#L152)

密集父件的 26 份原生基线回执已核验。代码 24 的两措辞分别严格通过 1/24 和 4/24，两版均过 0/24。代码 36 为 2/36 和 4/36，两版均过 2/36。第四算术为 18/36 和 12/36，两版均过 9/36。第四的两次 B8 冷评测均正常退出。候选联合结果等待冻结后的物理登记及生成回执。

## 排除与解释范围

公开 donor 锁包含 12 条请求、11 个底层函数和 4 条历史正控。同一函数的不同提示只记一个底层来源，历史正控按已暴露开发数据记账。通过只投影题号、函数名及输入词元数值摘要，三个验收面板各自的精确题号重合、函数名重合、词元摘要重合均为零。三套面板的作者题和变体应持续排除在拟合、筛选及任何保护样本之外。当前校验覆盖已记录的精确身份和表示，语义近重复、未记录的训练接触以及任务外泛化仍超出它的判定范围。两种措辞的得失有相关性，算术结论仅涵盖这一批需要自然结束的整数题，代码结论仅涵盖固定格式的纯函数任务。[匿名 donor 锁](../../olmo31_teacher_donor_development/protocol.json)

## 复跑

在取得候选的外部物理回执后，通过 register 固定角色。随后各面板按原有两种措辞评分，新记录仅写入本目录或独立私有工作目录。status 只输出回执库存。report 只投影评分标志、任务号和校验摘要，生成联合结论与独立的代码 36 结果。

~~~bash
export PYTHONPATH=scripts:.
python -m scripts.eval_olmo31_teacher_donor_ffn_joint_gate freeze
python -m scripts.eval_olmo31_teacher_donor_ffn_joint_gate register donor_ffn_dense RECEIPT SHA256 MODEL_KEY
python -m scripts.eval_olmo31_teacher_donor_ffn_joint_gate run code24 donor_ffn_dense original_break --gpu 0
python -m scripts.eval_olmo31_teacher_donor_ffn_joint_gate run math_fourth donor_ffn_dense math_canonical --gpu 0
python -m scripts.eval_olmo31_teacher_donor_ffn_joint_gate status
python -m scripts.eval_olmo31_teacher_donor_ffn_joint_gate report donor_ffn_dense
~~~
