# 从实际代码执行分岔迁移 Code 3.1 到 Math 3.1

以同底座的 Math 3.1 为预定学生起点。已测的逆向 Q/K 迁移、FFN 残差拟合和新版 TF-OPD 在自由生成上都遇到瓶颈。本轮测试实际执行差异能否提供局部权重构造信号，同时准备保护原 Math 自己正确完成的轨迹。预定候选和对照的物理预算都是 **7,298,011,136** 参数。[旧版反向 Q/K](../math_qk_verified_transfer.md) · [残差拟合](../math_anchored_residual_map.md) · [新版 TF-OPD](../tf_opd_code31_reference/README.md)

## 真实分岔与等位移对照

冻结 12 道新程序构造题，每道各有自然提示和给定公开函数签名两个版本。让 Code 3.1 与 Math 3.1 处理同一批 24 条提示，按全体断言记录真实执行结果。另复用非正式旧轨迹，按语义题面和提示格式去重。先取 Code 实际通过而 Math 未通过的题，允许两教师均通过的程序在存在反事实证据时补充。正式 GSM8K 与 HumanEval 题用于排除查重。[协议和全部输入（公开摘要）](plan.public.json)

在 Code 实际通过的续写上，给 Math 读同一个词元前缀，找到 Math 实际首选与 Code 发出的词元不同的位置。将前者替换进原 Code 程序，保留其余词元并重新执行。函数体事件必须触发断言失败或运行异常，函数入口事件也接受语法失败。这里检验的是一个局部选择在给定原程序后续时是否影响执行。候选用筛中的原始前缀和两枚竞争词元求解，仍由独立的自然生成判定能否改善结果。[候选来源、执行判断与回放算法](../../../scripts/olmo_code_execution_forks.py)

预定闭式更新只改原 lm_head 中参与被接受分岔的行。对 Math 在原口径下通过且未截断的数学和程序状态，先从分岔隐状态中投影去除其线性空间，再在配对词元的 Gram 矩阵上求岭解。目标是每对分岔的真实 Code 词元领先 Math 的原首选 0.75 logit，FP32 更新总 Frobenius 范数上限 0.90。对照使用相同输出行，方向与保护空间和实际分岔状态都正交，并逐行匹配实际 BF16 权重平方位移。导出保持原检查点物理形状。[幅度、行级匹配与保护规则（公开摘要）](plan.public.json)

## 独立留出

新盲测使用此前未出现的官方 MATH-500 的 24 道标量题，以及 16 道新编程序在自然提示和给定签名下的 32 个原生输入。作者参考代码均先通过全部独立断言。数学主指标是显式最终数字正确且真实 EOS，上限 1,536；代码按实际执行结果评分，上限 384。代码按同一程序的两种格式联合重采样，数学和代码两域等权。固定候选须在综合上超过两位完整教师和同剂量对照，对每次重采样的最佳教师之差下界大于零，并守住 Math 3.1 的严格数学通过数。[冻结盲测规则（公开摘要）](plan.public.json) · [官方 MATH-500](https://github.com/openai/prm800k/blob/7ecc794703b2877f63226f2477a49b34f9b25163/prm800k/math_splits/test.jsonl)

## 首轮构造未达门槛

初轮两教师各用 **918 个提示词元**，Code 3.1 实际发出 **2,480 个词元**，Math 3.1 发出 **2,651 个**。两教师的自然格式程序分别通过 **2/12、3/12**，已给签名分别通过 **4/12、3/12**。重放 15 条 Code 程序、共 1,692 个输入词元后，固定反事实只支持两个事件，均位于两教师都能最终执行成功的样本的函数签名。两个点都只是改变参数名称，拼接原 Code 后续时触发执行异常。没有函数体事件，也少于预锁的三个，首轮没有写回实体或进入留出。[首轮实际错误位置](original_diagnosis.json) · Code 构造轨迹（本地文件 `results/ifeval_fusion/olmo_code_execution_forks/train_code31.json`） · Math 构造轨迹（本地文件 `results/ifeval_fusion/olmo_code_execution_forks/train_math31.json`）

随后固定一次开发补充。新增 8 个与原构造和原留出无重叠的程序，各两种提示。两教师各新增 16 条续写。合并原开发、补充开发和既有非正式轨迹后规范化去重，Code 候选路径的上限从 15 条增至 23 条。原负例标准、构造门槛、同剂量控制和 56 道独立输入沿用首轮锁定内容。[补充支持协议（公开摘要）](support_replication/plan.public.json) · [补充入口](../../../scripts/olmo_code_execution_forks_repeat.py)

## 补充开发结论

| 批次 | 提示词元 / 教师 | Code 3.1 输出词元 | Math 3.1 输出词元 | 自然通过 Code / Math | 给签名通过 Code / Math |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首轮 12 程序×两种格式 | 918 | 2,480 | 2,651 | 2 / 3 | 4 / 3 |
| 固定补充 8 程序×两种格式 | 594 | 1,594 | 1,168 | 3 / 3 | 5 / 6 |
| 合计 80 条教师生成 | 1,512 | 4,074 | 3,819 | 5 / 6 | 9 / 9 |

补充阶段重排后，23 条 Code 程序共重放 **2,614 个输入词元**，只找到 **1 道历史程序**的两个分岔，仍低于至少三个分岔且涵盖两道程序的门槛。一个分岔替换参数名，另一个在函数体把 `tuple` 换成 `set`，在固定 Code 后续时触发异常。两教师在这道程序上都实际执行通过。这些单词元替换证明拼接程序会出错，未证明模型在独立自由生成时会犯同一个错。[补充逐点审计](support_replication/repeat_diagnosis.json) · 追加 Code 轨迹（本地文件 `results/ifeval_fusion/olmo_code_execution_forks/support_replication/train_code31.json`） · 追加 Math 轨迹（本地文件 `results/ifeval_fusion/olmo_code_execution_forks/support_replication/train_math31.json`）

80 条教师生成对应 40 个同题格式对。只有一条 `reverse_odd_chunks-signed` 同时满足 Code 执行通过、Math 断言失败且双方都进入函数体。两位教师从生成位置 2 的实现注释起就分开，随后分别采用不同的完整算法。另一个 Code 独有通过的 `earliest_weight_peak-natural` 中，Math 只生成示例，未定义函数。按至少三道独立程序的成段支持条件，也没有构造材料。原始开发轨迹（本地文件 `results/ifeval_fusion/olmo_code_execution_forks/train_code31.json`） · 追加 Math 轨迹（本地文件 `results/ifeval_fusion/olmo_code_execution_forks/support_replication/train_math31.json`）

两轮正常筛查合计回放 **4,306 个输入词元**，只读核验各重复一遍，另用 4,306 个。保持原门槛后，两轮均在写回前终止。原 56 个留出输入未运行，NLL 求导、反传、权重写回和实体盲测均为零。[首轮审计](original_diagnosis.json) · [补充审计](support_replication/repeat_diagnosis.json)

## 复现

~~~bash
export PYTHONPATH=src:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/olmo_code_execution_forks.py freeze
flock -n /tmp/dry_disutil_20261218/cuda5.lease zsh -c '
 .venv/bin/python scripts/olmo_code_execution_forks.py train --role code31 &&
 .venv/bin/python scripts/olmo_code_execution_forks.py train --role math31 &&
 .venv/bin/python scripts/olmo_code_execution_forks.py fit'
~~~

首轮在构造处按门槛结束后，补充批次单独运行。

~~~bash
.venv/bin/python scripts/olmo_code_execution_forks_repeat.py freeze
flock -n /tmp/dry_disutil_20261218/cuda5.lease zsh -c '
 .venv/bin/python scripts/olmo_code_execution_forks_repeat.py diagnose-original &&
 .venv/bin/python scripts/olmo_code_execution_forks_repeat.py train --role code31 &&
 .venv/bin/python scripts/olmo_code_execution_forks_repeat.py train --role math31 &&
 .venv/bin/python scripts/olmo_code_execution_forks_repeat.py fit'
flock -n /tmp/dry_disutil_20261218/cuda5.lease \
 .venv/bin/python scripts/olmo_code_execution_forks_repeat.py diagnose
~~~
