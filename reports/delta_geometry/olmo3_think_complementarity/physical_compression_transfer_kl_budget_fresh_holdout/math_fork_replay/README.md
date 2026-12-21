# 严格数学换分的缓存首分歧复验

以独立 64 道数学题已经封存的 4.99622% BF16 KL 学生和完整 `interpolate_75` 为对象，纳入两者严格得分不同的全部七题。这里只追溯机制，正式新题分数继续以原逐题收据为准。压缩实体与母体均保持原权重、分词、实际 EOS 与 2,048 生成预算。[正式配对结果](../paired.json) · [重放冻结协议](protocol.json) · [读取与复跑入口](../../../../../scripts/audit_olmo3_kl_budget_math_forks.py)

## 原始生成的结束与答案声明

| 题号 | 生成共享前缀长度 | 首个不同的文本片段，母体 → KL | 母体结果 → KL 结果 |
| --- | ---: | --- | --- |
| 数论/0308 | 58 | `That might be useful` → `Maybe that can help` | 触顶 → 正确 EOS |
| 计数概率/0045 | 0 | `The problem is asking` → `Okay, so I need` | 正确 EOS → 触顶 |
| 初等代数/0122 | 7 | `. I need` → `here. I need` | 同行盒值格式未通过且 EOS → 正确 EOS |
| 计数概率/0088 | 70 | `one of each` → `three face cards` | 触顶 → 正确 EOS |
| 初等代数/0715 | 0 | 开场 `Answer:` 后开始推理 → 立即开始推理 | 正确 EOS → 触顶 |
| 中级代数/0267 | 229 | `Wait a second` → `Continuing…` | 正确 EOS → 触顶 |
| 中级代数/0101 | 91 | `to make things easier` → `so that I can combine` | 正确 EOS → 触顶 |

七个词元分歧均在开场或推理期，真实思考关闭、最终定稿与 EOS 在后续才发生。六个失败轨迹触顶，其中四个在实际 `</think>` 之前已有冻结提取器能读取的正确值，思考关闭后没有可用最终声明。另两个触顶失败从未输出思考关闭标记。第七个失败轨迹自然结束，最终正确盒值后同行仍有说明，冻结提取器拒绝该格式。对原失败轨迹做文本长度切分，保持评分器原先的思考后范围时，七题均未找到已经合格的正确声明；正确值出现在思考中或解释同行属于单列诊断。[原始状态和文本审计](archived_audit.json)

## 复验方法

两臂把同七个原生提示以固定顺序装入原生 batch 8、同一 KV 容量和分层 RoPE，不使用 CUDA Graph。先重放自然贪心，当某模型实际到达归档的共享生成前缀时记录两端首选词的完整词表排名与原 BF16 分差。随后只在各自原来失败的题上，确认仍到达同前缀且本来会选择自身真实首词，才把这一词替换为原始胜者首词，随后自由生成至真实 EOS 或原总预算。各模型自己原来成功的题在相同批次保留自然轨迹，提供空干预控制。这个七题监测批次与原 64 题的动态补批不同，须分别报告同词元、严格结果和实际首次分歧是否复现。[固定因果操作与缓存范围](protocol.json)

## 自然重放的首分歧余量

| 模型 | 归档共享前缀且归档首选复现 / 7 | 完整词元和停因复现 / 7 | 严格判定复现 / 7 |
| --- | ---: | ---: | ---: |
| KL | 6 | 0 | 6 |
| 完整母体 | 5 | 2 | 4 |

KL 六个可重现分歧的另一模型词在完整词表中均排名第二。首选比它只高 0.125 或 0.25 BF16 logit，样本覆盖 KL 原来的全部四道严格失败。完整母体有两处候选词 logit 精确相同。七题固定批次保留了多数早期分歧和部分严格结果，长续写逐词复现率更低。[KL 自然重放](kl_budget_natural_completion.json) · [完整母体自然重放](interp75_natural_completion.json)

## 单词反事实

| 接收模型 | 原失败且在自然重放仍失败、分歧被核实 | 只替换首个分歧词后严格成功 | 同批原胜题无干预，完整逐词与停因一致 |
| --- | ---: | ---: | ---: |
| KL | 4 | 1 | 3/3 |
| 完整母体 | 1 | 0 | 4/4 |

计数概率/0045 是这次唯一严格恢复。KL 在同一题面缓存末端对 `Okay` 的 logit 比 `The` 高 0.125。把第一词替为完整母体原来的 `The` 后，KL 不再走原来 2,048 词元触顶且无最终答案的轨迹，实际自由生成精确的 20，在 1,718 个生成词元结束并选择真实 stop ID 100257。这项操作没有给出后续推导或答案。KL 的另外三道失败题执行同样的单词互换后仍触顶。完整母体另有一道原失败题在自然重放中已经通过，替换后正确但长度变化，从 2,041 缩短到 1,679。第三道原失败题的归档首选没有复现，保持原自然动作。

四份真实收据共核实六次直接词元替换，以及八个未替换轨迹的完整输出和终止逐值保持。结果说明，压缩后接近并列的早期决策在个别题上足以改变最后的数学作答与 EOS。幅度只有一个词元的操作也留下三道 KL 触顶失败，首个可见分歧的因果能力依赖具体轨迹。这里量化的是七个已开分案例的可达行为。[逐题缓存反事实](paired_forks.json) · [KL 单词收据](kl_budget_one_completion.json) · [完整母体单词收据](interp75_one_completion.json)

## 复现

~~~bash
export PYTHONPATH=.:scripts:src HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/audit_olmo3_kl_budget_math_forks.py audit
.venv/bin/python scripts/audit_olmo3_kl_budget_math_forks.py kl_budget
.venv/bin/python scripts/audit_olmo3_kl_budget_math_forks.py interp75
.venv/bin/python scripts/audit_olmo3_kl_budget_math_forks.py summarize
~~~
