# 固定融合在同一批 36 道难数学题上的补评

复用已锁定的 36 道 MATH 作者训练题和两位教师的实际答卷。固定 0.75 的等参融合沿用原生 BF16 检查点和同一提示词元、上限、批量及自然终止。补评不使用题目或答卷修改权重，单独核验融合实体和分词器。每个指标都在同一道题上比较，配对重复抽样时重新取两个完整来源教师中该指标表现较高的一位。[原题目、老师与评分](../README.md) · [追加评测锁](protocol.json)

| 指标 | Code 3.1 | Math 3.1 | 固定融合 | 融合相对最强教师，百分点及配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 最后显式数值正确 | 6/36 | 2/36 | 10/36 | +11.11［0.00, +25.00］ |
| 数值正确且自然停止 | 6/36 | 2/36 | 7/36 | +2.78［−5.56, +11.11］ |
| 指定最终行格式且数值正确 | 2/36 | 0/36 | 4/36 | +5.56［0.00, +13.89］ |

固定融合的显式数值得分新增 5 道，丢失 1 道。采用实际 EOS 主对照时新增 2 道，丢失同一道。两道新增的代数题中，固定融合分别在第 662 和 1,408 词元给出正确答案并自然停止。人工回看中，两位教师在这两道题上都出现了指向同一正确答案的推导，四条答卷全部用完 1,536 词元上限。唯一丢失的预备微积分题，固定融合和 Math 3.1 都在正文推得与 Code 3.1 相同的有效解，持续验算直到上限。在这个题组上，净增分可见于完成已有推导和交卷。当前样本量下，真正结束口径的配对区间仍跨零。[逐题迁移、三臂哈希和配对差](scores.json)

若只看是否在原轨迹中给出显式数值，另有三道固定融合的独有得分都触及上限。冻结协议保留数值、格式及自然结束三项各自的分数。

## 唯一一题的教师前缀对照

对唯一的教师正确而固定融合未提交正确终稿的预备微积分题，Code 轨迹在第 **11** 个词元首次和融合不同。冻结 1、8、32、128 个分岔后教师词元并重新预填，同时给同模型重新预填等长的原融合前缀作为对照。四个教师前缀均未包含可计分的正确终稿。只替换一个词元的教师臂生成了正确答案并自然结束，另三档达到上限。四个同模型对照均与最初完整轨迹有差异，因此这项结果只能定位到一个待原生核验的候选。[四个长度的真实续写（公开摘要）](prefix_dose/scores.public.json)

进一步保留原始 **36 题队列、KV 缓存及 CUDA 图**，在第 11 个已发词元的同一物理决策点直接干预。两臂的缓存位置、输入词元及被比较的 BF16 logits 完全相同。固定融合选择 ` x`，logit 为 **2.3750**，Code 选择的 ` we` 为 **2.0625**。复演原词元精确重现原输出 1,536 个词元和触顶。切到 Code 的词元后仍触顶，没有给出可计分的正确终稿。带强制前缀重新预填时观察到的正例，在保持原生轨迹的控制下没有复现。[同一原生队列的实际决策和结果](prefix_dose/native_queue/result.json) · [原词元对照（公开摘要）](prefix_dose/native_queue/own.public.json) · [教师词元干预（公开摘要）](prefix_dose/native_queue/donor.public.json)

## 复现

先准备 [两位完整教师的原实验数据](../README.md) 和同一固定融合检查点，再在有足够显存的 H100 上运行补充臂。

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -m scripts.eval_olmo31_standardized_math_fusion freeze
.venv/bin/python -m scripts.eval_olmo31_standardized_math_fusion run cuda:0
.venv/bin/python -m scripts.eval_olmo31_standardized_math_fusion score
.venv/bin/python -m scripts.audit_olmo31_standardized_math_prefix_dose run cuda:0
.venv/bin/python -m scripts.audit_olmo31_standardized_math_live_fork freeze
.venv/bin/python -m scripts.audit_olmo31_standardized_math_live_fork run own cuda:0
.venv/bin/python -m scripts.audit_olmo31_standardized_math_live_fork run donor cuda:0
.venv/bin/python -m scripts.audit_olmo31_standardized_math_live_fork score
```
