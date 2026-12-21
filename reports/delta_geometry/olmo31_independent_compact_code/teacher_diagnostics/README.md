# 原始 Code3.1 与 Math3.1 的独立代码诊断

在此前封存的 36 道新纯函数双措辞上冷载两个原始教师。原始 Code3.1 为 AllenAI RL-Zero-Code 的 `1ca3bb30…`，原始 Math3.1 为 RL-Zero-Math 的 `364820b0…`，各为 7,298,011,136 个 BF16 参数。使用同一裸提示、输入位置、B8 和 1,024 词元上限。沿用严格要求，程序通过隐藏断言，全部输出仅为一个 Python Markdown 代码块，并且自然 EOS。

两个老师的稠密结构配置与旧 Math-forward 完全一致。Math3.1 的 tokenizer 文件也字节相同。Code3.1 的词表大小同为 100,278，11 个保留词元的文本名称不同，但这批 72 条提示、两个 EOS ID 和 EOS 字符串全部对齐。每档输出用各自原生 tokenizer 解码。Code3.1 本次 72 条完整程序生成均未出现这些改名的保留词元。

## 双措辞完整程序

| 检查点 | 原开场严格 | 直接开场严格 | 稳健执行 | 单块格式 | 自然 EOS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始 Code3.1 | 0/36 | 0/36 | 1/72 | 0/72 | 2/72 |
| 原始 Math3.1 | 0/36 | 0/36 | 1/72 | 0/72 | 6/72 |
| Math-forward 单行版 | 1/36 | 5/36 | 6/72 | 56/72 | 70/72 |
| 两行校正的稠密版 | 2/36 | 4/36 | 7/72 | 57/72 | 68/72 |
| 0.466% 窄体 | 2/36 | 4/36 | 7/72 | 56/72 | 68/72 |

稳健执行以完全相同的任务和隔离器输入去重。11 个至少曾通过一次的程序逐一重复执行 8 次，结合已有记录有 10 个满足稳健条件。先前同一字符串集合程序的不稳定结果仍单列，紧凑和稠密两档稳健执行数相同。两原始教师唯一稳健执行的都是 `borrowed_units_per_bin` 的原措辞，两者均输出裸 `def`、没有围栏并自然结束。Math-forward 已在直接措辞严格解出同一个函数。这批完整程序输出里，原始教师的严格并集为空。它回答了共同裸提示下能直接提供哪些示范，其他入口的可用性由独立签名诊断衡量。

窄体相对任一原始教师的严格差为 **+8.33 个百分点 [95% 配对区间 +1.39, +18.06]**，对照仍基于 36 个函数共同重采样其两种措辞。差值限定在这一固定完整程序规约。

## 数学原始权重到单行版的因果差异

对当前本地实物重新流式比对，原始 Math3.1 和 Math-forward 的其他两片权重完全相同。第三片除 `lm_head.weight[74694]` 的 8,192 字节窗口外，另有 **4,644,909,048** 字节完全一致。行内 4,075 个 BF16 坐标发生变化。该行对应围栏词元。

完整代码中 **72/72** 条生成轨迹改变。每条的首次词元差异均涉及第 74694 行，其中 **71/72** 条发生在第一个词元，另外一条在零基第三个位置。仅这一行的变化使单块格式由 0/72 到 56/72，严格通过由 0/72 到 6/72，配对差为 **+8.33 个百分点 [95% 区间 +1.39, +16.67]**。这里可直接将开场、格式与后续生成差异归到一行读出修改。

[冻结的原始教师规约和 tokenizer 兼容证据](protocol.json) · [五档配对与教师并集](comparison.json) · [程序重复执行](execution_replay.json) · [第三片字节审计](math_row_lineage.json)

## Code3.1 的签名续写入口

另行封存同样的 36 个函数签名与文档字符串，提示仅由这两部分构成，未强制首个实现词元。使用传统 `code_completion` 的原生 B8、512 词元上限和顶层代码边界。该入口仍使用同样的隐藏断言，并分别记录自然 EOS、传统边界结束和截顶。

原始 Code3.1 有 **2/36** 条续写通过，且两条程序各经 **8/8** 次相同断言的隔离重演通过。两条均是原样可解析的单函数实现并自然 EOS。整组自然 EOS 为 **20/36**，传统边界结束 **6/36**，截顶 **10/36**。按传统边界截取后的可解析单函数为 **27/36**，未经截取即合格式的为 **21/36**。

通过的是 `rearrange_columns_by_bottom` 和 `cumulative_gap_extrema`。后者已经在窄体完整程序的严格通过集合里。前者在窄体直接措辞的完整程序上也稳定通过了隐藏断言并自然 EOS，只因围栏后有额外文字而未过严格单块格式。因此，本次签名续写样本中的两项可执行语义也见于现有窄体。两种入口对应不同任务接口，分别计分。

[签名诊断冻结规约](signature/protocol.json) · [签名冷载和重复执行结果](signature/comparison.json)

## 复现命令

```sh
export PYTHONPATH=src:scripts:. PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
.venv/bin/python -B -m scripts.eval_olmo31_independent_code_teachers code31 --gpu 0
.venv/bin/python -B -m scripts.eval_olmo31_independent_code_teachers math31 --gpu 1
.venv/bin/python -B -m scripts.report_olmo31_independent_code_teachers compare
.venv/bin/python -B -m scripts.eval_olmo31_independent_code_signature_oracle run --gpu 0
.venv/bin/python -B -m scripts.eval_olmo31_independent_code_signature_oracle compare
```
