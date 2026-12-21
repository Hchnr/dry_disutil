# 固定分组迁移到 OLMo 3.1 Code

把 OLMo 3 Code 到 Math 3.1 实验中已冻结的四组位置，和同一 **0.625** 系数，原样用于 OLMo 3.1 Code 到 Math 3.1。新学生只改同一批 112 张投影，一次权重映射，无需为新版教师重新收集样本或拟合。分组来自原实验的小样本构造，原成本随报告保留。用原 **1,319 道 GSM8K、164 道 HumanEval** 对新版两位教师和同参学生配对测量。这个试验检验升级 Code 检查点后的权重映射迁移，完整沿用项目 512/384 贪心设置。[迁移登记](math_delta_code_revision_registration.json) · [原分组构造](math_delta_path.md)

## 权重与分词器检查

Code 3.1 的三个权重分片已对照官方发布的 SHA-256 校验。初次完整文件相等检查发现 Math 3.1 的分词器文件与 Code 有差异，学生当时尚未导出。差异集中在 **11 个**编号的文本标签，包括旧 Code 的角色、思考和工具标记与 Math 3.1 的预留标签。普通词表、合并规则和 EOS 编号一致；两边对 1,483 道固定提示得到完全相同的词元 ID，提示均未用到这 11 个编号。学生保留新版 Code 的嵌入、输出头和分词器，正式评测仍使用原协议固定的 Code 分词器。登记修订记录这次检查，复用初始分组和系数。[Code 3.1 固定发布](https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Code/tree/1ca3bb30f0e51b7ef05f7d0fefcf0e6b14eefc90) · [兼容性审计与两版摘要](math_delta_code_revision_compatible.json)

用实际 BF16 舍入复算 112 张投影，更换 Code 底座后，位移平方和由 **11.91995** 变为 **8.64682**，降低 **27.46%**。两代位移的整体余弦为 **0.46451**，四组选中权重的余弦在 **0.46032–0.47182**。与各自 Code 检查点相比，有 **18.57 亿**和 **17.03 亿**个坐标实际发生变化，两份坐标集合的交并比为 **62.69%**。这次迁移保留模块选择，应用的是新检查点自己的权重变化。[逐组位移几何](math_delta_code_revision_geometry.json)

## 全量生成

| 原协议 | Code 3.1 | Math 3.1 | 迁移后的定向学生 |
| --- | ---: | ---: | ---: |
| GSM8K 原数字正确 / 1,319 | 849 | 695 | 820 |
| GSM8K 正确且以 EOS 结束 / 1,319 | 726 | 529 | 669 |
| HumanEval 执行通过 / 164 | 77 | 67 | 72 |
| 原数字与代码执行等权分 | 55.66% | 46.77% | 53.04% |

相对逐次重采样的最强教师，学生原综合分差为 **−2.62 个百分点［−5.02, −0.34］**。新版 Code 比同协议下原 Code 多 **137** 道原数字正确、**255** 道自然结束正确和 **3** 道执行代码。新版两个教师仍有逐题互补性，Math 3.1 独有 **119** 道原数字正确，学生保留其中 **68** 道，也答对两位教师都未答对的 **70** 道。相对新版 Code，学生同时失去 **167** 道原数字正确。正确且自然结束净少 **57** 道，达到长度上限由 **506** 道增至 **642** 道。相同分组在旧 Code 上的增益未直接迁移到新版。分组、实际剂量和检查点方向的作用还需分别检验。[正式逐题封存及重采样结果](math_delta_code_revision_scores.json) · [原 Code 同协议结果](math_delta_path.md#正式全量生成)

**14,256 道**原通用多选相对共同底座的等权变化为 **−0.011 个百分点［−0.154, +0.136］**，PIQA、ARC-Easy、HellaSwag 均通过原非劣门槛。回查三臂的正式输出，均未出现两套分词器命名不同的 11 个词元对应的显示标签。[通用质量门槛](math_delta_code_revision_general/quality_gate.csv)

## 复算

将固定版本的 Code 3.1 下载到 `data/models/olmo-code31`，按发布清单校验源分片后执行。项目沿用同一 Math 3.1 正式缓存和通用底座缓存。

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.eval_math_delta_code_revision register
.venv/bin/python -m scripts.eval_math_delta_code_revision export
.venv/bin/python -m scripts.eval_math_delta_code_revision run --role olmo-code31 --device cuda:0
.venv/bin/python -m scripts.eval_math_delta_code_revision run --role directional-code31 --device cuda:1
.venv/bin/python -m scripts.eval_math_delta_code_revision report
.venv/bin/python -m scripts.eval_math_delta_code_revision general --device cuda:1
.venv/bin/python -m scripts.audit_math_delta_code_revision_geometry
```
