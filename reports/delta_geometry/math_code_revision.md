# Olmo 3.1 Math 与原版 Code 的同协议教师对照

原版 Math 在分层 RoPE 的独立六道数学上没有新增完成项，同批六道 MBPP 的执行通过集合与原版 Code 相同。新版 Math 沿用同一输入、逐题标签和运行预算，检验更换完整教师是否带来可用的数学互补。[原版逐题对照](math_code_readiness.md) · [本轮预锁协议](math_code_revision_lock.json)

## 来源与结构核对

新版固定为 `allenai/Olmo-3.1-7B-RL-Zero-Math@364820b002fc8e81d11a81c7fc9dd6b49c83cd05`，官方元数据指定公共底座 `allenai/Olmo-3-1025-7B`，记录 BF16 参数 **7,298,011,136**。官方归档的三个权重片合计 **14,596,063,712 字节**。模型页面的数据集元数据和家族表标记 Math，卡片末尾 RLVR 小节同时写有 Code 数据集。实验以固定发布版本的实际行为判定专长。[官方固定发布](https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Math/tree/364820b002fc8e81d11a81c7fc9dd6b49c83cd05) · [发布元数据及分片摘要](https://huggingface.co/api/models/allenai/Olmo-3.1-7B-RL-Zero-Math/revision/364820b002fc8e81d11a81c7fc9dd6b49c83cd05?blobs=true)

三片权重的摘要与官方 `step_800` 上传提交逐一相同。原版 Math、原版 Code 和另一个新版 Code 的权重上传分别标记 `step_2000`、`step_3000` 和 `step_2000`。本文的新版对照以实际 checkpoint 为单位。[新版 Math 上传](https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Math/commit/034ca0e0833aceaf752470f60fab59ec49fd41df) · [原 Math 上传](https://huggingface.co/allenai/Olmo-3-7B-RL-Zero-Math/commit/22e0bf7c42561e96ea5f1b9ddf5ee14bea2ddbcf) · [原 Code 上传](https://huggingface.co/allenai/Olmo-3-7B-RL-Zero-Code/commit/21af36bd49dbebbd54043cb08ebfd7dea23be497) · [新版 Code 上传](https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Code/commit/6ead84e499df0241d9db2bd98b6b2b80e326a917)

| 权重文件 | 字节 | 官方 SHA-256 |
| --- | ---: | --- |
| `model-00001-of-00003.safetensors` | 4,969,984,976 | `c2cc7984cd63582ca6f813e87022140556bd1c5d007015a301b350dfb2a96dcf` |
| `model-00002-of-00003.safetensors` | 4,981,161,496 | `bc03dcc0a9291a476902e675a0a0215ef423f032f9fa283e8ee4016a08575bf9` |
| `model-00003-of-00003.safetensors` | 4,644,917,240 | `cad83510bc384ac2ec7f58fd57d76819d8d5da486c342fb11e3537548a7461db` |

新版与公共底座的 100,278 项词表 ID 对应完全一致。相对本轮共享的原版 Math 分词器，11 个保留或控制词元 ID 的名字不同。固定的 12 条提示逐词元相同，停止 ID 100257、100265 对应同一词元。配置相对原版 Code 和公共底座只发现 `transformers_version` 与 `use_cache` 默认值差异。新版发布模板把 “math problem” 改为 “problem”。本轮用既有的预分词输入和共享解码器比较权重更新。[固定模型及元数据指纹](../../configs/math_code_revision.json) · [原始生成配置](../../configs/generation.json)

三片下载后按预登记摘要独立复核，模型与公共底座、原 Code 的 **355 个张量名称、形状和 dtype** 全部一致。经验证的本地 `source.json` SHA-256 是 `a2357f14a83d878d8830aea1daced04adff44b93b0efe2b834817dc002d4e2d8`。生成端点实测参数数为 **7,298,011,136**。[兼容性与逐题记录](math_code_revision_scores.json)

## 评估与解释

沿用封存的 BF16 分层 RoPE 贪心解码，批大小 6，数学各跑 512 和 2,048 词元，代码跑 384 词元。较短两档缓存长度 896，数学长档缓存长度 2,432。原版两位教师的结果先校验归档摘要再复用。数学分别查看带标准标记的正确答案、原数字提取和未因长度截断的数字提取。对有新增覆盖的输出另行检查是否给出完整答案。代码以真实执行全部断言通过记分。

这 12 题只用于小样本筛选。成立的双向证据需要同时出现新版 Math 单独完成的数学题和原版 Code 单独通过的执行题，二者都依据同一任务的逐题比较。达到这一条件后，独立题目上的教师复核仍需验证迁移价值。本轮没有调校任何权重，使用零校准词元。

## 真实生成结果

| 口径，每档 6 题 | 新版 Math | 原版 Math | 原版 Code | 新 Math / 原 Code 独有通过 |
| --- | ---: | ---: | ---: | ---: |
| GSM8K 512，带标准标记正确 | 0 | 0 | 1 | 0 / 1 |
| GSM8K 512，原数字提取 | 5 | 0 | 4 | 1 / 0 |
| GSM8K 512，非截断数字正确 | 3 | 0 | 3 | 0 / 0 |
| GSM8K 2,048，带标准标记正确 | 0 | 0 | 2 | 0 / 2 |
| GSM8K 2,048，原数字提取 | 5 | 3 | 4 | 1 / 0 |
| GSM8K 2,048，非截断数字正确 | 5 | 1 | 4 | 1 / 0 |
| MBPP 384，实际执行 | 3 | 3 | 3 | 0 / 0 |

新版在短预算多命中的 `gsm-train-05937` 生成到第 512 词元时仍在验算，末段已经出现正确的 42。长预算下它用 **597 词元**给出明确的最终答案 42 并正常 EOS；原 Code 在同题生成到 2,048 词元仍未给出正确数字。这是该批唯一的新版 Math 独有完整数学通过。新版正确结束的五道题写出 `The final answer is …`，因此原 `Answer:` 标记口径均计零。新版的触顶数由短档 3/6 降到长档 1/6，原 Code 对应 3/6 和 2/6。[原始评分、结束方式及逐题独有覆盖](math_code_revision_scores.json)

三位教师执行通过的都是 `mbpp-val-536`、`mbpp-val-583`、`mbpp-val-514`。新版 Math 的三道失败与原 Code 逐题同类型，分别为两道答案错误和一道运行异常。样本中观察到新版 Math 的单向数学新增覆盖，代码没有独有覆盖，未达到预锁的双向教师判定条件。[逐题验证及归档摘要](math_code_revision_scores.json)

## 复现

~~~bash
.venv/bin/python -m scripts.fetch_models olmo-math31 --workers 20
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.math_code_revision freeze
.venv/bin/python -m scripts.math_code_revision run --device cuda:5
.venv/bin/python -m scripts.math_code_revision report
~~~

旧版逐题生成文件保存在 `results/ifeval_fusion/math_code_readiness/`。新版完整响应和兼容性记录保存在 `results/ifeval_fusion/math_code_revision/`。[原版教师的复现流程](math_code_readiness.md)
