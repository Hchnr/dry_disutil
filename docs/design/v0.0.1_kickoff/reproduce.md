# DryDistill v0.0.1 复跑说明

[实验计划](plan.md) · [执行记录](record_20261217.md) · [结果与边界](conclusion.md)

从仓库根目录执行。以下按依赖关系串行列命令，单卡时使用逻辑设备 `cuda:0`。本次实测把不同模型分配到多张共享 H100，未使用模型并行。GPU 负载、算子和驱动有差异时，时间和 BF16 贪心输出可能变动。

## 只复算已发布的结果

在安装 NumPy 的 Python 3.11 及以上环境中，从项目根目录运行以下命令。无需 GPU 和模型。脚本读取 [逐题与逐篇记录](../../../reports/paired/)，复算 S、F 的正式得分和判定，核对诊断及长度对照的配对区间。

```bash
PYTHONPATH=src python scripts/review_scores.py
```

每个 CSV 的 `index` 是任务内配对行号。多选和生成任务按模型记录 0 或 1。WikiText-2 记录每篇的目标 token 数和各模型总负对数似然。长度对照表复用原始代码任务得分。只核对单个方向可以加 `--groups s`、`--groups f` 或 `--groups length`。此步骤不重放模型、不重新执行生成代码，不检查未发布的原始文本。完整复现按下文执行。

## 环境与小规模验证

实测为 Linux、Python 3.12、PyTorch 2.12.0a0（NVIDIA 26.04 环境）、Transformers 5.6.2、Accelerate 1.16.0、safetensors 0.8.0、NumPy 2.1.0、SciPy 1.17.1、PyArrow 23.0.1。通用任务加速和 OLMo 生成使用与 PyTorch、CUDA 匹配的 FlashAttention 2.7.4.post1，需要可用的 `flash_attn_with_kvcache` 和 Triton 交叉熵。已有合适 CUDA 环境时可按以下方式复用。

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
export PYTHONPATH="$PWD/src"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=6
python -m pytest -q
python -c 'from flash_attn import flash_attn_with_kvcache'
```

单元测试无需下载真实检查点。没有支持的 GPU 时会跳过 CUDA 解码测试。代码题执行器需要 Linux、`libseccomp.so.2` 和可执行 chroot、降权的隔离容器。运行前会约束 CPU、内存、文件、进程和系统调用。初始化失败即终止，不能用宿主 Python 直接执行生成内容。建议在专用的无外网评测容器中运行已准备好的代码题。因只预载部分标准库，一些依赖额外模块的答案可能失败。

## 下载与输入核对

`configs/models.json` 固定检查点提交号。下载器验证 LFS SHA256 或 Git blob ID，通过后写入 `source.json`。可按模型别名分批运行。模型不做量化，全部实验含临时对照建议预留 350 GB 以上空间。F 主方案写入 `artifacts/f/allocate`，其余 F 对照默认通过软链接指向 `configs/fusion.json` 的 `scratch`，本次在本机临时盘。需要长期保留对照时可先修改该目录，或在全新输出目录下使用导出命令的 `--local` 选项。

```bash
python scripts/fetch_models.py qwen qwen-instruct
python scripts/fetch_models.py olmo-math olmo-code olmo-base
python scripts/fetch_models.py pythia-data-seed1 pythia-data-seed2 \
  pythia-weight-seed1-corrected pythia-weight-seed2-corrected
python -m drydistill.eval_data
python -m drydistill.probes
export HF_HUB_OFFLINE=1
python scripts/check_references.py
```

`eval_data` 准备 WikiText-2 和三项通用任务。`probes` 为 Qwen 与 OLMo 固定同一批原文，因而两种分词器都需就绪。只复现 Qwen 压缩与通用评测时，下载 `qwen`、执行 `eval_data` 后即可进入 S。打包完整的 S 报告还需要 `probes` 的诊断清单和 `stats qwen` 的元数据。生成用的诊断题和正式题分开保留，参考解只供执行器自检。模型和数据清单见 [来源摘要](../../../reports/provenance/)。

## M0 权重与激活统计

```bash
python -m drydistill.stats qwen --device cuda:0
python scripts/stats_report.py qwen
python scripts/alignment.py qwen --device cuda:0
python -m drydistill.stats olmo --device cuda:0
python scripts/stats_report.py olmo
python scripts/alignment.py olmo --device cuda:0
python -m drydistill.independent --device cuda:0
```

两个 SwiGLU 模型组按 `configs/stats.json` 输出逐层 JSON，三层另做替代预测和等价变换。Pythia 检查点按组内相同配置、词表和输入 ID 配对，在 FP32 下测量带偏置的 GELU，不使用 SwiGLU 公式。全量数据在 `results/m0/`，轻量对照在 `reports/`。

## M1-S 和 M2-S 单教师压缩

```bash
python -m drydistill.single_probe --model qwen
python -m drydistill.single_export --stage all
python scripts/single_verify.py
python scripts/single_report.py
python scripts/single_screen.py
python -m drydistill.single_bound
python scripts/single_cost.py
python scripts/single_drift.py
python scripts/eval_queue.py --groups s --device cuda:0 --fused
python -m drydistill.eval_report --family s
python -m drydistill.eval_contrasts --family s
python scripts/eval_plot.py
python scripts/package_reports.py s
```

- 仅构造无样本学生可用 `--stage dry`。`--stage all` 包含全部对照和验证集深度诊断。每个输出的 `mapping.json` 记录保留集、变换、校准、开销和权重校验值。纯权重学生构造与后续验证分开核算。
- `4096_weight_weight` 为主档，`4096_cal_weight32` 为只用 32 段校准选配，`4096_cal_cal32` 同时校准选配和补偿。模型路径统一为 `artifacts/s/<名称>`，可用 `AutoModelForCausalLM.from_pretrained` 独立加载。
- `single_screen` 检查预定下界，`single_bound` 是后加的低阶 Hermite 筛选探索。`single_cost` 单独计时并检查映射一致，`single_drift` 只做验证集归因。这些步骤均不改写学生。

## M1-F、M2-F 与条件实验 M3

```bash
python -m drydistill.single_probe --model olmo-math --batch 1
python -m drydistill.single_probe --model olmo-code --batch 1
python scripts/single_report.py
python scripts/fusion_queue.py --gpus 0
python scripts/generation_queue.py --mode diag --device cuda:0
python -m drydistill.generation_report diag
python -m drydistill.generation_report gate
cat results/generation/gate.json
```

`fusion_queue` 会构造直接平均、按误差分配、每对留一、同交换数随机、双宽、替换单侧 FFN 及四种固定配置强基线，并重放共享输入，检查导出哈希。若分步执行，等价导出命令为 `python -m drydistill.fusion_export --methods m1 m2 --device cuda:0`，随后执行 `python -m drydistill.fusion_probe --device cuda:0` 和 `python -m drydistill.fusion_report --check-hash`。批量方式不同会影响共享开销。

下列命令只在 `start_m3` 为真时增加四份小模型。M3 是否启动由两份 M1 局部诊断和三个模型各 64 道诊断题决定。双宽模型仅作诊断。正式生成队列读取已冻结的判断文件。

```bash
if python -c 'import json, sys; sys.exit(not json.load(open("results/generation/gate.json"))["start_m3"])'
then
  python -m drydistill.fusion_export --methods m3 --device cuda:0
  python scripts/eval_queue.py --groups m3 --device cuda:0 --fused
fi
python scripts/eval_queue.py --groups f --device cuda:0 --fused
python scripts/generation_queue.py --mode formal --device cuda:0
python -m drydistill.eval_report --family f
python -m drydistill.eval_contrasts --family f
python -m drydistill.generation_report formal
python -m drydistill.fusion_report --check-hash
python scripts/fusion_tables.py --output reports/f
python scripts/fusion_identity.py
python scripts/fusion_plot.py
python scripts/package_reports.py f
```

### 两教师强基线的具体定义

设公共底座为 $W_0$，每位教师的更新为 $\Delta_t=W_t-W_0$。以下配置冻结后不调参。结果仅代表此处的两教师实现。

| 方法 | 此处的实现 |
| --- | --- |
| Task Arithmetic | 所有参数使用 $W_0+\Delta_1+\Delta_2$。两项系数同取 0.5 时等价于直接平均 |
| TIES | 每位教师全模型按更新绝对值精确保留前 20%，同值按固定张量和坐标顺序选取。按更新和的符号确定方向，将同号非零项求均值，互相抵消时取 0 |
| [TSV](https://arxiv.org/pdf/2412.00081#page=6) | 每个二维更新各取较小维度一半的奇异方向，本轮各 2,048 个。拼接后对两侧分别做极分解正交化，用原奇异值重建。缩放系数为 1 |
| [ACTMat](https://arxiv.org/html/2604.01329v2#S3.SS3) | 令 $C_t=\Delta_t^\top\Delta_t$，采用[官方增量实现](https://github.com/marawangamal/actmat/blob/774ee932918cbfab5a11e67a80a168d6185c5ff4/src/merging.py#L213-L227)的 $W_0+(\sum_t\Delta_t C_t)(\sum_t C_t)^+$。FP64 对称特征分解，阈值为最大特征值乘输入维度和 FP32 机器精度。被截断方向保留底座分量 |

TSV 和 ACTMat 对嵌入、输出头及非矩阵权重取均值，处理每层 7 个投影，共 224 个矩阵。与[参考脚本的大矩阵回退规则](https://github.com/marawangamal/actmat/blob/774ee932918cbfab5a11e67a80a168d6185c5ff4/src/core/merge.py#L43-L62)有差别，本次也处理宽度超过一万的 96 个 FFN 矩阵。下投影对应的 Gram 矩阵为 11,008 阶，两份更新的秩之和最多 8,192。此时先求差再合并和用完整权重直接右乘伪逆通常不等价。

### 诊断后增加的截断和模板对照

```bash
python scripts/template_check.py --device cuda:0
python scripts/length_control.py diag --device cuda:0
python scripts/length_control.py diag --report
python scripts/length_control.py formal --device cuda:0
python scripts/length_control.py formal --report
```

换行对照比较数学教师、代码教师、直接平均和主方案。长度对照另加公共底座。换行对照仅在诊断题上运行，先校验主提示恰好比数学教师原生模板多一个末尾换行（ID 198），再移除它。长度对照沿用主提示，只将数学最大生成长度改为 2,048，并相应扩大缓存。重算综合分时固定原来的代码任务逐题得分，另列两次代码得分不同和生成文本不同的题数。数学按解码文本的前缀是否相同分组计数。因批次和缓存变化会影响 BF16 推理，全部样本的差异只能解释为更换预算后的重跑差异。使用独立目录，不影响正式判据或 M3 决定。

### 生成预检与独立复核

```bash
python scripts/check_decode.py olmo-base olmo-math olmo-code mean allocate math_ffn code_ffn task ties tsv actmat --device cuda:0
python scripts/check_random_tests.py
```

每次生成前取首题的前 40 个 token，核对预填充和一次增量解码的 logits。TIES 在增量一步与原生整段重算的比较中超过 6%。因此增加同缓存复核，具体条件和首次异常见[执行记录](record_20261217.md)。这两个版本只改动预检，已保存[补丁](../../../reports/f/decode/verification.diff)和[摘要](../../../configs/decode_audit.json)。汇总接受经验证的两个版本，单次生成续跑仍要求原始文件摘要一致。要复现旧版的未完成任务，请在隔离副本中反向应用补丁。

补充数值检查每个不同的原宽度模型各用 16 道诊断题和一个短前缀。比较单条输入的原生 SDPA 全序列、原生缓存、快速缓存三条路径，只检查首步和紧随的一步。结果见[逐条记录](../../../reports/f/decode/)。固定前缀符合容差不能保证任意完整提示下的首选词元一致。HumanEval 的 38、50、53 号测试使用未固定种子的 Python 随机数。复判脚本仅在执行这些题的断言前分别固定种子 0 和 20261217，沿用原隔离器，不改写主成绩。

### 协议和结果解释

- **通用能力**。所有模型用相同原始提示。三项任务按候选字符串的字符数归一化对数似然，另存未归一化分数。WikiText-2 逐文章统计非重复目标 token 的总负对数似然。详细设置见 [eval.json](../../../configs/eval.json)。
- **专长**。所有模型共用数学教师分词器，不使用默认对话模板。数学按显式答案优先、否则取最后一个数的规则判断。HumanEval 从原函数签名续写，截断新顶层定义等内容，贪心生成一次，报告通过率。提示、停止符与长度见 [generation.json](../../../configs/generation.json)。该协议适用于组内对照，与论文或模型卡的分数不直接可比。生成报告的 `marked_correct` 和 `fallback_correct` 分别统计有明确标记以及使用末尾数字规则答对的题数，`cutoff_correct` 统计达到生成上限但提取结果恰好正确的题数。最后一列与前两列有重叠。
- **置信区间**。按题或文档配对抽样 10,000 次。数学和代码的重采样按固定题号顺序生成，与参评模型个数无关。融合综合分每次先在每位教师内部等权平均两个任务，再重新选较高者。正向超越要求区间下界大于零，通用均分差区间下界至少 −1 个百分点。区间跨越边界时标为证据不足。只评估预定主方案是否达标，各项事后对照未作多重比较校正。
- **结果存储**。`results/eval/` 为逐题计分和部署测量，`results/generation/` 为逐题生成与执行判定，`results/f/` 为融合配额与共享输入误差。队列遇到已完成的任务会跳过。改变模型或协议后使用独立输出目录或新工作区，避免混用旧标记。发布到仓库的 `reports/` 不含评测题文、参考解和生成代码。
