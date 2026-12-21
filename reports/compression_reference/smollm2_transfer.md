# SmolLM2 基座到指令版的通道迁移

官方 360M 指令微调配方从 SmolLM2-360M 基座仓库开始，再经 DPO。配方以 `main` 指定起点。实验固定基座到 `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`，指令版到 `a10cc1512eabd3dde888204e902eca88bddb4951`。两者权重文件通过官方 LFS SHA256 校验，各有 361,821,120 个独立参数。分词器文件逐字节相同。BOS、EOS 和填充的默认配置有差异。本实验使用固定的原始文本和显式 token 序列，以 `add_special_tokens=False` 编码，两边保留相同的评测规则。[指令微调配方](https://github.com/huggingface/alignment-handbook/blob/main/recipes/smollm2/sft/config_smol.yaml) · [DPO 配方](https://github.com/huggingface/alignment-handbook/blob/main/recipes/smollm2/dpo/config_smol.yaml)

32 层中分别比较门控投影行、上投影行和下投影列。按同编号比较时，96 个矩阵的通道余弦中位数再取中位数为 **0.99720**。同层随机重配时为 **0.00046**，完整矩阵的相对权重更新范数中位数为 **7.39%**。[逐层权重统计](smollm2_shared_channels.json)

## 相同参数量，目标模型是否需要重新选通道

从冻结的基座学生读取各层宽度和通道索引，直接裁剪指令版。基座布局用 4 段训练文本共 2,048 token 校准。对照是在指令版用相同四段文本和同一宽度网格重新做逐层输出 KL 搜索。两个指令学生均为 **326,431,680** 个参数，减参 **9.781%**。迁移构造读取目标权重，目标校准 token 与目标前向批次数均为零。所有结果来自从磁盘重新加载的独立检查点。

| 开发集 | 完整指令教师 | 从基座迁移 | 指令版自行校准 | 迁移相对自行校准，95% 配对区间 |
| --- | ---: | ---: | ---: | --- |
| WikiText-2 PPL | 13.1026 | 15.6697 | 15.7743 | −0.663% [−0.938%, −0.391%] |
| PG-19 验证 PPL | 16.3782 | 19.3891 | 19.3793 | +0.050% [−0.364%, +0.463%] |
| ARC-Challenge 验证准确率 | 33.44% | 29.43% | 27.09% | +2.34 个百分点 [−1.34, +6.02] |

保持迁移的层宽，改用指令版纯范数选通道，WikiText-2 和 PG-19 PPL 分别为 30.3883 和 32.5196。用单个固定种子打乱索引后，两项逐 token NLL 升到 19.7779 和 16.6548，提示两边仍需保持通道对应关系。迁移 PPL 仍分别比完整指令教师高 19.59% 和 18.38%。这组对照支持在同源模型之间复用通道，目标教师能力的完整保留仍待验证。

[开发对照表](smollm2_transfer_development.csv) · [配对区间](smollm2_transfer_contrasts.csv) · [WikiText-2 逐篇](smollm2_transfer_wiki_validation_paired.csv) · [PG-19 逐篇](smollm2_transfer_wiki_pg19_validation_paired.csv) · [ARC-C 逐题](smollm2_transfer_arc_challenge_validation_paired.csv)

## 复跑

```bash
export PYTHONPATH=src
python scripts/fetch_models.py smollm2-360m smollm2-360m-instruct
python scripts/verify_shared_ffn.py --source data/models/smollm2-360m \
  --target data/models/smollm2-360m-instruct \
  --output reports/compression_reference/smollm2_shared_channels.json
python -m drydistill.width_search --model smollm2-360m --width 2176 \
  --step 128 --depth 3 --output artifacts/width_search_corrected --device cuda:0
python -m drydistill.width_search --model smollm2-360m-instruct --width 2176 \
  --step 128 --depth 3 --suffix-replay --output artifacts/width_search_corrected --device cuda:0
python scripts/transfer_channels.py \
  --source artifacts/width_search_corrected/smollm2-360m_2176_grid128x3_kl \
  --source-teacher data/models/smollm2-360m --target data/models/smollm2-360m-instruct \
  --output artifacts/v002_benchmark/smollm2-instruct_transfer --device cpu
```

按 [通用留出评分入口](../../scripts/compression_nll.py) 使用相同输入独立评分。PG-19 验证书和 ARC-Challenge 验证题与校准文本分开。区间是对开发样本的配对重采样。
