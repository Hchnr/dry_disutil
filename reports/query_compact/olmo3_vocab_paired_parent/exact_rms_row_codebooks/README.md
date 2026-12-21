# 7B 合格实体的 BF16 RMS 行无损归档

从已经通过原质量验收并完成零增益打包等价复验的 OLMo 3 7B 父件出发，按张量内的 BF16 原始位型对 RMS 增益和对角能量行分别建立局部码本。每个位置用定长整数指向该行中的原值。共享 BF16 位型只发生在磁盘表示中。恢复后保持父件 **6,849,410,802 个参数**、活动投影宽度、RMS 分母和常驻张量形状。归档没有加入常规运行时入口，也没有新增文本、前向或拟合。[已验收父件及精确打包入口](../exact_packed_gains/README.md)

| 权重类别 | 归档向量 | 转成整数引用的 BF16 值 | 位索引字节 |
| --- | ---: | ---: | ---: |
| 残差与最终 RMS 增益 | 65 | 255,320 | 259,584 |
| 活跃 Q/K RMS 增益 | 64 | 152,593 | 193,835 |
| Q/K 分母对角能量行 | 64 | 256,256 | 228,352 |
| 合计 | 193 | **664,169** | **681,771** |

64 条对角能量行原有 **262,144 个非零 BF16 值**，逐行去重后共保留 **5,888 个值**。线性分母草图逐行建立码本时，位索引成本抵消了可省字节，结构扫描也没有发现全零 SwiGLU 或 V/O 通道。输入和输出整行按 BF16 位型筛查均无完全重复。[父件精确可共享结构普查](../shared_qk_rms_native_bins/remaining_exact_bf16_7b.json)

计入位索引、描述文件和权重文件头，实物模型包由 **13,712,172,917** 字节变为 **13,711,594,158** 字节，净少 **578,759 字节**。从归档文件重新解码 **357 张**主模型张量的 **6,849,368,306 个 BF16 值**，全部与父件逐位一致。分词器、配置和两份嵌入参照等 **11 个**原 sidecar 继承原文件，逐文件指纹也已落盘。收益只计磁盘模型包。[全量权重重读和实物指纹](physical_audit.json) · [归档规则](protocol.json)

在仓库环境先恢复原检查点形态，再使用父件已有的加载入口。

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1
.venv/bin/python scripts/olmo7b_rms_row_codebook_archive.py verify
.venv/bin/python scripts/olmo7b_rms_row_codebook_archive.py restore --output /tmp/restored_olmo7b_rms
~~~

[离线归档、校验和恢复程序](../../../../scripts/olmo7b_rms_row_codebook_archive.py)
