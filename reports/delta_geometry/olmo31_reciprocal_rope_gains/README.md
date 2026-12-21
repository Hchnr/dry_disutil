# 只改相对位置交叉项的等参 Q/K 增益传递

原全量专项与通用验收已完成。新版等参学生在 GSM8K 正确 **892/1,319**、HumanEval 通过 **79/164**，原专项等权分相对最强来源教师提高 **2.24 个百分点［+0.19, +4.37］**。 [正式验收与逐题迁移](formal/README.md)

上一轮新版模型沿用原 Q/K 掩码衰减，完成数学由仅供体融合的 727 道增到 739 道，HumanEval 由 76 道降到 72 道。本轮将旧增益更新分解成能改变零相对距离分数的部分，以及只影响 RoPE 位置旋转交叉项的部分。检验后一部分能否保住代码并带来正确收束。直接从已封的 Code 3.1 加入 Math 3.1 差量的 `donor_only` 出发，保持真实 **7,298,011,136** 个参数，本次权重写回没有新增样本、前向或反向。供体起点继承先前构造的真实轨迹估计，历史两次构造尝试共重放 256,392 个输入位置。[上一轮原正式四臂](../olmo31_donor_topology_factorial/README.md) · [供体构造成本](../olmo31_sequence_weight_balance/README.md) · [本轮预锁（公开摘要）](protocol.public.json)

## 实体映射与对照

旧掩码的减半对应每个坐标的对数位移 $0$ 或 $-\log 2$。先将同一头内的 Q 和 K 对数位移投影为反号，再将同一 RoPE 二维平面的两个对数位移中心化，最后限定只使用最慢半数的平面。设最终位移为 $d$，原生归一化增益写成

$$g'_{Q,j}=e^{d_j}g_{Q,j},\qquad g'_{K,j}=e^{-d_j}g_{K,j}.$$

在实数运算下，同位置的每个 $g'_{Q,j}g'_{K,j}$ 都等于原乘积。二维平面的两个对角项在任意距离下保持。两个交叉项分别乘 $e^{2d}$ 和 $e^{-2d}$，相应变化带有 $\sin(\delta\omega)$。Q、K 投影和 RMS 分母原样计算。实证对比采用实际落盘 BF16 增益，按层给旧掩码的常规衰减配平 Q/K 权重平方位移。两组各 64 张增益写入同一原生模型结构。另比较未衰减的供体融合与两位完整原教师。推理中所有条件各用一份权重。[构造、打包、原生运行](../../../scripts/olmo31_reciprocal_rope_gains.py)

盲测沿用此前封存且当时未开启的 20 道 GSM 作者训练划分题与 12 道已验证参考实现的新编程序。确认两类题均不在既往构造集合，旧留出封存后至本轮冻结前新增的六份真实结果也没有任一保留题 ID。数学要求真实 EOS 和数值正确的显式答案，程序实际执行。超过两位原教师中最强者的双任务等权严格分下界，同时超过未衰减与同剂量对照并保住原 Code 通过数，才符合原正式测试的进入条件。[冻结题面、来源、阈值（公开摘要）](protocol.public.json)

## BF16 实体与相对距离

真正改变了 4,204 个 Q/K 增益坐标，全部位于原先指定的低频半区。两份增益包的平方位移为 **144.26843 / 144.27330**，逐层最大偏差 **0.1919%**。等剂量对照在各层对原掩码的衰减幅度为 **9.38%–49.89%**。从落盘张量独立复核，所有增益保持 BF16、64 个键完整，候选没有改变高频半区。BF16 之后，零距离乘积的逐层相对 Frobenius 误差中位数 **0.0281%**、最大 **0.0705%**。[增益文件 SHA、实写剂量、层别频率和相位测量](construction.json)

| 相对距离（词元） | 倒数增益系数变化 | 等剂量常规增益系数变化 |
| ---: | ---: | ---: |
| 0 | 0.0281% | 4.4317% |
| 8 | 0.0601% | 4.1499% |
| 32 | 0.2192% | 4.0058% |
| 128 | 0.8568% | 4.1435% |
| 512 | 3.2285% | 4.0267% |
| 1,024 | 5.9748% | 3.8828% |

表中为逐层 $operatorname{diag}(g_Q)R_\delta\operatorname{diag}(g_K)$ 的相对 Frobenius 变化中位数，实际使用各层训练时的滑窗或全局频率。该量以标准化的投影坐标为输入，说明干预改变系数的相对距离分布。它不能直接给出真实上下文的注意力质量或任务成绩。[逐层数据](construction.json)

## 原生评测入口核验

原 Math 教师在一条被截成 48 词元的通用探针上中止。这个探针以 Flash 预填取首词元，与原生 SDPA 预填的 argmax 不同。两份 logits 相对误差为 **0.6175%**，同缓存增量步的 argmax 一致。实际评测使用 SDPA 在完整提示上预填及取首词元，然后把该缓存交给 Flash。故另行冻结 Math 参考恢复，只复核并补跑该教师。锁定的 **32/32** 个完整提示在相同 SDPA 缓存和首词元下，续步与原生 SDPA argmax 逐题一致，logits 相对误差中位数 **0.378%**、最大 **1.168%**。32 道都走其余各臂相同的实际入口，先前四臂保持封存。[原失败与恢复规则](math31_recovery.json) · [逐项预检](math31_native_preflight.json) · [恢复脚本](../../../scripts/recover_olmo31_reciprocal_math_reference.py)

## 冻结盲测结果

| 模型 | 原严格数学 / 20 | 原数字正确 / 20 | 数字正确且真实 EOS / 20 | 盒装格式兼容复核 / 20 | 程序执行 / 12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 未衰减供体融合 | 15 | 18 | 17 | 17 | 4 |
| 倒数增益实体 | **19** | **19** | **19** | **19** | **4** |
| 同剂量常规衰减 | 14 | 17 | 17 | 16 | 4 |
| Code 3.1 | 15 | 16 | 16 | 15 | 4 |
| Math 3.1 | 12 | 14 | 14 | 13 | 3 |

预锁的等权严格分相对每次重采样的最强原教师为 **+10.0 个百分点［+2.5, +19.17］**，相对同剂量 **+12.5［+5.0, +22.5］**，相对未衰减起点 **+10.0［+2.5, +20.0］**。候选、Code 3.1、未衰减供体和同剂量对照通过的四道程序逐题相同。候选相对未衰减起点的生成内容在 16/20 道数学与 2/12 道程序上改变。[冻结评分、配对区间、五臂 SHA](results.json) · [逐题两种收束复核](per_item.csv)

原严格分的四道增益中，两道真正从触顶转为正确 EOS，另两道原来就用盒装格式写了正确答案并以 EOS 结束。候选将后两道改写成解析器认可的独立明示行。采用数字正确且真实 EOS 后，候选相对未衰减起点和同剂量对照均新增两题、失去零题，相对 Code 3.1 新增三题、失去零题。相应等权综合分别为 **+5.0［0, +12.5］**、**+5.0［0, +12.5］** 和对原最强教师 **+7.5［0, +15.0］**。另用宽容末尾纯数值盒装写法、仍要求原数字一致及实际 EOS 的复核，相对最强原教师 **+10.0［+2.5, +17.5］**。真实完成方向和预锁主分一致，涵盖格式的实际完成比较仍允许零增益。[辅助口径和配对区间](completion_audit.json) · [辅助复核代码](../../../scripts/report_olmo31_reciprocal_completions.py)

## 正式评测准备

已导出原生整模 BF16 检查点。`model.safetensors` 为 **14,596,063,960 字节**，全 **355** 张张量从落盘重读，与盲测的供体加增益包逐位一致。原配置和分词资产校验值完全相同。全文件加核验共约 **37 秒**。[整模回执](formal/checkpoint.json) · [原生重载核验](formal/native_reload.json)

原正式 **1,319 道 GSM8K + 164 道 HumanEval** 的题目顺序、原提示词元、预算与双教师既有输出均已封。每次配对重采样仍取最强完整教师，同时报告原数字、真正完成和代码执行。原通用 **14,256** 题仍作为独立门槛。本轮未启动正式推理。用三份同尺寸正式运行的实测时间 **800–1,265 秒** 估算，本档专项需约 **13–21 分钟单卡**，另计通用评测。当前最重要的未决问题是原数字加 EOS 的增益能否在更大数据上复现。[正式协议与历史计时（公开摘要）](formal/protocol.public.json) · [原门槛](../olmo31_sequence_weight_balance/donor_only/formal/README.md)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_CACHE_PATH=/tmp/dry_disutil_20261218/olmo31_reciprocal_rope_gains/cuda_cache
mkdir -p "$CUDA_CACHE_PATH"
scratch=/tmp/dry_disutil_20261218/olmo31_reciprocal_rope_gains
.venv/bin/python scripts/olmo31_reciprocal_rope_gains.py freeze
flock -n /tmp/dry_disutil_20261218/cuda5.lease \
  .venv/bin/python -u scripts/olmo31_reciprocal_rope_gains.py run > "$scratch/run.log" 2>&1
flock -n /tmp/dry_disutil_20261218/cuda5.lease \
  .venv/bin/python -u scripts/recover_olmo31_reciprocal_math_reference.py
.venv/bin/python scripts/report_olmo31_reciprocal_completions.py
.venv/bin/python scripts/prepare_olmo31_reciprocal_formal.py freeze
```

首次运行如在原 Math 探针中止，保留第一段日志与已完成的四臂，再使用恢复入口。完整检查点、正式协议及样本锁对应 [同一个原生正式运行入口](../../../scripts/prepare_olmo31_reciprocal_formal.py)。原接续文件位于 `results/ifeval_fusion/olmo31_reciprocal_rope_gains/`。
