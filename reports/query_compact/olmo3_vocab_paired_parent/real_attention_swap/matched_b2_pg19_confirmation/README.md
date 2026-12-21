# OLMo 3 7B 双路 PG-19 部署复查

2026-12-19，GPU5 按锁定规则持租采样 24 次。最低可用显存 **58,044 MiB**，满足 34 GiB 要求。GPU 利用率中位数 **99%**、P90 **100%**，超过预先锁定的 10% 和 20% 上限。采样前后均观察到同一外部进程占用 22,954 MiB。本次未加载模型或测时，待低干扰条件下取得独立复查结果。现有 B2 结果仍为 PG-19 完整请求 **+7.14%**，配对 95% 区间 **[−19.44%, +38.65%]**。[24 条逐秒记录](attempt_01/readiness.json) · [上一轮 B2 结果](../matched_b2_graph/README.md)

## 已冻结的复跑口径

输入是此前未计时的 `pg19-test-8197` 和 `pg19-test-40700`，分别来自不同 PG-19 原书。两行都用真实的 640 词元前缀和后续 31 词元，前缀分别命中 3 和 4 个压缩词元，后续各命中 1 个。排除 40 个既有计时样本 ID，并对已归档的词元序列检查连续重合。两条新序列最长连续共有 2 个词元。原始书目哈希、摘取位置、词元和配对次序均已冻结。[协议（公开摘要）](protocol.public.json)

已在 CPU 上重算教师三个分片、学生权重与两份父词元表等 12 个模型文件的 SHA-256，并核验协议引用的 32 个非模型文件。学生权重哈希以 `f1291ad272c5` 开头。[源文件校验](source_validation.json)

教师与参数减少 6.14565% 的实体学生均使用上一轮原生分层 RoPE、BF16 SDPA 和同粒度完整预填、增量 CUDA 图。每个模型以自己的原生 eager 为参照，在固定后续、交换两行后固定后续、再返回原批次自由生成三种条件分别检查 32 步两行全词表 BF16 logits 的位模式、全部词元 ID，以及 32 层有效前缀和最终 K/V。通过后测量首批两个 ID 的同步交付和随后 31 步的批量交付。预锁 48 对，其中各有 24 对由教师和学生先跑。完整请求延迟相对教师的配对 95% 区间上界须不超过 +5%。48 对估计的是同一双输入的计时噪声，适用范围为 B2、PG-19、640 词元与该交付方式。[复跑入口](../../../../../scripts/confirm_olmo_paired_parent_b2_low_interference.py)

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/confirm_olmo_paired_parent_b2_low_interference.py validate
confirmation_dir=$(mktemp -d)
.venv/bin/python scripts/confirm_olmo_paired_parent_b2_low_interference.py attempt --output "${confirmation_dir}/attempt"
~~~
