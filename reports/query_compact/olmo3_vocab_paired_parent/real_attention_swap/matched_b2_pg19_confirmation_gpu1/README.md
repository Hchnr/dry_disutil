# OLMo 3 7B 双路 PG-19 的 GPU1 复查

2026-12-19，在 GPU1 的 H100 80GB 上按原协议持租采样 24 次。最低可用显存为 **75,455 MiB**，超过 34 GiB 的门槛。GPU 利用率为 **8–43%**，中位数 **17%**、P90 **40%**，均超过原先锁定的 **10%** 和 **20%**。本次在就绪检查结束后释放租约，未加载模型或计时。 [GPU1 就绪检查原始记录](attempt_01/readiness.json)

采样前后的计算进程列表为空。结束后一次独立 NVML 查询记录到 5 个图形进程，单进程 SM 使用率样本为 **3–6%**。GPU1 的就绪判定使用整卡利用率，图形进程明细只用于解释该次补充观察。 [GPU1 NVML 快照](passive_nvml.jsonl)

GPU1 方案沿用原两条 PG-19 输入、640 词元前缀、31 步增量、BF16 SDPA 全图、逐位精度检查以及 48 对冻结轮换。完整请求相对教师的配对 95% 区间上界仍须不超过 +5%。GPU5 的两次失败记录和原协议保持原档。 [GPU1 设备变体（公开摘要）](protocol.public.json) · [原低干扰协议及结果](../matched_b2_pg19_confirmation/README.md) · [GPU5 共享负载诊断](../matched_b2_pg19_shared_load/README.md) · [复跑入口](../../../../../scripts/confirm_olmo_paired_parent_b2_gpu1.py)

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
confirmation_dir=$(mktemp -d)
.venv/bin/python scripts/confirm_olmo_paired_parent_b2_gpu1.py attempt --output "${confirmation_dir}/attempt"
~~~
