# 15 层逐位奇宽 K 的独立低干扰确认

固定原 6.14565% 学生及同权重 15 层替换。完整稠密教师、同权重旧学生、新学生使用相同的原生 SDPA、CUDA Graph 粒度、双行 K/V 交付及生成时点。新冻结的 C4 前缀来自 `tofillabackpack.org` 与 `ivorytonplayhouse.org`，PG-19 两条来自第 49596 和 29973 册，每行 1,280 词元。排除了已登记的请求 ID 和连续 64 词元窗口。每次真正交付首批两个 ID，再生成 31 步并交付余下 ID。[两组独立输入和完整规约（公开摘要）](protocol.public.json) · [原共享 A/A 对照](../shared_request/README.md)

沿用原 H100 持租门槛。每秒采样一次，共 24 次，最低可用显存 34 GiB，整卡利用率中位数不超过 10%，P90 不超过 20%。通过后还须完成同权重全词表 BF16、自由和确定续写 ID、有效 K/V 逐位检查，再做每组 24 块的同教师 A/A 轮转。首批和完整请求相对同图教师的普通及四块区间上界须同时不超过 +5%，各自的 A/A 区间须落在 ±5%。冻结规约要求计时前重新检查原负载条件，并保留全部计时期间的外部进程观察。[原低干扰门](../../../matched_b2_rms_long_requests/README.md)

| 持租检查 | 利用率中位数 | 利用率 P90 | 最低可用显存 | 就绪 |
| --- | ---: | ---: | ---: | --- |
| GPU6 预查 | 100% | 100% | 49,291 MiB | 否 |
| GPU5 备用预查 | 94% | 100% | 58,024 MiB | 否 |
| GPU6 正式复查 | 100% | 100% | 49,676 MiB | 否 |

正式复查的 24 点整卡区间为 59%–100%，外部 CUDA 进程在检查前后均驻留。新独立 C4 和 PG-19 未执行计时，正式 +5% 尚无通过证据。精度和形状排查单独记录。[GPU6 预查](precheck_gpu6.json) · [GPU5 预查](precheck_gpu5.json) · [GPU6 正式采样](gpu6_1/readiness.json) · [停止记录](gpu6_1/status.json) · [短形状可移植性](../short_b2_portability/README.md)

复查沿用原二进制。以新的 `--trial` 值执行 `python -m scripts.confirm_olmo_b2_odd_k_low_interference run --device 6 --trial 2` 可保留本次原始条件和记录。
