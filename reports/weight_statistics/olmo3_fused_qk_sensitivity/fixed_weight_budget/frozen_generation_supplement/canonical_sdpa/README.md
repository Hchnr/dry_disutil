# 统一 Transformers SDPA 下的三实体生成复验

原 Flash KV 生成前置检查稳定失败后，将完整融合母体、同参真实状态 KL 和纯权重三个已写盘实体都交给同一个 Transformers BF16 SDPA 入口。仍用同一原版 64 道数学和 36 道程序、提示顺序及 token ID，使用分层 RoPE、固定 batch 8、左填充原生缓存、贪心和冻结上限 2,048 / 1,536。严格评分沿用原精确值判定或代码隔离执行并要求真正 EOS。三臂重新生成，配对基于这次的同后端轨迹。 [原 Flash 门槛失败](../README.md) · [统一 SDPA 协议](protocol.json) · [纯权重实际参数和正文](../../README.md)

## 完整配对结果

| 检查点 | 严格数学 / 64 | 原始数学 / 64 | 数学 EOS / 64 | 严格程序 / 36 | 两域严格等权 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 完整融合母体 | 22 | 25 | 26 | 15 | 38.02% |
| 同参真实状态 KL | 20 | 23 | 23 | 14 | 35.07% |
| 纯权重 4.99622% | 24 | 24 | 29 | 11 | 34.03% |

| 纯权重相对对照 | 严格数学，百分点［95% 区间］ | 严格程序，百分点［95% 区间］ | 两域严格等权，百分点［95% 区间］ |
| --- | ---: | ---: | ---: |
| 完整融合母体 | +3.13［−4.69，+10.94］ | **−11.11［−22.22，−2.78］** | −3.99［−10.50，+1.91］ |
| 同参真实状态 KL | +6.25［0.00，+14.06］ | −8.33［−19.44，0.00］ | −1.04［−6.94，+4.69］ |

三臂的全部 36 道程序均自然结束。纯权重对完整母体 0 增、4 失，对真实状态 KL 0 增、3 失，差异来自执行评分。数学三个模型的生成中位数均为 2,048 token。完整母体和同参 KL 各有 3 道给出正确结果但触顶，纯权重的 24 道正确题全部自然结束。纯权重在这组数学的严格分数点估计较高，正文 PPL 接近母体的同时，程序严格通过率出现下滑。两域等权区间为本次复用题册上的探索结果。 [六份严格收据与全部配对](paired.json) · [程序端点逐轨迹指纹](code_endpoint.json)

## 复现

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.eval_olmo3_gain_weighted_canonical_panel freeze
.venv/bin/python -m scripts.eval_olmo3_gain_weighted_canonical_panel gain_weighted_20480
.venv/bin/python -m scripts.eval_olmo3_gain_weighted_canonical_panel interp75
.venv/bin/python -m scripts.eval_olmo3_gain_weighted_canonical_panel kl_budget
.venv/bin/python -m scripts.eval_olmo3_gain_weighted_canonical_panel summarize
```

三条生成命令可并行，分别取得设备 5、2、3 的租约。
