# TF-OPD 倒数增益移植的原通用验收

在 **7,298,011,136 参数**的 BF16 子模型上运行原 **14,256 道**多选验收。该实体沿用固定倒数增益规则，在独立 TF-OPD 父模型上改写 4,204 个增益系数，实际 BF16 平方位移为 144.26843。规则移植没有消耗新构造词元、模型前向或反向。父模型继承十条已验证轨迹和 3,628 个拟合位置。子模型的完整 SHA 为 `9de4b185392d50edb98b56f3ce223079ddf9299417d3ece043e9e3db65347031`，通用和独立专项使用这同一份原生权重。[子模型回执](../checkpoint.json) · [父模型构造回执](../../../tf_opd.json) · [通用冻结协议](protocol.json)

评测复用原 PIQA、ARC-Easy 和 HellaSwag 真题、标签、字符长度归一和按层 RoPE。参照是已冻结的公共底座和完整 Code 3.1 原输出。原门槛以公共底座为准，三个单项的配对 95% 区间下界须不低于 **−3 个百分点**，任务等权宏平均下界须不低于 **−1 个百分点**。从原始题面逐一重编码提示和提示拼接选项，检查候选、公共底座和 Code 3.1 完全一致。[通用评测与配对入口](../../../../../../scripts/score_olmo31_reciprocal_tf_opd_utility.py)

## 实测结果

| 任务 | TF-OPD 倒数增益 | 公共底座 | Code 3.1 | 对公共底座准确率差，百分点（95% 配对区间） |
| --- | ---: | ---: | ---: | ---: |
| PIQA | 1,448 / 1,838 | 1,445 / 1,838 | 1,441 / 1,838 | +0.163［−0.163, +0.490］ |
| ARC-Easy | 1,917 / 2,376 | 1,920 / 2,376 | 1,920 / 2,376 | −0.126［−0.505, +0.210］ |
| HellaSwag | 7,505 / 10,042 | 7,495 / 10,042 | 7,495 / 10,042 | +0.100［−0.080, +0.279］ |
| 三项等权宏平均 | | | | +0.046［−0.121, +0.217］ |

**通过原通用门槛。** 三个单项以及宏平均的下界均高于各自门槛。对完整 Code 3.1 的宏平均差为 **+0.118 个百分点［−0.035, +0.277］**，两个宏平均区间均包含零。候选分别与两位参照核对 **67,601** 组提示或提示加选项的分词序列，编码逐项一致。[门槛判定、原始文件指纹和正确数](decision.json) · [全部配对区间](scores.json)

## 复跑

```bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u scripts/score_olmo31_reciprocal_tf_opd_utility.py freeze
flock -n /tmp/dry_disutil_20261218/cuda4.lease \
  .venv/bin/python -u scripts/score_olmo31_reciprocal_tf_opd_utility.py run --device cuda:4 --tasks hellaswag
flock -n /tmp/dry_disutil_20261218/cuda6.lease \
  .venv/bin/python -u scripts/score_olmo31_reciprocal_tf_opd_utility.py run --device cuda:6 --tasks piqa arc_easy
.venv/bin/python -u scripts/score_olmo31_reciprocal_tf_opd_utility.py report
```

两条评分命令写入不同任务目录，可以独立并行。
