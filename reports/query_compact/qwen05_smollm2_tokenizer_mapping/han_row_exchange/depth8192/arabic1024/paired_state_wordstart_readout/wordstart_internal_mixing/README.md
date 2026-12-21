# 完整词表 Qwen0.5B 的词首内部读出重分配

复用已保存的两组 16 维因子，学习词首集合内的相对概率。满矩阵在训练中的真实词首负对数似然从 **4.2667 降到 3.9208**，在 96 篇独立 C4 上却比原同态实体增加 **0.001915 BPB**（配对 95% 区间 [0.001222, 0.002652]），也劣于同存储大小的对角控制。它和原图 49k 实体的差为 **+0.009611 BPB**（[−0.002551, +0.021630]），未通过原图 49k 的预锁门槛。EWT、中文和阿语均满足相对同态实体的保留门槛。 [冻结协议（公开摘要）](protocol.public.json) · [逐文结果](per_document.json) · [统计汇总](summary.json)

## 实体与拟合

- 固定同态模型的主干、输入矩阵、原读出和 151,936 个原生词元 ID。按先前固定的词形分区截取 \(W\)，含 31,966 个非精确尾行 ASCII 词首。将缓存的学生隐藏状态 \(h\) 经过既有状态因子 \(A\)，将 \(W\) 的现有输出向量经过既有词侧因子 \(B\)，只拟合矩阵 \(K\)。增量为 \(\Delta=(hA)K(WB)^\top\)。每个位置从更新后的 \(W\) logits 中减去其 logsumexp 变化，因而舍入前保持 \(W\) 的总概率质量。模型原样传出 \(W\) 外的 BF16 logits。
- 复用早已冻结的 WikiText-2 作者训练集四段各 512 个位置及其学生最后一层缓存。其中有 184 个真实下一词属于 \(W\)。训练目标由 75% 教师在同一学生状态下的 \(W\) 内部条件分布和 25% 真实词首下一词构成。教师部分按该位置的教师 \(P(W\mid\mathrm{ASCII})\) 加权。用 RMS 标准化后的凸拟合、0.012 岭系数和逐系数 ±0.4 边界。只执行缓存头读出，新增教师和学生的主干前向均为 0，无模型反向。 [拟合回执](calibration.json)
- 满矩阵、仅对角、全零均有真实独立目录，各含同形状 \(16\times16\) BF16 张量。三个实体均有 **401,770,368 参数**，比完整教师少 **18.6754%**。模型张量及持久化模型索引共 **803,906,808 B**，比原图 49k 实体的对应口径少 2,080 B。实存增加 256 个 BF16 系数，含文件头共增加 600 B。旧模型文件和原 tokenizer 的内容摘要逐一相同。 [实体回执](construction.json)

## 独立原文结果

对同一原始 UTF-8 文本按字节计 NLL，\( \mathrm{BPB}=\mathrm{NLL}/(\log(2)\times\mathrm{字节数}) \)，数值越低越好。按文档作 10,000 次配对重采样。C4 有 96 篇新窗口。EWT 采用排除既有 27 份协议后剩余的 28 篇。中、阿 UD-PUD 各采用 40 个互不相交的原始连续八句块。四域均排除旧 ID 和之前原文归一化指纹，中、阿另与已用的旧长句核对。六臂按各自原生词元路径读入相同原文，共做 1,224 次实物评测前向。 [UD English EWT r2.17](https://github.com/UniversalDependencies/UD_English-EWT/tree/c5baffde1e106bcd828c520109eb905bfc3ac06f) · [UD Chinese PUD r2.17](https://github.com/UniversalDependencies/UD_Chinese-PUD/tree/7b54411fb8cec041c4f8794413e08878605792f3) · [UD Arabic PUD r2.17](https://github.com/UniversalDependencies/UD_Arabic-PUD/tree/2865170299b7bc25ae742fd5a0c62ca62022170c)

| 语料 | 文档 | 教师 | 原图 49k | 原同态 / 全零控制 | 对角控制 | 满方向模型 | 满方向 − 原同态 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| C4 | 96 | 1.029387 | 1.107137 | 1.114833 | 1.114664 | 1.116749 | [+0.001222, +0.002652] |
| EWT | 28 | 1.208583 | 1.327692 | 1.275907 | 1.276256 | 1.277658 | [+0.000538, +0.002859] |
| 中文 PUD | 40 | 1.485165 | 2.266873 | 1.890553 | 1.890577 | 1.890663 | [+0.000002, +0.000249] |
| 阿语 PUD | 40 | 1.055279 | 1.925919 | 1.486824 | 1.486824 | 1.486824 | [−0.00000008, +0.00000041] |

C4 上满方向相对对角控制为 **+0.002085 BPB**（[+0.001517, +0.002682]）。对角控制对原同态的差为 **−0.000170 BPB**（[−0.000448, +0.000107]）。满方向在 C4 真实的 2,747 个词首目标上多损失 **195.48 nats**，其余全部目标合计仅多损失 **0.263 nats**。EWT 的 168 个相同类型目标多损失 15.77 nats。中文和阿语的 \(W\) 目标分别只有 7 个和 0 个，主要作为副作用检查。这些结果定位到词首组内赔率的样本外变化。现有 2,048 个状态和两个固定因子上的稠密重分配扩大了训练收益，也扩大了独立英文损失。两种拟合的实际改动幅度不同，训练集上归一化前的最大绝对 logit 改动分别为满方向 7.81、对角 3.95。这一对照比较相同实存预算下的两种完整拟合结果，对同幅度的方向效应仍缺少单独测量。现有证据支持保留原同态实体。

## 重载

[独立入口](../../../../../../../../scripts/eval_qwen05_wordstart_internal_mixing.py) 通过原生 Qwen 模型主体和原 tokenizer 加载物理目录，加装同一 BF16 读出。可从仓库根目录调用已冻结入口。

```bash
PYTHONPATH=.:src:scripts .venv/bin/python -m scripts.eval_qwen05_wordstart_internal_mixing probe --gpu 5
```

重载实测四组真实原文提示，原 tokenizer 序列、隐藏状态与集合外 BF16 logits 均与原实体逐位一致。普通贪心生成可继续使用动态 KV，输出形状为 `[1,1,151936]`。四组缓存与拼接全文重算的首选均一致，logit 最大绝对差为 0.0625。集合内总质量经过 BF16 舍入后的最大绝对 logsumexp 差为 0.025532。 [原生重载回执](native_probe.json)

重跑计分时将输出指到独立目录，以免新墙钟时间与已封存回执冲突。下例保留原协议和物理模型，写入新逐条分数。计分回执中的显存只用于说明物理路径，跨模型请求延时未单独作交错计时。

```bash
PYTHONPATH=.:src:scripts .venv/bin/python - <<'PY'
from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp

from scripts import eval_qwen05_wordstart_internal_mixing as trial

replay = Path(mkdtemp(prefix="qwen05-wordstart-internal-replay-"))
copyfile(trial.ROOT / "construction.json", replay / "construction.json")
trial.ROOT = replay
trial.torch.set_num_threads(6)
trial.run(5)
print(replay)
PY
```
