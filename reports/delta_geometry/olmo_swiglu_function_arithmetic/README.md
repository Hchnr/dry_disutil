# 在原 SwiGLU 结构中合并两个教师的非线性函数

以 Code 3.1 为锚，把 Math 3.1 相对共同基础模型的变化加到后 16 层 FFN。既有同剂量模块二阶矩对照中，按任务划分虽然能降低代码激活扰动，却未保住实际程序执行。此次用源权重直接分析上投影、门控和下投影共同改变时的非线性响应，不用真实题目选择参数。[域二阶矩的实际反例](../olmo_math_code_domain_covariance/README.md) · [只改下投影的供体差量](../olmo31_sequence_weight_balance/README.md#补齐仅-math-权重差对照) · [CoMerge](https://arxiv.org/abs/2609.02273) · [新版 TF-OPD](../tf_opd_code31_reference/README.md)

## 权重闭式映射与物理对照

冻结 Math 供体系数 $\alpha=0.625$。对每个模型和每条同编号 FFN 通道，记门控乘积为 $z(x)=\operatorname{SiLU}(g^\top x)(u^\top x)$，原通道输出贡献为 $d z(x)$。定向实体和控制在 gate、up 两块使用逐值相同的实际 BF16 结果，来自 Code 权重加 $\alpha$ 倍 Math−Base。相同门控的实际增量记为 $z_e$ 的变化。定向下投影用一个列向量逼近下式的整个通道响应。

$$
t(x)= d_C z_C(x)+\alpha\bigl(d_M z_M(x)-d_B z_B(x)\bigr),
\qquad
d_e=\frac{\mathbb E[z_e(x)t(x)]}{\mathbb E[z_e(x)^2]}.
$$

构造采用同一个零均值、单位坐标方差的高斯输入先验。条件在两枚门控投影上后，上投影乘积的期望由原权重负责。每对门控做 12×12 Gauss–Hermite 积分，构造使用零输入文本、零模型前向和零反向。该目标逐通道计算，每个模型推理仍将所有通道相加。因而实际整块误差、后续归一化与任务效果分别复核。[闭式求解、积分与检查点入口](../../../scripts/olmo_swiglu_function_arithmetic.py)

普通加法控制沿原 gate、up 和 Math−Base 的 down 向量写入。在每层 down 上，匹配定向实体落盘 BF16 后的实际位移平方和。如目标落在连续调剂产生的两个离散能量之间，使用冻结随机顺序在相邻端点的跃迁坐标中选取部分上端点。相同 gate/up 和逐层匹配 down 剂量使比较能检验函数映射本身。两模型的预算皆为 **7,298,011,136 参数**。[冻结规则（公开摘要）](plan.public.json)

## 实际写回

两档实际总平方位移为 **3.938065221、3.938065265**。其中 gate 的 **1.307051** 和 up 的 **1.301267** 逐张共享同一张 BF16 权重，定向和控制的 down 剂量分别为 **1.329747566、1.329747610**。控制共选取 **43,651** 个离散跃迁坐标以对齐实际剂量。两份 down 实体彼此的平方差 **0.0025373**，约占它们各自 down 相对 Code 位移的 **0.191%**。积分推导在包含一般和同一门控条件的固定数值例子，用 60 万次独立高斯抽样复核，两个累计期望的绝对差均小于 0.00060。[逐层实际剂量和解析作用](fit.json)

## 独立复核与盲测

完整权重构造以后，用另已存在的正确数学及实际执行通过程序各 8 条，读取原 Code 每层相同输入，在真实 BF16 上比较目标残差与两个融合候选的整块输出。这些输入用于机制验证，构造只读取三个源检查点。另固定 24 道未用的 MATH-500 显式数值数学题，以及 16 道未用的原生程序题双格式，共 56 输入。公式、幅度和所有模型在新题评分前锁定。分层 RoPE、原生 BF16 贪心、数学最长 1,536、代码最长 384。综合得分对数学与代码两域等权，代码两个格式按同题联合重采样。[全部分割（公开摘要）](plan.public.json) · [官方 MATH-500](https://github.com/openai/prm800k/blob/7ecc794703b2877f63226f2477a49b34f9b25163/prm800k/math_splits/test.jsonl)

独立真实激活复核读取数学 **5,439**、代码 **932** 个输入词元，另有每域 128 个固定取样位置。将每层 FFN 输出按 Code 该层的同一 RMS 分别归一化，再对定向和控制计算整块输出与目标的差。表中按层先累加平方能量，再除以目标相对 Code 的平方能量。

| 独立响应误差 | 非线性定向 | 同位移加法 |
| --- | ---: | ---: |
| 数学，FFN 后置 RMS 前 | 0.185686 | 0.185749 |
| 数学，后置 RMS 后 | 0.292324 | 0.292272 |
| 代码，FFN 后置 RMS 前 | 0.221157 | 0.221163 |
| 代码，后置 RMS 后 | 0.395750 | 0.395678 |

在单通道高斯先验里，16 层逐列期望误差都下降。实际状态、完整通道叠加和后置 RMS 后，两档响应误差实际上重合。这个证据测得的是预锁的非线性折叠和等剂量普通加法之间的差异。[逐层真实函数回放](independent_function_audit.json)

| 独立盲测 | Code 3.1 | Math 3.1 | 非线性定向 | 等位移普通加法 |
| --- | ---: | ---: | ---: | ---: |
| 数学原数字 / 24 | 14 | 10 | 11 | 14 |
| 数学显式正确且 EOS / 24 | 11 | 6 | 9 | **14** |
| 自然提示程序执行 / 16 | 4 | 4 | 4 | 4 |
| 给签名程序执行 / 16 | 6 | **7** | 6 | 5 |
| 严格数学与两格式代码综合 | 38.54% | 29.69% | 34.38% | **43.23%** |

非线性定向综合相对重采样中较强教师为 **−4.17 个百分点**，配对 95% 区间 **[−16.15, +7.29]**。相对同剂量普通加法为 **−8.85 [−17.71, −0.52]**。两份学生严格数学上的差是 **−20.83 [−37.50, −4.17]**，定向零胜五负。五道中四道从原加法的正确 EOS 变成定向错误触顶，一道保留数字和 EOS 但未通过显式答案规则。两档差异的另一侧是，定向比普通加法多执行通过一道给签名程序。四个模型的自然提示程序通过集合逐题一致。[全部冻结配对结果](scores.json)

普通加法相对 Code 的严格数学为 **+12.50 [−4.17, +29.17]**，四胜一负。两格式代码为 **−3.13 [−12.50, +6.25]**，严格综合为 **+4.69 [−5.21, +15.10]**。普通加法的小样本点估计更好，配对区间跨零。非线性定向未达到预登记的晋级门槛。Code 轨迹（本地文件 `results/ifeval_fusion/olmo_swiglu_function_arithmetic/blind_code31.json`） · 同剂量加法轨迹（本地文件 `results/ifeval_fusion/olmo_swiglu_function_arithmetic/blind_control.json`） · 非线性定向轨迹（本地文件 `results/ifeval_fusion/olmo_swiglu_function_arithmetic/blind_repair.json`）

独立盲测四臂分别用 **4,410 个提示词元**，发出 **33,522、34,882、33,150、31,985 个词元**，共 224 条续写。所有输出均未使用两教师分词器中显示名不同的保留词元。构造与这批新题隔离，真实激活审计的 6,371 个输入位置另计。[冻结提示和源身份（公开摘要）](plan.public.json) · Math 轨迹（本地文件 `results/ifeval_fusion/olmo_swiglu_function_arithmetic/blind_math31.json`）

## 复跑

~~~bash
export PYTHONPATH=src:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/olmo_swiglu_function_arithmetic.py freeze
flock -n /tmp/dry_disutil_20261218/cuda5.lease zsh -c '
 .venv/bin/python scripts/olmo_swiglu_function_arithmetic.py fit &&
 .venv/bin/python scripts/olmo_swiglu_function_arithmetic.py export &&
 .venv/bin/python scripts/olmo_swiglu_function_arithmetic.py audit &&
 for role in code31 math31 repair control; do
   .venv/bin/python scripts/olmo_swiglu_function_arithmetic.py blind --role "$role" || exit $?
 done'
.venv/bin/python scripts/olmo_swiglu_function_arithmetic.py score
~~~
