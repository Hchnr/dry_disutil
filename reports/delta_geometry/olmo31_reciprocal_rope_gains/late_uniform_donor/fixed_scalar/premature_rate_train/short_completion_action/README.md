# 512 词元内的单次收束动作

从早先已用于构造的 `answer_boundary` 作者 GSM8K 训练队列冻结 13 个正确计算断点。4 道原生在 320 词元内正确 EOS，4 道在 321–511 词元正确 EOS，5 道正文算对后触及原 512 上限。另两道首个合格计算在第 499 与 512 词元，未满足余量门槛。用旧两套数学盲 128 的注册题面及正式 GSM8K、MATH-500、HumanEval 做排除，同次研究只读旧构造轨迹。[旧构造协议（公开摘要）](../../branch_transport/answer_boundary/protocol.public.json) · [新锁、精确提示引用与逐词元前缀（公开摘要）](protocol.public.json)

以固定融合原 BF16 B12 缓存和原 48 题队列重放，原答案历史逐词元相同才开放干预。在已核算正确、尚可续写的位置，只检查相对贪心差至多 2 logit 的原生前 12 位候选。终稿起笔限预锁的 `So`、`Therefore` 等，非终稿对照限预锁的 `Wait`、`But`、`Let` 等。配对最多相差 3 个排名和 0.75 logit。两个干预各替换一次该位置词元，数字和结束标记由模型随后自然生成。配对必须重现原前缀、贪心动作和三个相关 logits。采用原数学数值评分、严格终稿有理数和真实 EOS，至少 3 道原触顶病例同时赢过原生及非终稿对照才进入权重写回。[冻结规则（公开摘要）](protocol.public.json)

原生 48/48 条轨迹连同终止事件逐词元匹配归档，13 个断点均可重放。5 处有阈值内的非贪心终稿起笔，其中 2 处还能配平近排名非终稿对照。`So` 本身已是 8/13 处的贪心选择，包括后来触顶的 2 道。以 754 为例，`Therefore` 与贪心只差 0.180 logit；最接近的合格字面非终稿 `Wait` 的分数与它相差 1.309，超出冻结配对带。覆盖只允许 1 道原触顶病例进入实际干预。[原生词表排名、覆盖和隐藏状态凭据（公开摘要）](native.public.json)

| 作者训练题 | 原生 `Hmm` | 终稿起笔 `So` | 非终稿 `Wait` |
| --- | --- | --- | --- |
| 5676，已算出 375，第 406 词元后 | 512 触顶 | 512 触顶 | 512 触顶 |
| 3464，已算出 1,200，第 178 词元后 | 298 正确 EOS | 284 正确 EOS | 250 正确 EOS |

两道题的三条轨迹在干预前共享精确历史、贪心动作和三个候选 BF16 logits。5676 的 `So` 分支立即重述正确值，接着重新复核，卡在和两条对照相同的上限。3464 两种干预都缩短正确结束，近排名的 `Wait` 比 `So` 再短 34 词元。这组实测中，短起笔能够改变后续文本与长度，0 道通过预锁的严格挽回判据。13 个实际 LM head 的 BF16 输入已保留供核对，当前证据不足以支持写回。[三臂逐题记录（公开摘要）](interventions.public.json) · 原生 BF16 状态（本地文件 `reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/premature_rate_train/short_completion_action/states.safetensors`）

三臂各在同一原 48 题队列走一遍，单臂固定提示共 5,395 词元。其中原生臂送出 19,701 个续写词元，两干预只在上述两处作有意改动。新增外部数据、权重修改和反向次数均为零。

```bash
PYTHONPATH=src:scripts:. .venv/bin/python \
  -m scripts.audit_olmo31_short_completion_action run --gpu 0
```
