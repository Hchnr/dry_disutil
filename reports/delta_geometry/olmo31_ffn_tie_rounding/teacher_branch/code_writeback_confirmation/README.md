# 同参数代码写回的独立确认题册

在生成任何确认题输出前锁定 **46 道独立题和 60 个生成请求**。从头编写 32 道整数算术题和 14 道普通 Python 函数题。函数题覆盖顺序遍历、运行状态、区间边界、字典归并和查找，每题有 7 条断言，共 98 条。每题分别用函数签名和 docstring，以及独立改写的 docstring 加续写提示，要求补全同一函数体。两种格式使用同一组断言，参考实现逐个通过了两种格式的原生续写裁判。[冻结题册和复现哈希](protocol.json)

查重使用历史清单中的题号、归一化题面、输入词元和已有函数名，也检查了本次权重写回的角色分岔开发题。题册构造和筛选没有读取旧模型得分。算术题采用固定显式答案格式，要求数值正确并自然结束，同时记录备用数字判分。程序题将给定 Python 前缀与生成后缀拼接后执行隔离断言。两个格式使用相同续写分隔符、固定 B8 的 BF16 贪心解码形状和 512 词元预算。算术预算为 2,048 个词元。[协议](protocol.json)

启动审计发现首版解码构造未启用逐层旋转位置编码。四个进程在写出任何评分批次之前终止。修正初始化后重新运行，题册文件哈希与初次封存完全一致。

程序主分按底层函数对两种提示等权。综合分对算术和程序等权，配对重采样按底层题目抽样，两种代码提示共享抽样索引。与较强完整教师比较时，每次重采样重新选择较强一方。逐格式通过数、自然结束数和成对得失另计，便于定位同参写回来自哪种提示以及是否牺牲算术。

## 实测结果

四个原生 BF16 实体均有 7,298,011,136 个参数，共完成 240 个实际生成请求。

| 实体 | 算术严格 / 32 | 算术备用数字 / 32 | 签名续写 / 14 | 改写续写 / 14 | 两种都过 / 14 | 两域等权 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 完整 Math3.1 | 21 | 25 | 10 | 6 | 5 | 61.38% |
| 完整 Code3.1 | 19 | 19 | 10 | 5 | 5 | 56.47% |
| 教师方向写回 | 22 | 25 | 10 | 6 | 5 | 62.95% |
| 同剂量反向 | 19 | 23 | 10 | 6 | 5 | 58.26% |

教师方向写回比完整 Math3.1 高 **1.56 个百分点**，配对 95% 重采样区间为 **［0，4.69］**，比同剂量反向高 **4.69 个百分点［0，9.38］**，比每次重采样中较强的完整教师高 **1.56 个百分点［−2.01，4.69］**。三项区间均含零。[四臂配对结果](results.json) · [教师方向实物](candidate_model.json) · [同剂量反向实物](reverse_model.json)

两种程序提示的 28 个请求中，教师方向、Math3.1 和同剂量反向逐题通过状态完全一致。教师方向相对 Math3.1 的 14 条签名续写都逐词元复现，14 条改写续写中有 11 条逐词元复现，其余三条的断言结果相同。相对 Math3.1，32 道题的备用数字判定逐题一致。唯一严格净增来自一道余量计算题，两者都算对了数字，教师方向在预算内自然结束，原模型用尽预算。可观察到的净增来自这次算术收束，程序泛化收益为零。[逐词元和模型收据复核](paired_native_audit.json)

## 复跑

每个待比较的标准物理 checkpoint 使用一个固定角色名。评估器保存物理文件哈希和逐批结果，重启后验证并复用已完成批次。

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/eval_olmo31_code_writeback_confirmation.py freeze
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/eval_olmo31_code_writeback_confirmation.py run --role math31
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/eval_olmo31_code_writeback_confirmation.py run --role code
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/eval_olmo31_code_writeback_confirmation.py run --role candidate --checkpoint /path/to/checkpoint
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/eval_olmo31_code_writeback_confirmation.py run --role reverse --checkpoint /path/to/reverse
.venv/bin/python scripts/eval_olmo31_code_writeback_confirmation.py score math31 code candidate reverse
~~~
