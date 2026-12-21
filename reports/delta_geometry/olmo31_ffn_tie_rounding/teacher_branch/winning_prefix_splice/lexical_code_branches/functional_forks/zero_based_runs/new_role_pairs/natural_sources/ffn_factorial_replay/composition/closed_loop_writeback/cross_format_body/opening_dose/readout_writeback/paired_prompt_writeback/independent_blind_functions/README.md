# 独立三格式纯函数盲验

冻结了 12 道未参与权重构造的纯函数题。签名补全以及完整函数的 A、B 两种闭合问法各产生 12 个请求，共用 74 条作者断言。闭合问法沿用原实验模板。每道参考程序都通过独立沙盒、签名评分器和完整程序评分器的实际断言检查。评测题号、词元和 Python 隔离运行入口已入协议摘要。编题阶段仅用过去的评测题面和名字排除重复，未读取拟合函数、动作或任何盲验输出。[冻结清单和形状](protocol.json)

签名补全预算 512 词元。两个闭合问法共用同一个固定物理 B8 形状和 1,024 词元预算。候选、父件和教师使用相同的输入词元和执行断言。运行器记录标准权重文件及配置摘要，并逐批验证结果。

~~~bash
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python scripts/eval_olmo31_paired_body_blind.py freeze
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/eval_olmo31_paired_body_blind.py run --role candidate --checkpoint /path/to/checkpoint
.venv/bin/python scripts/eval_olmo31_paired_body_blind.py report candidate
~~~
