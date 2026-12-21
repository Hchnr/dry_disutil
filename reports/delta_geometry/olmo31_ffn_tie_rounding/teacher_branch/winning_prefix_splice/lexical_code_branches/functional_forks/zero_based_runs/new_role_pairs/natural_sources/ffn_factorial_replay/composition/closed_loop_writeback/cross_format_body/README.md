# 同一程序换入口后，框架和代码内容分别能传多少

在上轮的九道开发函数上，保留断言，将签名补全换成完整围栏程序请求。先复制题面已经含有的函数定义和说明，再按相同长度复制签名任务在首次分岔前的历史，以及首次分岔后的八个词元。Code3.1 与 Math3.1 的八词元对照使用同一段公共历史。任何先给出的部分都不能单独通过断言，余下的程序由原生模型自由生成。[冻结协议](protocol.json) · [逐题干预结果](result.json)

| 接收模型 | 原生完整请求 | 只给函数框架 | 框架和公共历史 | 再给 Code3.1 八词元 | 再给 Math3.1 八词元 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Math3.1 | 3/9 | 6/9 | 5/9 | 6/9 | 1/9 |
| Code3.1 | 0/9 | 5/9 | 6/9 | 6/9 | 1/9 |

Code3.1 原生的九段完整程序请求都在 1,024 词元处截停，输出均无完整围栏。先给题面已有的函数框架可恢复五个可执行程序。额外使用 Code3.1 内容词元的臂没有发现同时优于自然请求、公共历史和同剂量 Math3.1 对照的救回题，未进入内容写回门。

## 仅干预第一个格式词元

九道同题原生 Math3.1 都以三个相同的 Python 围栏词元开场。在 Code3.1 上只替换第一个围栏词元，执行通过 **4/9**。供给三个围栏词元也为 **4/9**。分别重放它自己的一个或三个词元均为 **0/9**，完整轨迹与原生记录逐词一致。两种围栏剂量中都只有一道同时自然结束。干预未包含签名、参数或程序体。[预锁剂量](opening_dose/protocol.json) · [执行和自然结束](opening_dose/result.json)

## 单行物理写回

用 Code3.1 冻结权重，闭式求解一条输出行的分差约束。拟合九个完整请求的首词，同时保护同九题的签名入口和八道开发数学的两种入口。用既有 1,536 个无标签词元投影输入方向。写回与反向都维持 **7,298,011,136** 参数；除目标输出行外其余 **354** 张张量逐位相同。写回幅度是该输出行 Frobenius 范数的 **4.3434%**，改变 **3,926** 个实存 BF16 坐标。反向更新的余弦 **−0.99993**。

开发原生自由生成有 **8/9** 道首词变成预期的围栏，**3/9** 执行通过并自然结束。36 个签名位置、63 个数学位置的预测与完整 Code3.1 一致。构造门在写盘前检查，留出用冷加载实物复评。[构造、原生开发结果](opening_dose/readout_writeback/construction.json) · [唯一输出行的独立实物审计](opening_dose/readout_writeback/physical_audit.json)

## 新编函数

八个函数来自四个新编函数族，冻结前执行核对 40 条断言。构造和准入不使用这批问题。四臂都在完整程序入口 **0/8**，也都没有把围栏作为首词。写回、反向和完整 Code3.1 在签名补全都通过 **4/8**，通过题号相同；Math3.1 为 **0/8**。[作者题协议](new_confirmation/protocol.json) · [四臂配对和逐题判分](opening_dose/readout_writeback/confirmation/authored_summary.json)

同一批完整程序在实体评分后另做因果复验。直接交接一个无内容围栏词元，完整 Code3.1 由 **0/8 到 4/8**，Math3.1 由 **0/8 到 3/8**。交接三个围栏词元的通过数相同。物理写回使八个提示的目标词元分差中位上移 **0.922 logit**，但从原来 **−4.609** 到 **−3.641**，没有跨过首选门槛。开发与官方完整请求的分差中位分别上移 **2.563**、**2.625 logit**。写回只改输出矩阵，在固定输入上从原生图核对了相同的 BF16 隐藏态。[新题的程序执行](opening_dose/readout_writeback/confirmation/authored_opening_oracle/protocol.json) · [各入口逐题首词分差](opening_dose/readout_writeback/confirmation/margin_diagnostic/result.json)

## 已使用官方题池的排重留出

按基础题号排除构造来源及保护题，沿用上一轮封存的 32 道数学、36 道程序，每题两种入口。两位完整教师使用同输入、分词器、图形状和预算下已有原生收据，两个写回版本重新运行。程序按执行评分，数学要求正确值和自然结束。

| 同参实物 | 数学标准提示 /32 | 数学改写 /32 | 代码签名补全 /36 | 代码完整请求 /36 | 两域等权 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 完整 Code3.1 | 27 | 11 | 13 | 3 | 40.80% |
| 单行写回 | 27 | 11 | 13 | 16 | 49.83% |
| 等剂量反向 | 27 | 11 | 13 | 3 | 40.80% |
| 完整 Math3.1 | 28 | 25 | 14 | 18 | 63.63% |

完整程序相对 Code3.1 **14 得 1 失**，14 道新增通过均以目标围栏词元起步。满足执行和自然结束的程序从 **2/36 到 10/36**。两种数学和签名补全的通过题号全部保持。两域等权相对 Code3.1 提升 **9.03［+4.86，+13.19］个百分点**，相对每轮重采样重选的最强完整教师为 **−13.80［−20.49，−7.03］个百分点**。[官方逐题对照与 30,000 次配对重采样](opening_dose/readout_writeback/confirmation/official_summary.json)

## 复跑

从仓库根目录启用项目虚拟环境，设置 `PYTHONPATH=src:scripts:.`、`HF_HUB_OFFLINE=1` 和 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。

- `scripts/audit_olmo31_cross_format_body.py` 先执行 `freeze`，再执行 `anchor`、`code31` 和 `report`。
- `scripts/audit_olmo31_format_opening_dose.py run` 复现纯格式剂量，`scripts/fit_olmo31_opening_readout.py construct` 导出同参实物及反向对照。
- `scripts/olmo31_cross_format_confirmation_cases.py` 核对并冻结独立作者题。用 `scripts/eval_olmo31_opening_readout.py` 对四臂运行 `--panel authored`，对两个新实体运行 `--panel official`。用 `scripts/report_olmo31_opening_readout.py` 分别对 `authored`、`official` 重算配对。
- `scripts/audit_olmo31_authored_opening.py` 在作者评测完成后做纯围栏干预，`scripts/audit_olmo31_opening_margin.py` 检查各入口在固定输入上的分差。
