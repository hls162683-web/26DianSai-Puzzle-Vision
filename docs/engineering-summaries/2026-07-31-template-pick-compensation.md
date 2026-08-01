# 固定模板 Pick/Place 独立补偿

日期：2026-07-31

## 目标与完成时间

- 树莓派：`pi@10.206.116.221`
- 工程：`/home/pi/Desktop/Dian_sai/26DianSai`
- 远端备份：2026-07-31 16:43 +0800
- 部署、测试和启动验证：2026-07-31 16:44--16:45 +0800

将已有的四片模板补偿面板改为方案 A：每个模板可分别配置 Pick X/Y、Place
X/Y 和角度。保存继续线程安全、立即持久化，无需重启；补偿仅在下一次 `0x01`
固定四片规划时冻结生效。

## 实际改动与语义

1. `FixedTemplatePoseCorrection` 增加兼容旧配置的
   `pick_translation_xy_mm` 字段；缺省值为 `[0.0, 0.0]`。
2. 固定四片规划把 Pick X/Y 加到该模板的抓取点，仅改变对应的 Pick 位移；它
   不会改动 Place 目标或角度。
3. 原有 `translation_xy_mm` 保持为 Place X/Y 补偿：它只改变该模板的放置目标。
4. 角度仍随 Pick 指令发送，保持原有旋转/放置计算行为。
5. 原有一个简单表格改为五个数值列，不新增独立网页：

```text
Pick X/Y  -> 0x11 / 0x21 / 0x31 / 0x41
Place X/Y -> 0x12 / 0x22 / 0x32 / 0x42
theta     -> 随对应 Pick 指令发送
```

X 正向右、负向左；Y 正向下、负向上。Pick/Place 平移范围均为 `[-20, 20] mm`，
角度范围为 `[-15, 15]°`。保存后的 JSON 和审计记录均包含五项补偿。

## 覆盖、新建与备份

远端部署前备份目录：

```text
.codex-backups/template-pick-compensation-20260731-164300/
```

覆盖的现有源文件：

```text
piece_vision/metric_types.py
piece_vision/runtime/runtime_config.py
piece_vision/fixed_puzzle_solver.py
piece_vision/runtime/runtime_tuning.py
piece_vision/runtime/web_dashboard.py
tests/test_metric_types.py
tests/test_runtime_config.py
tests/test_fixed_puzzle_solver.py
tests/test_runtime_tuning.py
tests/test_web_dashboard.py
```

新建并同步的设计资料：

```text
docs/superpowers/specs/2026-07-31-template-pick-compensation-design.md
docs/superpowers/plans/2026-07-31-template-pick-compensation.md
docs/engineering-summaries/2026-07-31-template-pick-compensation.md
```

未上传、未覆盖 `config/runtime_v1.json`。部署前后 SHA-256 均为：

```text
1032cceda5b774d812bf8e8c4eabb446eef095bf2141360f240adfd065457b89
```

修改时间也保持 `2026-07-31 16:08:18.913660084 +0800`。现场已有 Place/角度值
完整保留：模板 1 为 `[0,0], 0°`；模板 2 为 `[-1,2.5], -0.5°`；模板 3 为
`[-4,0], -1°`；模板 4 为 `[-4,0], -3°`。新 Pick 值由兼容读取默认为各
`[0,0]`，未写回配置。

## 验证证据与硬件状态

开发工作区全量验证：

```text
623 passed（按收集顺序分为 250 + 301 + 6 + 66 项）
/usr/bin/python3 -m compileall -q piece_vision main.py
git diff --check
```

其中运行时真实图像测试与其后的测试在同一 pytest 进程中有既有的会话收尾干扰，
因此最终验证按同一收集顺序拆分执行；四段均为 `0` 失败，覆盖的测试总数仍为 623。

树莓派部署后相关验证：

```text
130 passed in 1.04s
/usr/bin/python3 -m compileall -q piece_vision main.py
```

最终进程 PID 为 `6193`，监听 `0.0.0.0:5000`；`GET /api/template-corrections`
返回四个 Pick 默认 `[0.0,0.0]` 和原有 Place/角度值。首页包含 Pick/Place
分列和对应 `0x11/21/31/41`、`0x12/22/32/42` 说明。

启动日志：

```text
logs/runtime_20260731_1645_pick_tuning.log
```

部署前程序本来未运行，故未停止任何任务。此次未调用保存接口、未发送 `0x01`，
也未向 STM32 发送任何控制包或驱动机构；树莓派现已运行，现场可安全地在页面
调参后按下一次 `0x01` 验证。

## 使用方法与限制

打开 `http://10.206.116.221:5000/`，在“固定四片模板补偿”表格中分别填写 Pick
和 Place 的 X/Y 以及角度，点击保存。保存会更新 `runtime_v1.json` 和审计日志，
但已冻结或正在执行的任务不变。

方案 A 是直接独立叠加：Pick X/Y 不会随抓取姿态旋转，Place X/Y 也不会反向影响
Pick。因此它适合现场按 0.5--1 mm 小步校准；若以后需要“夹具坐标系补偿”，需
另行设计旋转耦合方案。
