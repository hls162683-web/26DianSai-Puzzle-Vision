# 固定四片五次规划诊断记录

日期：2026-07-31

## 目标与完成时间

- 树莓派：`pi@10.206.116.221`
- 工程：`/home/pi/Desktop/Dian_sai/26DianSai`
- 备份、部署与启动验证：2026-07-31 18:17 +0800

为验证“同一摆放下固定四片初始解算是否变化”，增加五次规划的轻量数值诊断。它不
保存图片、不修改规划选择、不改串口协议，也不会触发额外的机构动作。

## 实际改动

1. 新增 `FixedPlanDiagnosticsStore`：
   - 每次成功冻结 `0x01` 后向 `logs/fixed_plan_diagnostics.jsonl` 追加一行 JSON；
   - 启动时可从日志恢复，内存和网页只显示最近 5 条；
   - 记录写入失败会被隔离，绝不使正式规划失败。
2. 每条记录包含：时间、所选帧号、A4 相机原点、A4 四角像素、四片的识别/模板
   对应、绝对 Pick/Place 点、实发 Pick/Place 向量、旋转角和模板拟合 RMS。
3. 监视页新增“最近五次 `0x01` 规划诊断”卡片：
   - 每轮展开四个模板的 Pick、Place、角度和 RMS；
   - 自动显示每模板五次之间 Pick X/Y、Place X/Y、角度、RMS 的极差；
   - 只记录/显示数值，不保存图像或视频。

## 覆盖、新建与备份

远端备份目录：

```text
.codex-backups/fixed-plan-diagnostics-20260731-181701/
```

覆盖的现有文件：

```text
piece_vision/runtime/application.py
piece_vision/runtime/runtime_controller.py
piece_vision/runtime/web_dashboard.py
tests/test_runtime_controller.py
tests/test_web_dashboard.py
```

新增文件：

```text
piece_vision/runtime/planning_diagnostics.py
tests/test_planning_diagnostics.py
docs/engineering-summaries/2026-07-31-fixed-plan-diagnostics.md
```

未上传或覆盖 `config/runtime_v1.json`。部署前后 SHA-256 均为：

```text
d86d1ed0b1c1fc6b1668cd158b675bb0d1fc436e14f56da630150dec85bb1ce5
```

修改时间保持 `2026-07-31 17:45:42.044452927 +0800`。

## 验证与运行状态

开发工作区相关回归：

```text
44 passed in 4.66s
/usr/bin/python3 -m compileall -q piece_vision main.py
git diff --check
```

最终全量回归按收集顺序分为 `250 + 301 + 75`，共 `626 passed`；拆分是为隔离
既有运行时真实图像测试的进程收尾干扰，三段均为 0 失败。

树莓派部署后相关回归：

```text
44 passed in 4.37s
/usr/bin/python3 -m compileall -q piece_vision main.py
```

重启 `diansai-vision.service` 后，PID `3593` 正常监听 `0.0.0.0:5000`。
`/api/status` 已含 `fixed_plan_diagnostics`，首页已含诊断卡片；因部署后未主动
发送 `0x01`，当前记录数为 0，现场的下一轮开始记录。

本次只重启树莓派侧服务来加载代码，未主动发送 `0x01` 或任何 STM32 控制包。

## 五次实测方法

1. 每次把四片放回同一初始位置，保持补偿值不变；
2. 发送一次 `0x01` 并完成该轮；重复共 5 次；
3. 打开 `http://10.206.116.221:5000/` 最下方诊断卡片；
4. 若某模板 Pick/Place/角度极差明显大于约 1 mm / 1°，优先查 A4 注册、轮廓和
   模板匹配；若极差很小但实际落点仍不同，优先查机械回差、吸取位置或执行阶段。

原始数值日志保留在：

```text
logs/fixed_plan_diagnostics.jsonl
```
