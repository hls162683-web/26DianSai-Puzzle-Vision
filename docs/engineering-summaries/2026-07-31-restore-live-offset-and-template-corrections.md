# 恢复 B5 机械偏置并确认模板补偿

日期：2026-07-31

## 修改时间与目标

- 配置修改时间：2026-07-31 14:35:43 +0800
- 主程序重新启动时间：2026-07-31 14:36:19 +0800
- 树莓派：`pi@10.206.116.221`
- 工程：`/home/pi/Desktop/Dian_sai/26DianSai`

本次修复网页和 UART 中 Pick/Place Y 方向异常的问题，同时确认现有模板级
`2 mm / 2°` 补偿没有丢失或被重复应用。

## 实际修改

只修改了 `config/runtime_v1.json` 的一个字段：

```text
control_frame.magnet_home_yellow_mm
[0.0, 0.0] -> [12.0, 80.0]
```

该值是相机光轴落点到磁铁中心的固定机械偏置。运动公式继续保持：

```text
send_x = target_x - 148.5 - Pcamera_x - magnet_offset_x
send_y = target_y         - Pcamera_y - magnet_offset_y
```

没有修改坐标变换、模板匹配、抓取点、UART 协议、检测器或求解器代码。

## 模板补偿状态

以下现有配置未被本次修改，只做了加载校验：

```text
template 1: translation [ 0.0,  0.0] mm, theta  0.0°
template 2: translation [-2.0, -2.0] mm, theta  0.0°
template 3: translation [-2.0,  0.0] mm, theta  0.0°
template 4: translation [ 0.0,  0.0] mm, theta -2.0°
```

没有在现有值上再叠加一次补偿。

## 覆盖与备份

修改前文件已完整备份到：

```text
.codex-backups/restore-live-offset-20260731-143450/config/runtime_v1.json
```

备份 SHA-256：

```text
763a1295dc7c9a0303cd6a4867217969e79d24c06a5fb1b284e40b341dc1b27f
```

修改前后逐行对比只有 `magnet_home_yellow_mm` 一行变化。没有覆盖其他运行配置。

## 验证证据

配置加载断言确认：

```text
magnet_home_yellow_mm = (12.0, 80.0)
template_pose_corrections =
((1, (0.0, 0.0), 0.0),
 (2, (-2.0, -2.0), 0.0),
 (3, (-2.0, 0.0), 0.0),
 (4, (0.0, 0.0), -2.0))
```

定向测试：

```text
/usr/bin/python3 -m pytest -q \
  tests/test_board_frame.py \
  tests/test_runtime_config.py \
  tests/test_fixed_puzzle_solver.py

63 passed in 0.30s
```

## 运行状态

启动命令：

```text
/usr/bin/python3 main.py --camera --config config/runtime_v1.json
```

启动结果：

```text
PID: 3438
监听: 0.0.0.0:5000
API phase: idle
API source: preview
```

本次独立运行日志：

```text
logs/runtime_20260731_1437_offset_restored.log
```

## 尚未执行的硬件验证

本次未主动向 STM32 发送任务，也未驱动机构运动。下一次由 STM32 触发 `0x01`
后，应先在网页确认 Pick Y 和 Place Y 已恢复为减去 80 mm 偏置后的负值，再允许
机构完整执行。
