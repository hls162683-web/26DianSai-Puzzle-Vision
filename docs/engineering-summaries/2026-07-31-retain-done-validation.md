# 完成后保留落点验证上下文工程总结

日期：2026-07-31

## 问题与根因

STM32 在最后一次放置后发送 `0x00`。旧实现的
`RuntimeController._handle_idle()` 无条件清空页面监视器，并在 `DONE` 时删除冻结的
绝对计划、A4 标定和原始轮廓；因此页面即使显示了“实际落点验证”区域，也无法对刚
完成的拼装进行验证。

## 修复后的状态行为

| 会话阶段 | 收到 `0x00` 后的控制器 | 页面/验证上下文 |
| --- | --- | --- |
| `DONE` | 重置为 `IDLE`，可立即接受下一任务 | 保留为上一轮 `DONE`，可点击落点验证 |
| `FAILED` | 重置为 `IDLE` | 清除失败记录，允许重试 |
| `PLANNING`/`READY`/`EXECUTING` | 不取消真实会话 | 保留原有“清空监视显示”行为 |
| 已保留完成验证的 `IDLE` | 幂等，不再次清除 | 继续保留 |

下一次 `0x01/0x02` 真正开始时，才原子地清除旧的完成记录和验证上下文。

`verify_landing()` 允许在这个“已释放给 STM32、但保留完成上下文”的 `IDLE` 中运行；
它仍然只检测右半区、沿用首帧 H，且不会重新求解或发送 UART 数据。

## 验证证据

```text
590 passed in 28.85s
/usr/bin/python3 -m compileall -q piece_vision main.py
git diff --check
```

树莓派部署后：

```text
35 passed in 1.40s
magnet_home_yellow_mm = (12.0, 80.0)
```

新增/修改测试覆盖：完成后 `0x00` 保留监视内容、重复 `0x00` 幂等、`0x00` 后验证仍
能启动、下一模式清空旧数据以及失败任务仍按原逻辑清除。

## 树莓派运行配置

- 工程：`/home/pi/Desktop/Dian_sai/26DianSai`
- 磁铁固定偏移：`magnet_home_yellow_mm: [12.0, 80.0]`
- X 正方向为相机/A4 向右。
- 当前程序：PID `2021`，`/api/status` 为 `idle`。
- 部署前备份：`.codex-backups/retain-done-validation-20260731/`。
