# 2026-07-30 正式规划冻结与运动实时监视工程总结

## 本轮目标

正式 UART 任务只在收到模式命令时求解一次。求解完成后，网页应一直显示
该触发时刻的识别结果、拼图结果和实际下发矢量；小车运动期间只显示实时相机
画面并更新当前执行步骤，不允许重新识别或重新规划。

## 最终行为

### 正式 UART 任务

STM32 发送 `0x01` 或 `0x02` 后：

1. `RuntimeController` 复制当时的最新相机帧；
2. 规划器只运行一次；
3. 识别叠加图、拼图解析图和转换后的 `ControlMovePlan` 被复制进
   `OfficialTaskMonitor`；
4. 页面切换到 `source=uart`，显示这一份正式冻结结果；
5. 后续重复模式命令只重发 ACK，不会重新规划。

STM32 发送动作请求后：

- `0x11/0x21/0x31/0x41` 高亮对应片的“当前抓取”；
- `0x12/0x22/0x32/0x42` 高亮对应片的“当前放置”；
- 只更新阶段标记和最后命令；
- 冻结图像、Pick/Place 矢量和旋转角不变；
- 规划器调用次数不增加。

STM32 发送 `0x00` 后，正式任务的网页快照被清空。原有协议会话规则不变：
活动会话不会因为 `0x00` 被暗中取消；正常完成后的 `0x00` 会同时复位会话。

规划失败时不会显示内部异常原因，但如果算法已经生成识别叠加图，该触发时刻
的识别图仍会保留，便于直接判断算法当时看到了什么。

### 实时相机

网页新增：

```text
GET /stream/live.mjpg
```

该接口：

- 直接读取 `LatestFrameCamera.latest()`；
- 按 `web.publish_interval_s` 编码最新 JPEG；
- 不调用 `PlannerRouter.plan()`；
- 不修改正式任务快照；
- 与下方冻结的识别、拼图和矢量结果相互独立。

页面结构现在是：

1. 实时相机画面，用于观察小车实际运动；
2. 四个本地预览模式按钮，仍与 UART 隔离；
3. 触发时刻的识别结果（冻结）；
4. 触发时刻的拼图解析（冻结）；
5. Pick/Place/Theta 表格，并高亮 STM32 当前请求的执行行。

状态栏明确区分“正式 UART”和“本地预览”。正式 UART 任务存在时优先显示正式
结果；`0x00` 清除正式结果后才回到本地预览。

## 代码边界

新增：

```text
piece_vision/runtime/official_task_monitor.py
tests/test_official_task_monitor.py
```

主要修改：

```text
piece_vision/runtime/runtime_controller.py
piece_vision/runtime/web_dashboard.py
piece_vision/runtime/application.py
tests/test_runtime_controller.py
tests/test_web_dashboard.py
tests/test_live_runtime_application.py
```

`OfficialTaskMonitor` 是线程安全的只读发布边界。图像发布和读取均复制 NumPy
数组；控制计划由冻结 dataclass 组成。网页没有获得规划器引用，因此运动直播
和状态轮询不可能触发求解。

## 协议与算法未变

- 仍只使用 `docs/2026-puzzle-vision-mcu-contract.md` 的 V2 协议；
- 未引用 `My_DianSai` 的旧 4/18 字节协议；
- 未修改任何 UART 帧格式或校验逻辑；
- 未修改黑色 A4 黄线左侧 ROI；
- 未修改相机标定 YAML；
- 未修改 `magnet_home_yellow_mm`；
- 未实现 `0x03` 扑克牌算法。

## 验证证据

本地：

```text
537 passed in 28.73s
```

树莓派：

```text
537 passed in 26.79s
```

另外通过：

```text
python3 -m py_compile ...
git diff --check
```

树莓派真实服务验证：

- 主程序 PID：`2118`（瞬时状态，下次必须重新检查）；
- `/api/status` 返回新版正式/预览字段；
- 页面包含“实时相机”“不重新求解”“触发时刻的识别结果”；
- MJPEG 首帧包含 multipart 边界和 JPEG `FF D8` 帧头；
- 3 秒样本得到 83 个完整 JPEG 帧，约 `27.7 fps`；
- 主程序和全量测试同时运行后仍正常；
- 页面最终恢复为本地 `0x00 idle`。

本轮现场手动触发一次网页本地 `0x02`，得到识别图，但当前摆放场景没有有效
拼图解，因此状态为 `not_ready`、解析图为空。此前可解现场画面的 `0x01/0x02`
成功证据仍在上一份总结中。本次结果只说明当前输入不可解，不是实时监视链路
故障。

## 当前运行方式

树莓派目录：

```text
/home/pi/Desktop/Dian_sai/26DianSai
```

启动命令：

```bash
cd /home/pi/Desktop/Dian_sai/26DianSai
python3 main.py --camera --config config/runtime_v1.json
```

监视页：

```text
http://10.206.116.221:5000
```

## 下一轮建议

下一项应直接做 STM32 首轮真实串口联调：

1. 摆出确定可解的 `0x01` 或 `0x02` 场景；
2. STM32 发送模式命令并等待 READY；
3. 在网页确认正式冻结图和四片矢量；
4. 依次发送 PICK/PLACE 请求；
5. 同时比较高亮行、实时相机中的实际运动和冻结矢量；
6. 完成后发送 `0x00`；
7. 记录方向、行程和旋转误差，随后再补
   `magnet_home_yellow_mm`，不要在本轮提前猜补偿。

仍未完成：

- STM32 真实完整命令序列验收；
- 机械方向、行程、旋转和回中补偿；
- `0x03` 扑克牌算法；
- 长时间运行与断连恢复压力测试。
