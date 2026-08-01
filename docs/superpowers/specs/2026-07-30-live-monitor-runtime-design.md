# 2026 E 题视觉主程序与算法监视页设计

## 目标

补齐 `main.py --camera` 的真实运行链路，使 Raspberry Pi 5 能同时运行：

- `/dev/video0` 最新帧相机服务；
- `/dev/ttyAMA10` V2 UART 从机协议；
- 仅用于观察算法效果的 Flask 监视页。

本轮不实现扑克牌求解器，不由网页控制 STM32，也不标定机械补偿。
`magnet_home_yellow_mm` 暂时保留配置值 `[0.0, 0.0]`。

## 协议边界

UART 严格遵循 `docs/2026-puzzle-vision-mcu-contract.md`：

- STM32 是正式任务主机；
- 树莓派只接收 STM32 的 `0x00/0x01/0x02/0x03` 和分片请求；
- 网页操作不发送 UART 帧，也不进入或推进 `PuzzleSession`；
- UART 规划和网页预览复用同一算法实现与标定参数；
- 模式 `0x03` 明确返回 `mode_not_implemented`，不发送 READY。

## 进程结构

`main.py --camera --config config/runtime_v1.json` 组合以下组件：

1. `LatestFrameCamera`
   - 持续读取 640×480 MJPEG V4L2 画面；
   - 向 UART 规划和网页预览提供复制后的最新帧。
2. `RuntimeController`
   - 接收正式 UART 命令；
   - 一次抓图、规划、缓存运动矢量；
   - 按 V2 会话顺序返回 ACK、READY、PICK 和 PLACE。
3. `SerialTransport`
   - 连接 `/dev/ttyAMA10`、115200、8N1；
   - 断线自动重连；
   - 只把合法命令交给 `RuntimeController`。
4. `PreviewController`
   - 保存网页选择的预览模式和最近一次预览结果；
   - `0x01/0x02/0x03` 复制最新帧并在后台执行一次规划；
   - `0x00` 清空网页预览；
   - 不调用 `RuntimeController.handle_command`，因此不产生 UART 响应。
5. `WebDashboard`
   - 提供 HTML 页面、状态 JSON、分析命令和 JPEG 图像接口；
   - 使用可停止的 WSGI 服务线程，保证 `Ctrl+C` 能有序退出。

UART 规划和网页规划通过一个共享规划互斥锁串行执行，避免两个计算密集型
求解任务同时占用 Raspberry Pi CPU。两者的会话状态和输出缓存保持独立。

## 页面

页面监听配置中的 `0.0.0.0:5000`，局域网访问地址为
`http://10.206.116.221:5000`。

页面顶部提供四个本地预览按钮：

- `0x00 空闲`：清空预览结果；
- `0x01 固定四片`：立即分析最新帧；
- `0x02 随机白片`：立即分析最新帧；
- `0x03 扑克牌`：运行模式路由并显示“该模式暂未实现”。

页面主体包含：

- 识别结果图：冻结的相机画面，叠加轮廓、顶点、编号、质心和抓取点；
- 拼图解析图：A4 毫米画布上的当前位置、目标拼合位置、抓取点、放置点和旋转；
- 运动计划表：执行槽、`pick dx/dy`、`place dx/dy`、`theta`。

页面只显示 `空闲/分析中/成功/未实现/未就绪` 等简洁状态，不展示最近 UART
帧、异常堆栈或内部失败原因。

## 规划输出

扩展 `PlanningResult`，在保持现有调用兼容的前提下携带：

- `annotated_frame`：识别叠加图；
- `solution_frame`：固定拼图或几何拼图的 A4 毫米结果图。

`PlannerRouter` 在一次检测和求解中生成两张图，避免网页重复执行检测或求解。
网页表格使用 `MotionVectorTransform` 生成的 `ControlMovePlan`，因此显示值与
正式 UART PICK/PLACE 响应使用完全相同的坐标语义和舍入前数据。

## 标定和配置

树莓派已经生成：

- `calibration/configs/camera_intrinsics.yaml`；
- `calibration/configs/a4_plane_mapping.yaml`。

默认配置的 `plane_mapping_path` 修改为实际文件
`../calibration/configs/a4_plane_mapping.yaml`。

启动时加载并验证两份标定。若标定不可用，相机监视仍可启动，但规划按钮只显示
“标定未就绪”，且 UART 不发送 READY 或运动数据。串口未连接不影响网页预览。

## 错误处理与退出

- 相机无法启动：主程序打印简短错误并返回非零状态；
- 网页规划没有可用帧：页面显示“画面未就绪”；
- 规划失败：页面显示“未得到有效结果”，不暴露内部异常；
- 串口断线：后台自动重连，网页继续工作；
- `Ctrl+C`：依次停止网页、串口、控制器和相机；
- 任一后台规划线程在退出前被安全回收。

## 验证

新增自动化测试覆盖：

- 网页四个模式的本地切换；
- 网页模式不调用 UART 发送器；
- `0x00` 清空结果；
- 成功结果包含两张 JPEG 图和运动计划表数据；
- `0x03` 显示未实现且无伪造计划；
- 相机、串口、控制器和网页的生产组合与有序退出；
- 默认配置指向实际标定文件名；
- 现有 V2 协议、求解器和运行时测试全部继续通过。

完成本地测试后，在 `pi@10.206.116.221` 上检查依赖、标定加载、相机启动、
网页访问和 UART 设备权限，再进行第一轮实际启动。
