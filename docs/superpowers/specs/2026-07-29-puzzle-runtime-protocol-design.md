# 26DianSai 拼图运行时与通信协议 V1 设计

日期：2026-07-29  
状态：协议与首轮硬件范围已确认，已按黄线顶部有符号坐标修订，可实施

## 1. 目标

在树莓派 B5 上建立一个模块化运行时，直接连接真实 STM32、真实摄像头和
调试网页，并将现有固定四片视觉链连接到串口协议：

```text
PieceDetector
    -> CoordinateMapper
    -> FixedPuzzleSolver
    -> PuzzleSession
    -> STM32
```

V1 使用“一次识别、一次规划、逐片请求、直接拼接”流程。视觉端第一次
规划时冻结完整 A4 高位画面，计算1，识别画面中的A4纸，这里涉及到一些变换，简单来说就是把斜视得到的图片变成正视的
2，识别A4纸上的碎片，因为A4纸和碎片都是纯色的，这一步比较好处理，扑克牌复杂一些单独考虑。
3，给每个碎片建立局部坐标系，注意选取特定的位置作为碎片局部坐标系的原点，因为涉及到对每个碎片的平移旋转
4，只考虑考虑碎片之间的拼接，得到一个矩形
5，再把矩形放回a4纸下半部分，这里矩形的位置任意，最好靠中间。得到每个碎片从上半部分转移到下半部分的坐标变换，dx,dy,dtheta，拼接矩形的时候可以留一点余量，碎片之间不用紧贴着，毕竟执行机构精度没那么高，题目不允许互相遮盖。
6，执行机构依次执行第五部算出来每个碎片的移动操作

需要辅导的同学可以后台私信(有偿的)，简单的问题就当交流了。每个人用的视觉处理器都不一样，没有拿来即用的代码，而且涉及到软硬件联调，只有代码是没用的。

祝大家取得好成绩并缓存所有碎片的搬运计划；执行期间不因
碎片被吸起或放下而重新识别。

## 2. V1 范围

### 包含

- Raspberry Pi 5/B5 上的 `/dev/video0` 实时相机；
- OpenCV V4L2、MJPG、`640 x 480`、请求 `60 FPS`、单帧缓冲；
- 最新帧后台采集，不积压旧画面；
- `/dev/ttyAMA10`、`115200 8N1` 的真实 STM32 通信；
- `0x66 ... checksum ... 0x77` 拼图协议；
- 固定模式 `0x01` 的真实视觉规划；
- 现有 `PieceDetector -> CoordinateMapper -> FixedPuzzleSolver` 链；
- 一次规划得到的 `PiecePlacementPlan` 经坐标平移后缓存为
  `ControlMovePlan`；
- `PICK -> PLACE -> PICK` 会话状态机；
- Flask/MJPEG 调试网页；
- 网页查看运行状态、最后帧、规划结果和失败原因；
- 网页模式预览及“跟随 STM32/人工覆盖”选择；
- 纯协议、会话、相机替身、串口替身和真实图片回归测试；
- 在真实 STM32 前仍保留 PC/mock 串口测试入口。

### 暂不包含

- 模式 `0x02` 的未知白色碎片拼图求解器；
- 模式 `0x03` 的扑克牌纹理拼图求解器；
- 逐块重新识别或放置后的视觉复核；
- 机构碰撞规划；
- STM32 运动控制、编码器、继电器和舵机 PWM 实现；
- 视觉端直接判断吸附或放置是否物理成功；
- 周期性广播坐标；
- 复杂错误包、序号或长度字段。

`0x02/0x03` 在协议解析、模式类型和网页中保留。V1 收到尚未实现的有效模式
时不发送规划完成响应，网页明确显示 `mode_not_implemented`。

## 3. 硬件与坐标约定

### 相机

```text
device: /dev/video0
backend: cv2.CAP_V4L2
fourcc: MJPG
width: 640
height: 480
requested_fps: 60
buffer_size: 1
```

打开后必须读到第一帧。实际分辨率必须等于 `640 x 480`；实际 FPS 记录到
网页，但 V1 不因驱动未达到请求帧率而退出。采集线程持续
`grab + retrieve`，只保存带单调递增帧号和时间戳的最新完整帧副本。

### 视觉内部 A4 毫米坐标

```text
frame_id = "a4_landscape_top_left_mm"
board_size = 297 mm x 210 mm
origin = 横向 A4 左上角
X = 向右
Y = 向下
```

黄色分界线约为 `X = 148.5 mm`。固定四片位于左侧，固定
`100 mm x 60 mm` 目标矩形位于右侧。

现有 `CoordinateMapper`、固定模板和拼图求解器继续使用这个无负数的标准
A4 坐标，不因通信坐标改变而修改。

### 通信黄线顶部坐标

```text
frame_id = "a4_yellow_top_mm"
origin = 黄线中心与 A4 上边缘的交点
X = 平行于 A4 上边缘，向右为正
Y = 平行于 A4 侧边，向下为正
```

黄线只确定原点，不决定坐标轴方向。装机默认
`yellow_origin_x_a4_mm = 148.5`，通信前执行：

```text
x_yellow = x_a4 - yellow_origin_x_a4_mm
y_yellow = y_a4
```

协议发送的是黄线顶部坐标系中的有符号毫米坐标，不发送像素、中心偏差、
编码器计数或碎片质心：

- `pick_x/pick_y` 是磁铁实际吸附点；
- `place_x/place_y` 是同一吸附点完成拼图时应到达的位置；
- `delta_theta` 是当前碎片到目标姿态的相对旋转量。

平移原点不改变角度。角度在 A4/图像俯视坐标中顺时针为正，视觉归一化到
`[-180 deg, 180 deg)`。视觉不输出舵机绝对角；STM32 根据机构零位、安装
方向和 `0~270 deg` 行程完成几何角到舵机命令的转换。

STM32 发送 `0x01/0x02/0x03` 前必须已经完成机构回中和编码器清零，并保证
相机处于最高中线位置、磁铁未吸附碎片。STM32 保存回中时磁铁轴线在黄线
顶部坐标中的 `home_magnet_xy_mm`，执行目标时计算：

```text
move_delta_mm = target_yellow_xy_mm - home_magnet_xy_mm
```

再按机构轴方向和每毫米编码器计数换算运动目标。持续可见的黄线可以辅助
检查横向回中和相机歪斜，但不能代替沿黄线方向的编码器位置。

## 4. 串口字节协议

### 4.1 公共规则

```text
serial = /dev/ttyAMA10
baud = 115200
format = 8N1
head = 0x66
tail = 0x77
checksum = (type_or_command + sum(payload_bytes)) & 0xFF
```

帧头和帧尾不参与校验。多字节数值使用大端序。

X、Y 坐标均使用大端 `int16` 补码、单位 `0.1 mm`：

```text
raw_x = round(x_mm * 10)
raw_y = round(y_mm * 10)
```

角度使用大端 `int16` 补码、单位 `0.1 deg`：

```text
raw_theta = round(delta_theta_deg * 10)
```

打包前必须要求：

```text
-1485 <= x <= 1485
0 <= y <= 2100
-1800 <= theta < 1800
```

虽然 Y 的物理有效范围非负，仍统一按有符号 `int16` 编解码，保持 MCU
字段类型一致。

### 4.2 STM32 到视觉

命令帧固定为四字节：

```text
[0x66] [command] [command] [0x77]
```

| command | 名称 | 语义 |
|---:|---|---|
| `0x00` | `IDLE` | 清除正式计划和执行进度，视觉保持静默 |
| `0x01` | `FIXED_FOUR` | 选择固定四片模式并触发完整规划 |
| `0x02` | `UNKNOWN_WHITE` | 选择未知白片模式并触发完整规划 |
| `0x03` | `UNKNOWN_POKER` | 选择扑克牌模式并触发完整规划 |
| `0x10` | `REQUEST_PICK` | 请求当前碎片吸附点 |
| `0x11` | `REQUEST_PLACE` | 请求当前碎片放置位姿 |

有效命令：

```text
66 00 00 77
66 01 01 77
66 02 02 77
66 03 03 77
66 10 10 77
66 11 11 77
```

### 4.3 模式规划完成响应

收到 `0x01/0x02/0x03` 后，视觉先完成整套规划，成功后才回复：

```text
[0x66] [requested_mode] [requested_mode] [0x77]
```

例如：

```text
66 01 01 77
```

响应表示完整 `plans` 已缓存，可以请求 `0x10`。它不是“收到命令”的即时
ACK。

网页人工覆盖启用时，视觉可以使用覆盖后的有效模式完成规划，但响应仍回显
STM32 本次请求的模式字节，用作请求关联。正式比赛默认设置为“跟随
STM32”，因此请求模式与有效模式相同。

### 4.4 PICK 响应

总长度八字节：

```text
[0x66] [0x10]
[pick_x_H] [pick_x_L]
[pick_y_H] [pick_y_L]
[checksum] [0x77]
```

示例：

```text
pick_x = -80.0 mm -> -800 -> 0xFCE0
pick_y = +70.0 mm -> +700 -> 0x02BC
frame = 66 10 FC E0 02 BC AA 77
```

### 4.5 PLACE 响应

总长度十字节：

```text
[0x66] [0x11]
[place_x_H] [place_x_L]
[place_y_H] [place_y_L]
[delta_theta_H] [delta_theta_L]
[checksum] [0x77]
```

示例：

```text
place_x = +70.0 mm -> 0x02BC
place_y = 120.0 mm -> 0x04B0
delta_theta = +90.0 deg -> 0x0384
frame = 66 11 02 BC 04 B0 03 84 0A 77
```

### 4.6 完成响应

最后一块已经发送 PLACE、STM32 完成放置并回中后，STM32 再发送一次
`0x10`。视觉返回：

```text
66 12 12 77
```

`0x12` 表示 `ALL_DONE`。视觉只有在这一次请求到来时才确认最后一块完成，
不会在返回最后一块 PLACE 时提前结束。

### 4.7 静默失败

V1 不定义错误响应包。以下情况不回复串口：

- 非法帧头、帧尾或 checksum；
- 当前状态不接受该命令；
- 相机或最新帧不可用；
- 标定加载或坐标转换失败；
- 检测数量不符合模式；
- 模板匹配或拼图规划失败；
- 坐标或角度无法合法打包；
- 模式尚未实现。

失败原因必须写入日志和网页状态。STM32 通过超时处理失败。

### 4.8 接收解析

STM32 命令固定四字节。视觉响应由消息类型决定总长度：

| type | 总长度 |
|---:|---:|
| `0x01/0x02/0x03/0x12` | 4 |
| `0x10` | 8 |
| `0x11` | 10 |

解析器看到帧头和类型后按固定长度收齐，再校验 checksum 与帧尾。不能因为
payload 中出现 `0x66` 或 `0x77` 就提前拆帧。

## 5. 正式规划数据流

STM32 模式命令到达时，正式运行路径为：

```text
复制一张最新的 640 x 480 高位帧
    -> PieceDetector.detect(frame, params, debug=True)
    -> 要求固定模式恰好四块
    -> CoordinateMapper.map_pieces(...)
    -> FixedPuzzleSolver.solve(...)
    -> BoardFrameTransform.to_yellow_top(...)
    -> 校验并缓存全部 ControlMovePlan
    -> 返回模式规划完成响应
```

现有 `FixedPuzzleSolver` 成功结果按 `template_id` 升序排列，V1 直接使用该
顺序作为执行顺序。

固定目标显式配置为：

```text
origin_xy_mm = [175.0, 75.0]
rotation_deg = 0.0
```

该原点表示 `100 mm x 60 mm` 目标矩形左上角，目标范围为
`X=175~275 mm, Y=75~135 mm`，完全位于 A4 右侧。它属于运行配置，不隐藏
在求解器内部，装机时允许显式调整。转换到默认黄线顶部通信坐标后，目标
矩形左上角为 `(26.5, 75.0) mm`，范围为
`X=26.5~126.5 mm, Y=75~135 mm`。

模式规划成功后，当前碎片已经同时具有：

```text
pick_grip_mm
place_grip_mm
delta_theta_deg
```

所以 `0x10/0x11` 只读取缓存，不重新运行检测、映射或拼图算法。

## 6. 会话状态机

正式会话包含：

```text
requested_mode
effective_mode
plans
current_index
phase
last_failure
```

状态转换：

```text
IDLE
  --01/02/03--> PLANNING
  --plan success + mode response--> WAIT_PICK
  --10 + pick response--> PICK_SENT
  --11 + place response--> PLACE_SENT
  --10--> advance current_index
       |--还有碎片--> PICK_SENT，并直接回复下一块 pick
       `--没有碎片--> DONE，并回复 ALL_DONE
```

幂等规则：

- `PICK_SENT` 再收 `0x10`：重发当前 pick，不推进；
- `PLACE_SENT` 再收 `0x11`：重发当前 place，不推进；
- `PLACE_SENT` 收 `0x10`：把它解释为“上一块已放置且机构已回中”，推进；
- 重复当前模式：不重新规划，规划成功后重发模式完成响应；
- 强制重新规划：STM32 必须先发 `0x00`，再发模式；
- 切换其他模式：必须先发 `0x00`，否则静默；
- `0x00` 清空 plans、索引和正式失败状态，回到 IDLE，不回复。

视觉不接收“吸附成功”或“放置成功”专用 ACK。STM32 的下一条合法命令就是
阶段完成的确认。

## 7. 模块边界

新增运行时代码放在独立子包，算法模块保持不依赖硬件：

```text
piece_vision/
├── runtime/
│   ├── protocol.py
│   ├── board_frame.py
│   ├── puzzle_session.py
│   ├── planner_router.py
│   ├── serial_transport.py
│   ├── camera_stream.py
│   ├── web_dashboard.py
│   └── application.py
└── ...

tools/
└── mock_stm32.py

run_vision.py
```

### `protocol.py`

- 定义命令、模式和响应类型；
- 增量解析固定四字节命令；
- 打包模式、PICK、PLACE 和 ALL_DONE；
- 完成毫米/角度量化、大端序和 checksum；
- 不导入 OpenCV、串口或求解器。

### `board_frame.py`

- 定义黄线顶部通信坐标和 `ControlMovePlan`；
- 将 `PiecePlacementPlan` 的 pick/place 从 A4 左上角平移到黄线顶部；
- 保持 `delta_theta_deg` 不变；
- 显式校验 X/Y/角度是否能按有符号 `int16`、`0.1` 单位打包；
- 不检测黄线、不访问相机、不管理串口。

### `puzzle_session.py`

- 保存正式 `ControlMovePlan`、索引和 phase；
- 实现幂等 `0x10/0x11` 语义；
- 输出结构化响应，不直接写串口；
- 不访问相机或网页。

### `planner_router.py`

- 根据有效模式调用对应规划器；
- V1 的 `FIXED_FOUR` 串联现有三段算法；
- `UNKNOWN_WHITE/UNKNOWN_POKER` 返回明确的未实现失败；
- 持有显式检测参数、标定和目标放置配置；
- 不管理串口阶段。

### `serial_transport.py`

- 管理 `/dev/ttyAMA10` 和 pyserial；
- 接收字节并交给纯协议解析器；
- 串口异常后关闭，并按约 `0.5 s` 重连；
- 写入完整响应帧；
- 不解释坐标和碎片。

### `camera_stream.py`

- 配置 V4L2/MJPG 相机；
- 后台持续采集，只保留最新帧；
- 提供线程安全的帧副本、帧号和时间戳；
- 不运行碎片检测。

### `web_dashboard.py`

- 提供 `/video_feed` MJPEG；
- JPEG 质量默认 60，推流间隔约 30 ms；
- 显示相机状态、FPS、串口状态、RX/TX、模式、会话阶段、规划结果和失败；
- 提供“跟随 STM32/固定四片/未知白片/扑克牌”覆盖选择；
- 预览规划使用独立结果，不改变正式 session，不发送串口；
- 网页刷新速度不影响控制流程。

### `application.py`

- 组合相机、串口、模式解析、规划器、会话和网页；
- 串行处理正式命令，保证同一时刻只有一次正式规划或状态转换；
- 发布只读状态快照给网页；
- 负责启动和有序关闭，不实现具体几何算法。

### `run_vision.py`

- 树莓派唯一正式入口；
- 加载显式运行配置和两份标定配置；
- 启动串口、网页和相机；
- 捕获退出信号并释放资源。

## 8. 并发与数据所有权

- 相机线程只写“最新帧槽位”；
- 串口线程只负责字节收发和重连；
- 正式命令由一个应用工作线程顺序处理；
- 网页只读取应用发布的不可变状态快照；
- 模式规划开始时复制一张帧，后续相机移动不改变该次规划输入；
- plans 只由正式会话拥有，网页预览不得修改；
- 不建立周期 TX 线程；每个有效请求最多产生一帧即时响应。

## 9. 网页模式覆盖

运行时保存：

```text
stm32_mode
web_override: None | FIXED_FOUR | UNKNOWN_WHITE | UNKNOWN_POKER
effective_mode = web_override if web_override is not None else stm32_mode
```

- 启动默认 `web_override=None`，即跟随 STM32；
- 网页选择人工模式后临时覆盖算法选择；
- “跟随 STM32”恢复串口模式；
- 网页在 STM32 尚未下发模式时可以运行只读预览；
- 只读预览不能产生正式模式响应、PICK 或 PLACE；
- 正式规划仍必须由 STM32 的 `0x01/0x02/0x03` 触发；
- 正式模式响应回显 STM32 请求字节，网页显示 requested/effective 两个值。

## 10. 超时与恢复

STM32 建议：

| 请求 | 默认等待 |
|---|---:|
| `0x01/0x02/0x03` | 10 s |
| `0x10` | 2 s |
| `0x11` | 2 s |

同一命令可重试最多三次。视觉的重复命令处理必须幂等。连续超时后，STM32
发送 `0x00`、禁止机构继续下降并进入报警或人工重启流程。

视觉串口断开不会清除已经计算的 plans；STM32 重连后可重发当前命令。
显式 `0x00` 才清除会话。

## 11. 启动与关闭

启动顺序：

```text
加载运行配置
-> 加载相机内参与最高位 A4 单应
-> 打开相机并确认第一帧及 640 x 480
-> 启动网页
-> 启动串口接收
-> 等待 STM32 命令
```

若标定加载失败，网页和相机预览仍可启动，但固定模式规划保持静默并显示
标定失败。若相机完全打不开，正式程序以非零状态退出。

关闭顺序：

```text
停止接受新正式命令
-> 停止串口并关闭设备
-> 停止网页
-> 停止相机线程并 release
```

## 12. 测试与真实 B5 验证

### 纯单元测试

- 所有命令帧的增量解析；
- 噪声、拆包、粘包、坏 checksum 和坏帧尾；
- X/Y/角度的有符号补码、边界值和越界拒绝；
- A4 左上角到黄线顶部坐标的四角和平移验证；
- 模式、PICK、PLACE、ALL_DONE 的精确字节；
- 会话全部状态转换和非法顺序静默；
- 重复模式、PICK、PLACE 的幂等性；
- `0x00` 清空；
- 模式 `0x02/0x03` 未实现失败；
- 网页预览不污染正式 session。

### 集成测试

- 假相机帧 + 真实 PieceDetector；
- 合成 CoordinateCalibration + 现有固定四片求解器；
- 真实 BoardFrameTransform 产生左侧负 X、右侧正 X；
- 假串口执行四片完整事务；
- 五张现有实拍图的检测回归；
- 错误分辨率、缺失标定、检测数量错误和求解失败保持串口静默；
- 网页状态与正式会话一致。

### 树莓派 B5

部署目录：

```text
/home/pi/Desktop/Dian_sai/2026
```

验证顺序：

1. 在 B5 运行全部不依赖硬件的测试；
2. 打开真实 `/dev/video0`，检查实际参数和网页视频流；
3. 打开真实 `/dev/ttyAMA10`，只验证 `0x00/0x01` 收包；
4. 使用真实最高位标定和固定四片，验证 `0x01` 规划完成响应；
5. 让 STM32 依次请求 `0x10/0x11`，先只打印和核对毫米值；
6. 确认左侧 PICK X 为负、右侧 PLACE X 为正；
7. 禁止下降状态下完成四片通信时序；
8. 确认方向、单位和舵机符号后，逐步开放真实机构动作；
9. 完成固定模式闭环后，再分别设计和实现 `0x02/0x03` 求解器。

## 13. 验收标准

- 协议字节与本文逐字节一致；
- X/Y/角度均按有符号大端 `int16` 解释；
- 模式 `0x01` 在真实高位画面上生成恰好四个合法计划；
- STM32 不接收碎片编号也能完成四轮 PICK/PLACE 请求；
- 重复命令不会跳片或重复规划；
- 执行期间不重新识别；
- 最后一块完成后，下一次 `0x10` 返回 `ALL_DONE`；
- 所有视觉失败串口静默，网页能看到具体原因；
- 相机、协议、会话、规划、串口和网页可独立测试与替换；
- B5 可从单一入口启动真实相机、网页和 STM32 通信。
