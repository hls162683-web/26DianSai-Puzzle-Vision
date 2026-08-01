# 2026 E题模块化主程序与STM32模拟器设计

> 日期：2026-07-30
>
> 状态：已确认设计，等待按本文编写测试驱动实施计划

## 1. 目标

本轮交付一套与树莓派正式程序共用核心逻辑的模块化主程序，并在本机使用
黑底白纸3/4/5和模拟STM32完成端到端验证。

验收链路必须真实执行：

```text
图片帧
→ PieceDetector
→ CoordinateMapper
→ 0x01 FixedPuzzleSolver或0x02 GeometricPuzzleSolver
→ MotionVectorTransform
→ PuzzleSession
→ V2协议编码
→ 模拟STM32协议解码和请求推进
```

本轮不使用假的检测结果或假的拼图计划替代端到端验收。单元测试可以注入轻量
测试替身，以验证并发、失败和乱序等难以通过实拍图片稳定制造的状态。

## 2. 本轮范围

### 2.1 必须完成

- 一个统一主程序入口；
- 静态图片帧源；
- 正式相机帧源接口；
- 线程安全的`RuntimeController`；
- 新增模式接收ACK；
- 后台异步规划；
- 模拟STM32；
- 视觉响应帧解码；
- 模式`0x01`和`0x02`的完整本机闭环；
- 黑底白纸3/4/5的真实算法回归；
- 完整协议轨迹和JSON结果。

### 2.2 保留接口但不作为本轮硬件验收

- `/dev/video0`真实摄像头；
- `/dev/ttyAMA10`真实串口；
- Flask/MJPEG调试网页；
- 网页模式覆盖。

已有`CameraStream`、`SerialTransport`和`ModeResolver`保持独立。本轮主控制器
必须能接入这些接口，但树莓派实机、网页和真实STM32联调属于下一轮。

### 2.3 不包含

- `0x03`扑克牌纹理求解器；
- 机构运动、编码器PID、舵机控制；
- 异常急停协议；
- 拼图算法质量优化。

## 3. 方案选择

采用“同一控制器 + 可替换适配器”的进程内模拟方案。

未采用的方案：

- 虚拟串口PTY：更接近操作系统串口，但增加Linux平台相关复杂度，本轮不能
  提高视觉状态机本身的可信度；
- 调用现有Demo脚本：实现快，但会绕过正式会话、ACK时序和协议缓存，无法
  证明树莓派主程序可用。

进程内模拟仍必须传递完整字节帧，不能直接把Python对象从模拟STM32塞给
`PuzzleSession`。这样可以同时覆盖帧头、帧尾、校验和、大小端、符号、长度和
请求顺序。

## 4. 模块边界

### 4.1 `FrameSource`

职责：提供一张可用于规划的最新`640×480 BGR uint8`画面。

统一接口：

```python
class FrameSource(Protocol):
    def latest(self, copy_frame: bool = True) -> FrameSnapshot | None:
        raise NotImplementedError
```

实现：

- `StillImageSource`：装载一张实拍图片，缩放到`640×480`并稳定返回同一帧；
- `CameraStream`：沿用现有最新帧线程。

帧源不负责标定、不执行检测、不保存输出。

### 4.2 `OfflineCaseLoader`

职责：读取实拍图片及`tests/fixtures/real_a4_corners.json`中的对应四角，生成：

```text
StillImageSource
CoordinateCalibration
原图尺寸和缩放后的四角调试数据
```

离线标定构造从现有Demo中提取到正式运行时模块，主程序不得导入以单下划线
开头的Demo私有函数。离线标定只服务于实拍回归，不写入树莓派装机标定文件。

### 4.3 `RuntimeController`

职责：唯一主状态协调者。

依赖：

```text
FrameSource
PlannerRouter
MotionVectorTransform
PuzzleSession
send_packet(bytes)
```

对外接口：

```python
controller.handle_command(command: CommandCode) -> None
controller.snapshot() -> RuntimeSnapshot
controller.wait_until_settled(timeout_s: float) -> bool
controller.stop() -> None
```

它不直接操作OpenCV摄像头或pyserial，只通过接口读取帧和发送完整响应包。

### 4.4 `VisionResponseStreamParser`

职责：模拟STM32侧解析视觉响应。

它根据消息类型确定固定长度：

| 消息 | 长度 |
|---|---:|
| 模式ACK `0x01/02/03` | 4字节 |
| READY `0x99` | 5字节 |
| PICK `0x11/21/31/41` | 10字节 |
| PLACE `0x12/22/32/42` | 8字节 |

输出带类型的数据对象，所有`dx/dy/theta`均解码为有符号大端整数，再换算成
毫米或角度。

### 4.5 `MockStm32`

职责：模拟电控端的正常任务流程。

它：

1. 发送模式命令；
2. 等待相同模式ACK；
3. 继续等待`0x99 + piece_count`；
4. 根据`piece_count`生成精确PICK/PLACE请求；
5. 校验PICK包含`dx/dy/theta`；
6. 校验PLACE只包含`dx/dy`；
7. 最后一块完成后发送`0x00`；
8. 输出完整协议轨迹。

模拟器不得直接读取`PuzzleSession`内部状态决定下一步，只能依据收到的协议包。

### 4.6 `RuntimeApplication`

职责：构建依赖和管理生命周期。

图片模式下构建：

```text
StillImageSource
图片对应离线CoordinateCalibration
真实PlannerRouter
真实MotionVectorTransform
RuntimeController
MockStm32
```

相机模式以后构建：

```text
CameraStream
装机标定文件
真实PlannerRouter
真实MotionVectorTransform
RuntimeController
SerialTransport
```

## 5. 模式ACK协议

### 5.1 正常接收

STM32发送：

```text
66 01 01 77
```

视觉在开始耗时计算前立即回传：

```text
66 01 01 77
```

`0x02/0x03`同理。模式ACK只表示：

```text
任务已收到，视觉开始处理
```

它不表示计划可用，STM32在收到READY前禁止运动。

### 5.2 规划完成

视觉成功完成全部计划后发送：

```text
66 99 piece_count checksum 77
```

只有READY允许模拟STM32或真实STM32开始请求PICK/PLACE。

### 5.3 重复模式

视觉正在规划或已经READY时：

- 再次收到相同模式：立即再次发送相同模式ACK，不重新识别、不重新规划；
- 收到不同模式：静默，不替换当前任务。

该规则防止ACK丢失后STM32重发模式造成重复计算。

### 5.4 `0x00`

视觉上电默认为`0x00`空闲。

本轮正常流程中，STM32仅在最后一块已经放置、舵机已经清零且机构已经回中后
发送`0x00`。视觉收到后：

```text
清空计划
清空piece_count
清空请求进度
恢复IDLE
```

`0x00`不要求视觉响应。本轮不实现计算期间取消或急停语义。

精确处理规则：

- 视觉已经`DONE`时收到`0x00`：清空并回到`IDLE`；
- 视觉本来就是`IDLE`时收到`0x00`：保持`IDLE`；
- `PLANNING/READY/EXECUTING/FAILED`阶段收到`0x00`：本轮保持静默，不增加
  尚未约定的中途取消语义。

## 6. 并发模型

串口命令回调不得直接执行拼图算法。

收到新模式时：

1. 在控制锁内把会话切换到`PLANNING`；
2. 立即调用`send_packet()`发送模式ACK；
3. 启动唯一规划线程；
4. 规划线程复制一张最高位画面；
5. 执行真实规划；
6. 转换全部运动矢量；
7. 原子安装全部计划；
8. 发送READY。

这样即使求解耗时数秒，接收线程仍能处理相同模式重发并再次ACK。

同一时刻最多存在一个规划线程。相同模式重发不能创建第二个线程。

`send_packet()`会同时被命令接收线程和规划线程调用，因此真实
`SerialTransport`和模拟响应接收器都必须保证整帧发送及轨迹记录是线程安全的。

## 7. 控制器数据流

### 7.1 新模式

```text
CommandCode.FIXED_FOUR或UNKNOWN_WHITE
→ ModeResolver确定effective_mode
→ PuzzleSession.request_mode()
→ 发送ACK
→ 后台PlannerRouter.plan()
→ MotionVectorTransform.transform_plans()
→ PuzzleSession.install_plans()
→ pack_ready(piece_count)
→ send_packet()
```

### 7.2 PICK/PLACE

```text
精确请求CommandCode
→ PuzzleSession.handle_action()
→ PICK响应：pack_pick(request_code, move_delta_mm, theta)
→ PLACE响应：pack_place(request_code, move_delta_mm)
→ send_packet()
```

重复最后请求由`PuzzleSession`返回同一不可变响应，编码后必须得到完全相同的
字节包。

### 7.3 完成

最后一个PLACE响应后，`PuzzleSession`进入`DONE`。控制器继续等待`0x00`，
收到后复位到`IDLE`。

## 8. 规划失败

下列情况不发送READY：

- 没有可用画面；
- 图片尺寸或类型错误；
- 标定不可用；
- 碎片数量错误；
- 坐标映射失败；
- 固定模板匹配失败；
- 未知拼图搜索失败；
- 运动矢量或协议数值不能编码；
- 模式`0x03`求解器尚未实现。

模式ACK已经证明视觉收到任务。规划失败后：

- `RuntimeController`进入`FAILED`；
- 记录稳定的`failure_reason`；
- 模拟器等待READY超时并报告失败；
- 不发送假的READY或空计划；
- 本轮不使用`0x00`自动取消。

## 9. 命令行

本机验收入口：

```bash
/usr/bin/python3 main.py \
  --image 黑底白纸3.jpg \
  --mode 01 \
  --mock-stm32 \
  --a4-corners tests/fixtures/real_a4_corners.json \
  --output-dir artifacts/runtime_sim
```

模式：

```text
--mode 01：固定四片
--mode 02：未知白色凸多边形
--mode 03：允许验证ACK，但当前规划失败且不发送READY
```

相机入口保留为：

```bash
/usr/bin/python3 main.py --camera --config config/runtime_v1.json
```

相机入口使用正式接口，但在装机标定文件不存在时必须明确失败，不能退化为
像素坐标或虚构标定。

退出状态：

| 状态码 | 含义 |
|---:|---|
| `0` | 模拟任务完整成功并回到IDLE |
| `2` | 参数、图片、配置或标定输入错误 |
| `3` | 规划、协议或模拟流程失败 |

## 10. 调试输出

终端逐行输出：

```text
STM32_TX 66 01 01 77
VISION_TX 66 01 01 77
VISION_TX 66 99 04 9D 77
STM32_TX 66 11 11 77
VISION_TX 66 11 FD A8 FC 7C F9 C0 E7 77
```

JSON结果至少包含：

- 模式；
- 图片路径；
- ACK是否先于READY；
- `piece_count`；
- 所有原始RX/TX十六进制帧；
- 所有PICK运动矢量和theta；
- 所有PLACE运动矢量；
- 规划成功状态；
- 最终视觉会话状态；
- 失败原因；
- 总耗时。

调试输出不得改变状态机行为。

## 11. 测试设计

### 11.1 协议

- 三种模式ACK的精确字节；
- ACK和命令共用帧格式但语义由方向区分；
- 视觉响应分片、粘包、噪声恢复；
- READY/PICK/PLACE解码；
- 校验和、长度、大小端和有符号值；
- payload中的`0x66/0x77`不会误分帧。

### 11.2 控制器

- ACK在规划函数返回前发送；
- 相同模式重发只增加ACK，不增加规划调用次数；
- 不同模式在忙碌时静默；
- READY只在计划原子安装后发送；
- PICK携带theta；
- PLACE不携带theta；
- 乱序请求静默；
- 最后PLACE后等待`0x00`；
- `0x00`使状态回到IDLE；
- 规划失败不发送READY。

### 11.3 模拟STM32

- 只依据协议响应推进；
- 根据`piece_count`执行1～4片；
- ACK超时与READY超时分开；
- READY前不发送动作请求；
- 最后发送`0x00`；
- 错误包使模拟任务失败。

### 11.4 真实图片

对黑底白纸3/4/5分别运行：

- 模式`0x01`完整闭环成功；
- 模式`0x02`完整闭环成功；
- ACK先于READY；
- 检出4片并完成8个动作请求；
- 最终视觉回到IDLE；
- 输出协议轨迹和JSON结果。

## 12. 电控交接说明

> 通信协议新增任务接收ACK。视觉上电默认为`0x00`空闲状态。STM32发送合法
> 模式帧`0x01/0x02/0x03`后，视觉立即原帧回传相同模式帧，表示任务已经收到
> 并开始处理；该ACK不代表规划完成，电控不得开始运动。视觉完成全部识别和
> 拼图规划后，再发送`0x99 + piece_count`，电控只有收到`0x99`后才能依次
> 请求PICK和PLACE。若计算期间重复收到相同模式，视觉只再次回传ACK，不重新
> 计算；正常流程中`0x00`仅在最后一块放置、舵机清零且机构回中后发送。

## 13. 完成标准

本轮完成必须同时满足：

1. 所有新增行为经过先失败后通过的测试驱动循环；
2. 原有完整测试套件无回归；
3. 黑底白纸3/4/5在模式`0x01`和`0x02`下全部端到端成功；
4. 每次轨迹中模式ACK严格早于READY；
5. 每次轨迹包含4个PICK响应和4个PLACE响应；
6. 每个PICK包含theta，每个PLACE不包含theta；
7. 最后`0x00`后视觉状态为IDLE；
8. 模拟流程不直接读取视觉内部状态决定协议请求；
9. 设计、代码、测试和电控交接说明使用同一协议语义。
