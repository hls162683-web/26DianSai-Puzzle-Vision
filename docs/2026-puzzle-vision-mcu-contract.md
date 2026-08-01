# 2026 电赛 E 题视觉—电控通信与动作合同

> 协议版本：V2（视觉直接输出机构运动矢量）
>
> 日期：2026-07-30
>
> 视觉端：Raspberry Pi 5
>
> 电控端：STM32
>
> 相机结构：眼在手上，相机与磁铁固定在同一运动机构

## 1. 给电控同学的最终结论

视觉端一次性计算出所有碎片的：

```text
pick_dx[i]
pick_dy[i]
place_dx[i]
place_dy[i]
delta_theta[i]
```

其中`dx/dy`已经完成：

```text
纸面目标定位
+ 摄像头中心补偿
+ 磁铁安装偏移补偿
= 磁铁从机械回中点到目标点的最终运动矢量
```

STM32收到以后：

```text
不再减黄线原点
不再减摄像头中心
不再减磁铁安装偏移
```

STM32只负责：

```text
dx/dy毫米矢量 → 编码器目标
delta_theta → 舵机起止角
XY/Z/继电器/回中动作
```

坐标正方向：

```text
+X：向A4右侧
-X：向A4左侧
+Y：沿A4向下
-Y：沿A4向上
+theta：俯视顺时针
-theta：俯视逆时针
```

所有`dx`、`dy`、`theta`都是有符号数。

## 2. 任务模式

STM32采用`switch-case`选择任务：

| 命令 | 模式 | 含义 |
|---:|---|---|
| `0x00` | `IDLE` | 空闲、停止或清空当前视觉任务 |
| `0x01` | `FIXED_FOUR` | 任务一：自备已知四片拼图 |
| `0x02` | `UNKNOWN_WHITE` | 任务二：现场随机白色碎片拼图 |
| `0x03` | `UNKNOWN_POKER` | 任务三：现场扑克牌碎片拼图 |

模式`0x01`固定为4片。

模式`0x02/0x03`的碎片数量为1～4片，因此视觉计算完成后必须告诉STM32实际
碎片数量。

当前算法状态：

| 模式 | 状态 |
|---:|---|
| `0x01` | 已有固定四片求解器 |
| `0x02` | 已有未知白色凸多边形求解器 |
| `0x03` | 扑克牌纹理求解器尚未实现 |

## 3. 眼在手上的运动矢量

### 3.1 纸面参考坐标

A4横向放置，视觉内部建立黄线顶部纸面坐标：

```text
原点O：A4中间分界线顶部
+X：向右
+Y：向下
单位：mm
```

该坐标只用于视觉计算中间量，不直接发送给STM32。

### 3.2 摄像头中心、磁铁中心和目标点

定义：

```text
O：黄线顶部纸面原点
C：机构回中且相机最高时，摄像头中心在纸面上的投影
M：同一时刻磁铁中心在纸面上的投影
P：碎片吸附点或最终放置吸附点
```

摄像头与磁铁固定在同一机构上，因此：

```text
camera_to_magnet = CM
```

是固定安装偏移。建议X、Y两个方向都标定，不只标定Y。

### 3.3 最终发送公式

从黄线原点到目标点的矢量减去黄线原点到摄像头中心的矢量：

```text
OP - OC = CP
```

这得到摄像头中心到目标点的矢量。

磁铁与摄像头不重合，还要减去摄像头到磁铁的安装偏移：

```text
MP = CP - CM
```

所以视觉最终发送：

```text
move_vector = OP - OC - CM
```

等价的最简公式：

```text
move_vector = P - M
```

分别应用到抓取点和放置点：

```text
pick_delta  = pick_grip_point  - magnet_home_point
place_delta = place_grip_point - magnet_home_point
```

### 3.4 图中数值示例

假设：

```text
黄线原点O       = (0, 0)
摄像头中心C     = (0, 120)
目标点P         = (-60, 60)
摄像头到磁铁CM  = (0, +30)
```

摄像头中心到目标点：

```text
CP = OP - OC
   = (-60, 60) - (0, 120)
   = (-60, -60)
```

磁铁最终运动矢量：

```text
MP = CP - CM
   = (-60, -60) - (0, +30)
   = (-60, -90)
```

视觉发送：

```text
dx = -60 mm   # 向左60 mm
dy = -90 mm   # 向上90 mm
```

### 3.5 推荐标定方式

公式可以通过`C + CM`理解，但程序中建议直接保存磁铁回中点：

```text
magnet_home_yellow_mm = M
```

这样视觉只需计算：

```text
delta = target_yellow_mm - magnet_home_yellow_mm
```

直接标定`M`可以同时吸收：

- 图像中心与真实光轴中心的偏差；
- 摄像头支架安装误差；
- 磁铁相对摄像头的X/Y偏移；
- 机构回中位置的固定偏差。

## 4. 一次识别、一次规划

机构进入模式前必须满足：

```text
XY已经回中
Z轴位于最高安全位置
相机处于最高完整A4识别位置
磁铁未吸附碎片
```

视觉收到`0x01/0x02/0x03`后：

```text
复制一张最新640×480高位画面
        ↓
PieceDetector检测所有碎片
        ↓
CoordinateMapper转换成A4毫米坐标
        ↓
对应模式的拼图求解器
        ↓
计算每块的pick、place和delta_theta
        ↓
补偿摄像头中心和磁铁安装偏移
        ↓
得到所有最终运动矢量
        ↓
按执行顺序缓存
        ↓
发送0x99 READY和piece_count
```

规划后不因相机移动、下降、抓取或放置而重新识别。

因为相机是眼在手上结构，机构移动后最高位置的A4单应矩阵不再有效；运动
期间的相机画面仅用于调试显示，不参与当前轮规划。

## 5. 视觉缓存的数据

最多4片：

```text
pick_dx[0..3]
pick_dy[0..3]
place_dx[0..3]
place_dy[0..3]
delta_theta[0..3]
piece_count
```

模式`0x01`得到：

```text
8个二维矢量：
pick1、pick2、pick3、pick4
place1、place2、place3、place4

4个旋转差值：
theta1、theta2、theta3、theta4
```

“第1块、第2块”表示视觉规划出的执行顺序，不表示固定模板ID。STM32只知道
当前执行槽序号，不需要知道碎片真实身份。

## 6. 串口公共格式

```text
设备：/dev/ttyAMA10
波特率：115200
数据格式：8N1
流控：无
帧头：0x66
帧尾：0x77
多字节顺序：大端
```

校验：

```text
checksum = (message_type_or_command + 所有payload字节之和) & 0xFF
```

帧头`0x66`和帧尾`0x77`不参与校验。

运动矢量：

```text
raw_dx = round(dx_mm * 10)
raw_dy = round(dy_mm * 10)
类型：int16_t，有符号补码，大端
单位：0.1 mm
```

旋转差值：

```text
raw_theta = round(delta_theta_deg * 10)
类型：int16_t，有符号补码，大端
单位：0.1°
范围：-1800 <= raw_theta < 1800
```

协议编码允许`dx/dy`使用完整有符号`int16_t`：

```text
-32768 <= raw_dx/raw_dy <= 32767
```

STM32必须在动作前再按照真实机械行程进行限幅检查。协议数值合法不等于机构
一定可以安全到达。

## 7. STM32发给视觉的帧

所有STM32请求都是4字节：

```text
[0x66] [command] [checksum] [0x77]
```

当前请求没有payload，因此：

```text
checksum = command
```

### 7.1 模式和空闲

```text
66 00 00 77   # IDLE
66 01 01 77   # 固定四片
66 02 02 77   # 随机白片
66 03 03 77   # 扑克牌
```

### 7.2 分片请求

| command | STM32请求 |
|---:|---|
| `0x11` | 第1执行槽PICK矢量和theta |
| `0x12` | 第1执行槽PLACE矢量 |
| `0x21` | 第2执行槽PICK矢量和theta |
| `0x22` | 第2执行槽PLACE矢量 |
| `0x31` | 第3执行槽PICK矢量和theta |
| `0x32` | 第3执行槽PLACE矢量 |
| `0x41` | 第4执行槽PICK矢量和theta |
| `0x42` | 第4执行槽PLACE矢量 |

精确请求：

```text
66 11 11 77
66 12 12 77
66 21 21 77
66 22 22 77
66 31 31 77
66 32 32 77
66 41 41 77
66 42 42 77
```

## 8. 视觉发给STM32的帧

### 8.1 计算完成READY

视觉完成检测、匹配和全部计划计算后发送：

```text
[0x66] [0x99] [piece_count] [checksum] [0x77]
```

总长度：5字节。

```text
checksum = (0x99 + piece_count) & 0xFF
```

精确示例：

```text
1片：66 99 01 9A 77
2片：66 99 02 9B 77
3片：66 99 03 9C 77
4片：66 99 04 9D 77
```

`0x99`只表示：

```text
视觉已经计算完毕，可以开始请求
```

READY不再重复携带模式，因为STM32已经知道当前进入的是`0x01/0x02/0x03`。

### 8.2 PICK响应：携带dx、dy、theta

对应请求：

```text
0x11、0x21、0x31、0x41
```

响应总长度：10字节。

```text
[0x66] [request_code]
[pick_dx_H] [pick_dx_L]
[pick_dy_H] [pick_dy_L]
[theta_H] [theta_L]
[checksum] [0x77]
```

theta放在PICK响应中，使STM32在吸附前就能确定舵机预留角和抓取初始角。

示例：第1块

```text
pick_dx = -60.0 mm
pick_dy = -90.0 mm
theta   = -160.0°

66 11 FD A8 FC 7C F9 C0 E7 77
```

### 8.3 PLACE响应：只携带dx、dy

对应请求：

```text
0x12、0x22、0x32、0x42
```

响应总长度：8字节。

```text
[0x66] [request_code]
[place_dx_H] [place_dx_L]
[place_dy_H] [place_dy_L]
[checksum] [0x77]
```

示例：第1块

```text
place_dx = +70.0 mm
place_dy = -70.0 mm

66 12 02 BC FD 44 11 77
```

### 8.4 无错误响应包

以下情况视觉不回复：

- 非法帧头、帧尾或checksum；
- 未进入模式就请求碎片；
- 请求的执行槽超过`piece_count`；
- 请求顺序非法；
- 相机、标定、检测、匹配或规划失败；
- 输出值无法合法编码；
- 模式尚未实现。

视觉把失败原因写入日志和网页。STM32通过超时进入安全停止，不允许Z轴下降。

## 9. 完整动作流程

### 9.1 总流程

```text
STM32回中并清零
    ↓
发送0x00清空旧视觉任务
    ↓
发送模式0x01/0x02/0x03
    ↓
视觉一次识别并计算全部计划
    ↓
视觉返回0x99 + piece_count
    ↓
逐块执行PICK请求、抓取回中、PLACE请求、放置回中
    ↓
最后一块完成并回中
    ↓
STM32发送0x00
    ↓
双方回到IDLE
```

### 9.2 第1块

1. STM32收到`0x99`和`piece_count`。
2. STM32发送`0x11`。
3. 视觉返回`pick1_dx、pick1_dy、theta1`。
4. STM32根据`theta1`计算舵机预留角和放置角。
5. 舵机转到抓取预留角。
6. STM32把`pick1_dx/pick1_dy`换算成编码器目标。
7. Z轴保持最高，XY移动到第1块抓取点。
8. XY到位后，Z下降。
9. 磁铁继电器开启并吸附。
10. Z抬升。
11. XY回中，STM32自己确认编码器已经回零。
12. STM32发送`0x12`。
13. 视觉返回`place1_dx、place1_dy`。
14. 舵机根据提前取得的`theta1`转到目标角。
15. STM32把`place1_dx/place1_dy`换算成编码器目标。
16. XY移动到第1块放置点。
17. XY到位后，Z下降。
18. 磁铁继电器关闭，释放碎片。
19. Z抬升到安全高度。
20. 舵机在无负载状态下清零。
21. XY回中，STM32自己确认编码器已经回零。

### 9.3 第2～4块

第1块放置完成并回中后：

```text
0x21 → 获取pick2和theta2
抓取第2块并回中
0x22 → 获取place2
放置第2块并回中

0x31 → 获取pick3和theta3
抓取第3块并回中
0x32 → 获取place3
放置第3块并回中

0x41 → 获取pick4和theta4
抓取第4块并回中
0x42 → 获取place4
放置第4块并回中
```

如果`piece_count`小于4，STM32只执行对应数量的请求。

例如`piece_count=3`，执行到`0x32`放置完成后结束，不发送`0x41/0x42`。

### 9.4 最终结束

最后一块满足：

```text
碎片已经释放
Z轴已经抬升
舵机已经清零
XY已经回中
```

STM32发送：

```text
66 00 00 77
```

视觉：

```text
清空缓存计划
清空piece_count
清空执行进度
返回IDLE
```

`0x00`不要求视觉回复。

## 10. 舵机预留角

视觉输出：

```text
-180° <= theta < +180°
```

STM32先根据安装方向转换：

```c
float servo_delta = SERVO_DIRECTION * theta_deg;
```

270°舵机推荐：

```c
if (servo_delta >= 0.0f)
{
    servo_pick_angle  = 0.0f;
    servo_place_angle = servo_delta;
}
else
{
    servo_pick_angle  = 270.0f;
    servo_place_angle = 270.0f + servo_delta;
}
```

例如：

```text
theta = -160°
吸附前舵机预留角 = 270°
吸附后目标角     = 110°
碎片实际旋转     = 110° - 270° = -160°
```

因此theta必须随PICK数据提前返回，不能等到PLACE阶段才发送。

碎片放置并释放后，舵机无负载清零，再让XY回中。

## 11. 视觉请求状态机

视觉内部保存：

```text
active_mode
piece_count
plans[0..piece_count-1]
expected_request
last_request
last_response
ready
```

进入模式并成功规划后：

```text
expected_request = 0x11
```

状态推进：

```text
0x11 → 返回PICK1+theta1，下一期望0x12
0x12 → 返回PLACE1，下一期望0x21
0x21 → 返回PICK2+theta2，下一期望0x22
0x22 → 返回PLACE2，下一期望0x31
...
```

到达`piece_count`对应的最后一个PLACE后，等待STM32发送`0x00`。

幂等重试：

- 重复收到`last_request`：重发`last_response`，不推进状态；
- 收到`expected_request`：返回新响应并推进状态；
- 收到其他请求：静默，不推进状态。

该规则能防止串口重试造成跳片。

## 12. STM32参考switch-case

### 12.1 模式状态

```c
switch (task_mode)
{
case 0x00:
    enter_idle();
    break;

case 0x01:
    request_fixed_four_planning();
    break;

case 0x02:
    request_unknown_white_planning();
    break;

case 0x03:
    request_poker_planning();
    break;
}
```

### 12.2 按piece_count执行

```c
for (uint8_t slot = 1; slot <= piece_count; ++slot)
{
    uint8_t pick_cmd  = (slot << 4) | 0x01;
    uint8_t place_cmd = (slot << 4) | 0x02;

    send_command(pick_cmd);
    if (!wait_pick_vector_and_theta(&plan))
    {
        enter_safe_stop();
        break;
    }

    if (!execute_pick_and_return_home(&plan))
    {
        enter_safe_stop();
        break;
    }

    send_command(place_cmd);
    if (!wait_place_vector(&plan))
    {
        enter_safe_stop();
        break;
    }

    if (!execute_place_clear_servo_and_return_home(&plan))
    {
        enter_safe_stop();
        break;
    }
}

send_command(0x00);
enter_idle();
```

### 12.3 运动矢量转编码器

视觉已经输出最终差值，STM32不能再减任何纸面原点或安装偏移：

```c
int32_t x_target_count =
    lroundf(dx_mm * X_COUNT_PER_MM * X_DIRECTION);

int32_t y_target_count =
    lroundf(dy_mm * Y_COUNT_PER_MM * Y_DIRECTION);
```

PID误差：

```c
x_error = x_target_count - x_encoder_count;
y_error = y_target_count - y_encoder_count;
```

由于每次动作前机构都回中并以同一个编码器零位为基准，所以收到的`dx/dy`
可以直接转换成目标计数。

## 13. STM32接收解析

视觉响应长度：

| 响应 | 总长度 |
|---|---:|
| `0x99 READY` | 5字节 |
| `0x11/21/31/41 PICK+theta` | 10字节 |
| `0x12/22/32/42 PLACE` | 8字节 |

接收流程：

1. 搜索帧头`0x66`；
2. 读取消息类型；
3. 根据消息类型确定总长度；
4. 等待收齐固定长度；
5. 检查帧尾`0x77`；
6. 重新计算checksum；
7. 用有符号大端`int16_t`解码；
8. 检查机械行程和角度；
9. 全部通过后才更新计划。

payload中可能出现`0x66`或`0x77`，不能把payload中的值误当成新帧头或提前
帧尾。

有符号大端解码示例：

```c
static int16_t decode_i16_be(uint8_t high, uint8_t low)
{
    uint16_t raw = ((uint16_t)high << 8) | low;
    return (int16_t)raw;
}
```

## 14. 超时和安全

建议：

| 阶段 | 超时 |
|---|---:|
| 等待`0x99 READY` | 10 s |
| 等待PICK响应 | 2 s |
| 等待PLACE响应 | 2 s |

同一请求最多重试3次。视觉对重复请求重发相同响应。

安全规则：

- 没收到合法`0x99`：禁止动作；
- `piece_count`不在1～4：禁止动作；
- PICK没有同时收到dx、dy和theta：禁止动作；
- PLACE没有同时收到dx、dy：禁止动作；
- 数值超过机械行程：禁止动作；
- XY未到位：禁止Z下降；
- Z未抬升：禁止XY移动或回中；
- 抓取完成但未回中：禁止请求PLACE；
- 放置完成但未回中：禁止请求下一块PICK；
- 舵机未完成无负载清零：禁止进入下一块；
- 串口超时：机构保持或回到安全高度并停止；
- 任意失败后发送`0x00`清空视觉任务。

## 15. 一次性装机标定

### 15.1 相机内参与A4单应

1. 使用7×7、25 mm圆心距圆点板标定相机内参。
2. 机构处于最高回中位置。
3. 相机看到完整A4四角。
4. 建立去畸变像素到A4毫米的单应矩阵。

相机、最高位置或A4固定位置变化后，需要重新标定单应。

### 15.2 磁铁回中点

1. 机构机械回中，XY编码器清零。
2. 使用细指针或纸面标记确定磁铁中心投影。
3. 测量磁铁中心在黄线顶部坐标中的X/Y。
4. 写入视觉配置：

```text
magnet_home_x_yellow_mm
magnet_home_y_yellow_mm
```

如果后续只发现Y方向固定偏差，也应把X方向实测并记录；X可以实测后配置为
接近0，而不是直接假设永远为0。

### 15.3 编码器和舵机

STM32标定：

```text
X_COUNT_PER_MM
Y_COUNT_PER_MM
X_DIRECTION
Y_DIRECTION
SERVO_DIRECTION
舵机物理0°
舵机物理270°
Z轴抓取高度
Z轴放置高度
```

## 16. 联调顺序

### 阶段一：只测协议

1. STM32发送模式。
2. 检查`0x99`和`piece_count`。
3. 按顺序发送PICK/PLACE请求。
4. 只打印dx、dy、theta，不驱动电机。
5. 重复发送同一命令，确认视觉返回完全相同的数据。

### 阶段二：只测XY

1. 禁止Z下降和磁铁吸附。
2. 使用已知纸面目标。
3. 视觉输出最终dx/dy。
4. STM32直接换算编码器目标。
5. 检查磁铁中心是否到达目标，而不是检查摄像头中心。

### 阶段三：只测舵机

测试：

```text
+30°
-30°
+170°
-170°
```

确认舵机预留角、最终角和纸面旋转方向正确。

### 阶段四：单块完整动作

1. 只执行`0x11/0x12`。
2. 检查抓取、回中、旋转、放置、释放、清零、回中。
3. 不请求下一块。

### 阶段五：完整任务

1. 先完成模式`0x01`固定四片。
2. 再完成模式`0x02`随机白片。
3. 模式`0x03`在扑克求解器实现后再开放。

## 17. 当前视觉代码需要同步修改

本文是双方最终目标合同。当前`26DianSai`代码仍有一部分使用上一版协议语义，
在连接真实STM32前必须完成以下修改：

1. `BoardFrameTransform`从“输出黄线纸面位置”改为“输出磁铁回中点到目标的
   最终运动矢量”；
2. `ControlMovePlan`字段改为`pick_delta_mm/place_delta_mm`语义；
3. 协议解析命令改为`0x11/12/21/22/31/32/41/42`；
4. 新增`0x99 + piece_count` READY响应；
5. PICK响应改为10字节并携带theta；
6. PLACE响应改为8字节且不携带theta；
7. Y改为有符号数，允许向上运动的负值；
8. 会话状态机改为按执行槽请求并支持幂等重发；
9. 更新全部协议、坐标和会话自动化测试；
10. 完成视觉运行入口后再连接真实STM32。

当前2026 STM32源码尚未放入本工程，因此电控端需要按本文实现；源码加入后，
再对帧长度、大小端、符号、checksum、状态顺序和安全条件逐项核对。

## 18. 双方验收清单

### 视觉端

- [ ] `0x01/02/03`触发一次完整规划；
- [ ] READY发送`0x99 + piece_count`；
- [ ] PICK携带最终dx、dy和theta；
- [ ] PLACE只携带最终dx、dy；
- [ ] dx/dy已经补偿摄像头中心和磁铁安装偏移；
- [ ] dx/dy都允许负数；
- [ ] 重复请求不跳片；
- [ ] 最后一块完成后接收`0x00`并清空。

### STM32端

- [ ] 正确解析5/10/8字节视觉响应；
- [ ] dx/dy按有符号大端`int16_t`解码；
- [ ] theta按有符号大端`int16_t`解码；
- [ ] 不再次减黄线原点、摄像头中心或磁铁偏移；
- [ ] PICK阶段提前保存theta并设置舵机预留角；
- [ ] PLACE释放后舵机无负载清零；
- [ ] 每次回中后才发送下一条阶段请求；
- [ ] 严格按照piece_count结束循环；
- [ ] 最后一块回中后发送`0x00`；
- [ ] 超时、越界或机构未到位时禁止Z轴下降。
