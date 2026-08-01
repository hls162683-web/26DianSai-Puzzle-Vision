# 固定四块拼图纯几何 V1 设计

日期：2026-07-29
状态：设计已按横向 A4 直接拼接流程确认，可进入实施

## 1. 目标

在不依赖最终相机标定和机构控制的前提下，完成固定四块拼图的纯几何闭环。

输入是四块纸片在 A4 平面毫米坐标系中的观测，输出是每块纸片的固定模板身份、当前位姿、目标位姿、所需旋转角，以及磁铁吸附点应到达的目标位置。

V1 必须清楚回答四个问题：

1. 当前观测是哪一块固定模板；
2. 当前纸片在哪里、朝向如何；
3. 目标纸片应该在哪里、朝向如何；
4. 磁铁从当前吸附点应移动和旋转到哪里。

## 2. V1 范围

### 包含

- 四块固定几何模板；
- 毫米空间中的整块多边形刚体匹配；
- 四块一对一身份的全局分配；
- 当前二维位姿计算；
- 固定 `100 mm × 60 mm` 拼图的目标位姿计算；
- 当前吸附点到目标吸附点的刚体映射；
- 简单、明确的失败结果；
- 合成毫米数据单元测试。

### 不包含

- 像素到 A4 毫米坐标转换；
- 相机内参、畸变和单应性标定；
- 7×7 圆点板检测；
- 未知拼图的边边匹配；
- 一条长边对应多条短边的搜索；
- 碰撞检测和装配顺序；
- STM32 通信和机构动作；
- 尺度误差诊断；
- 最优解与第二名之间的置信度计算；
- 调试图像和配置文件读写。

这些功能不放进 V1。真实高位图像接入将在独立的 `CoordinateMapper` 阶段完成。

## 3. 坐标和角度约定

### A4 坐标系

- `frame_id = "a4_landscape_top_left_mm"`；
- A4 纸横向放置，物理范围为 `297 mm × 210 mm`；
- 原点位于横向 A4 纸左上角；
- X 轴向右；
- Y 轴向下；
- 单位为毫米。
- 黄色分界线位于 `X ≈ 148.5 mm`；
- 初始四块碎片位于黄线左侧，固定目标矩形位于黄线右侧。

### 目标矩形局部坐标系

- 原点位于最终 `100 mm × 60 mm` 目标矩形左上角；
- X 轴向右；
- Y 轴向下；
- 单位为毫米。

### 角度

- `0°` 表示模板在目标矩形局部坐标中的原始方向；
- 正角度表示画面中的顺时针旋转；
- 对外接口使用度；
- 内部三角函数可以使用弧度；
- `delta_theta_deg` 归一化到 `[-180°, 180°)`。

舵机零位、舵机正方向和 PWM 映射不属于本模块。

## 4. 模块结构

```text
piece_vision/
├── metric_types.py
├── fixed_templates.py
├── template_matcher.py
└── fixed_puzzle_solver.py
```

### `metric_types.py`

定义毫米观测、刚体位姿、模板匹配结果和最终放置计划，不执行模板识别。

### `fixed_templates.py`

保存 E 题自备固定四块的精确几何，以及整个目标矩形在 A4 上的放置参数类型。

### `template_matcher.py`

只负责：

- 观测与固定模板的几何配准；
- 固定模板身份分配；
- 当前位姿和拟合误差输出。

它不决定目标矩形放在哪里，也不计算机构动作。

### `fixed_puzzle_solver.py`

组合模板匹配结果和目标矩形放置参数，计算：

- 目标质心；
- 目标角度；
- 旋转增量；
- 当前磁铁吸附点的目标放置位置。

## 5. 核心数据结构

```python
@dataclass(frozen=True)
class MetricPieceObservation:
    instance_id: int
    vertices_mm: np.ndarray
    centroid_mm: tuple[float, float]
    grip_point_mm: tuple[float, float]
    frame_id: str = "a4_landscape_top_left_mm"
```

要求：

- `vertices_mm` 为形状 `(N, 2)` 的有限浮点数组；
- 顶点按图像/A4 坐标中的顺时针连接顺序排列；
- 顶点起点可以不同，匹配器会枚举循环偏移；
- 固定模板模式只接受精确的三顶点或四顶点结果；
- `centroid_mm` 和 `grip_point_mm` 与顶点处于同一坐标系。

```python
@dataclass(frozen=True)
class PieceTemplate:
    template_id: int
    vertices_local_mm: np.ndarray
```

`vertices_local_mm` 直接使用最终目标矩形局部坐标，因此同一份模板既表达纸片形状，也表达它在固定拼图中的目标位置。

```python
@dataclass(frozen=True)
class TargetPlacement:
    origin_xy_mm: tuple[float, float]
    rotation_deg: float = 0.0
    frame_id: str = "a4_landscape_top_left_mm"
```

`origin_xy_mm` 是目标矩形左上角在 A4 坐标系中的位置。它必须由调用方显式传入，V1 不写死最终装机数值。

```python
@dataclass(frozen=True)
class TemplateMatchParams:
    max_fit_rms_mm: float = 2.0
```

V1 只有一个影响接受结果的匹配阈值。参数必须大于零。

```python
@dataclass(frozen=True)
class TemplateMatch:
    instance_id: int
    template_id: int
    current_centroid_mm: tuple[float, float]
    current_theta_deg: float
    fit_rms_mm: float
```

```python
@dataclass(frozen=True)
class TemplateMatchingResult:
    success: bool
    matches: list[TemplateMatch]
    failure_reason: str | None
```

```python
@dataclass(frozen=True)
class PiecePlacementPlan:
    instance_id: int
    template_id: int
    current_centroid_mm: tuple[float, float]
    current_theta_deg: float
    target_centroid_mm: tuple[float, float]
    target_theta_deg: float
    delta_theta_deg: float
    pick_grip_mm: tuple[float, float]
    place_grip_mm: tuple[float, float]
    fit_rms_mm: float
```

```python
@dataclass(frozen=True)
class FixedPuzzleResult:
    success: bool
    plans: list[PiecePlacementPlan]
    failure_reason: str | None
```

成功结果按 `template_id` 升序排列，避免帧内 `instance_id` 顺序影响后续执行。

## 6. 固定四块几何

目标矩形局部坐标中的已知点为：

```text
A = (0, 0)
B = (20, 0)
C = (100, 0)
D = (100, 60)
E = (0, 60)
F = (0, 30)
G = (0, 20)
P = (36, 12)
Q = (76, 42)
```

四个模板的顺时针顶点为：

```text
Piece 1: A, B, P, G
Piece 2: B, C, D
Piece 3: G, P, Q, F
Piece 4: F, Q, D, E
```

V1 不从图片反推这些目标形状，也不运行边边搜索。这些几何尺寸就是自备固定四块的模板真值。

## 7. 模板匹配算法

### 7.1 输入检查

一次匹配要求：

- 恰好四个观测；
- `instance_id` 不重复；
- 所有观测使用相同的 `frame_id`；
- 每个观测的顶点数能对应至少一个固定模板；
- 所有数值有限。

调用方传入的数组形状错误、重复 ID、坐标系混用或非法参数属于编程错误，抛出 `ValueError`。

碎片数量不等于四、顶点数无法匹配或拟合误差过大属于运行时识别失败，返回失败结果。

### 7.2 单个观测与单个模板配准

只有顶点数相同的观测和模板才建立候选。

对于 N 个顶点，枚举观测顶点的 N 种循环偏移。每一种对应关系都求解：

```text
p_current = R_current * p_template + t_current
```

配准只允许二维旋转和平移：

- 不允许镜像；
- 不允许缩放；
- 旋转矩阵必须满足 `det(R) = +1`。

使用二维 Kabsch/Procrustes 刚体配准求 `R_current` 和 `t_current`，并计算所有对应顶点的 RMS：

```text
fit_rms_mm = sqrt(mean(||p_observed - p_fitted||²))
```

循环偏移中 RMS 最小的一项作为该观测—模板组合的代价。

`current_theta_deg` 从 `R_current` 提取。在 X 向右、Y 向下坐标中使用：

```text
theta = atan2(R[1, 0], R[0, 0])
```

得到的正角度在画面中表现为顺时针。

### 7.3 四块全局身份分配

建立四个观测与四个模板之间的代价矩阵。顶点数不一致的组合代价视为无穷大。

枚举四块模板的 24 种一对一分配，选择总 RMS 之和最小的可行分配。

如果：

- 不存在完整的一对一分配；或
- 最优分配中任一纸片的 RMS 大于 `max_fit_rms_mm`；

则整个匹配失败，且不返回部分匹配供机构执行。

V1 不计算最优分配和第二名之间的置信度差。

## 8. 目标位姿与吸附点

模板坐标到当前 A4 观测的变换记为：

```text
T_current
```

目标矩形局部坐标到 A4 坐标的变换由 `TargetPlacement` 给出：

```text
T_target
```

纸片当前状态到目标状态的刚体变换是：

```text
T_delta = T_target * inverse(T_current)
```

### 目标质心

模板局部质心为 `c_template`：

```text
target_centroid = T_target(c_template)
```

### 目标角度

因为模板本身保存在最终拼图方向中：

```text
target_theta_deg = TargetPlacement.rotation_deg
```

### 旋转量

```text
delta_theta_deg =
    wrap(target_theta_deg - current_theta_deg)
```

### 磁铁放置位置

当前紫色吸附点是 `pick_grip_mm`。其目标位置直接由完整刚体变换得到：

```text
place_grip_mm = T_delta(pick_grip_mm)
```

实现时使用质心形式表达同一个刚体变换：

```text
v_current = pick_grip_mm - current_centroid_mm
place_grip_mm =
    target_centroid_mm + R(delta_theta_deg) * v_current
```

这样显式保留紫色吸附点相对纸片质心的偏移，不要求把匹配器内部的平移矩阵
暴露到公共接口。

机构应以 `pick_grip_mm` 作为抓取 XY，以 `place_grip_mm` 作为放置 XY。`target_centroid_mm` 只用于表达和验证纸片目标位姿，不是磁铁直接下爪的位置。

这一计算依赖以下物理假设：

- 磁铁旋转轴经过吸附点；
- 吸附后纸片相对磁铁不滑动；
- 舵机实际旋转量经过独立零位和方向标定；
- A4 到机构坐标的转换在执行边界完成。

## 9. 失败行为

V1 使用简洁字符串表达运行时失败原因：

```text
wrong_piece_count
unmatchable_vertex_count
no_complete_assignment
fit_rms_exceeded
```

失败结果必须满足：

```python
result.success is False
result.plans == []
result.failure_reason is not None
```

成功结果必须满足：

```python
result.success is True
len(result.plans) == 4
result.failure_reason is None
```

机构控制层只允许执行成功结果。

## 10. 公共调用方式

模板匹配器不保存隐藏阈值：

```python
match_result = FixedTemplateMatcher().match(
    observations,
    templates=fixed_e_problem_templates(),
    params=TemplateMatchParams(max_fit_rms_mm=2.0),
)
```

完整固定拼图求解：

```python
result = FixedPuzzleSolver().solve(
    observations,
    templates=fixed_e_problem_templates(),
    target=TargetPlacement(
        origin_xy_mm=(175.0, 75.0),
        rotation_deg=0.0,
    ),
    params=TemplateMatchParams(max_fit_rms_mm=2.0),
)
```

示例中的 `(175.0, 75.0)` 位于黄线右侧且能容纳
`100 mm × 60 mm` 目标矩形，但仍只是接口示例，不代表最终装机值。

## 11. 数据流

V1 当前可独立运行的数据流：

```text
合成 MetricPieceObservation
        ↓
FixedTemplateMatcher
        ↓
TemplateMatchingResult
        ↓
FixedPuzzleSolver + TargetPlacement
        ↓
FixedPuzzleResult
```

后续真实系统的数据流：

```text
小车位于黄线中心且相机处于固定最高观察位
        ↓
PieceDetector
    像素轮廓、质心、吸附点
        ↓
CoordinateMapper
    H_image_to_A4
        ↓
MetricPieceObservation
        ↓
FixedPuzzleSolver
        ↓
四条 PiecePlacementPlan
        ↓
BoardToMachineMapper
        ↓
机构控制
```

真实运行采用一次全局识别、一次全局规划和直接拼接：

1. 小车在黄线中心回零，相机位于固定最高观察位；
2. 相机在该固定位置取得若干稳定帧，并完成一次全局识别阶段；
3. 在任何机构移动之前，完成四块身份、当前位姿、目标位姿和搬运量计算；
4. 机构开始移动后，相机画面不再用于重新计算 A4 坐标；
5. 四块依次从左侧直接搬到右侧最终位置，不经过临时放置区；
6. 每块是否完成由 STM32 动作完成应答确认；
7. 任一动作失败时立即停止，不继续执行后续碎片；
8. 四块全部完成后，机构回到黄线中心最高位进行一次最终视觉复核；
9. V1 最终复核只报告成功或失败，不执行自动纠偏。

这里的“一次识别”表示只有一个机构静止的全局观察阶段，不要求算法只使用
单个曝光帧；“一次规划”表示四条计划都在第一次机构移动之前生成，不表示
四条串口指令必须一次发送。

V1 求解器只产生几何计划，不实现 STM32 状态机、串口序列化或最终复核算法。

### 搬运指令的语义边界

每个 `PiecePlacementPlan` 可在执行边界映射为逻辑搬运指令：

```python
MovePieceCommand(
    command_id=...,
    template_id=...,
    pick_x_mm=plan.pick_grip_mm[0],
    pick_y_mm=plan.pick_grip_mm[1],
    place_x_mm=plan.place_grip_mm[0],
    place_y_mm=plan.place_grip_mm[1],
    delta_theta_deg=plan.delta_theta_deg,
)
```

这些字段统一在 `a4_landscape_top_left_mm` 中解释：

- `pick_x_mm, pick_y_mm` 是磁铁旋转轴当前应到达的绝对 A4 坐标；
- `place_x_mm, place_y_mm` 是旋转后的同一吸附点在最终拼图中的绝对 A4 坐标；
- `delta_theta_deg` 是纸片在 A4 平面中的带符号旋转量；
- 正角度表示从相机俯视时顺时针，负角度表示逆时针；
- `template_id` 表示固定模板身份，不代替通信序号；
- `command_id` 用于机构完成应答，不参与几何求解。

视觉端不发送 OpenCV 像素坐标、质心下爪坐标、编码器计数或舵机 PWM。
编码器原点、轴方向和 A4 左上角之间的固定变换由
`BoardToMachineMapper` 或 STM32 机构标定层负责。

### 单块机构动作语义

每块按以下顺序执行：

1. 舵机在磁铁未吸附时预定位；
2. 磁铁旋转轴移动到 `pick_x_mm, pick_y_mm`；
3. Z 轴下降，电磁铁吸附，Z 轴抬升；
4. 小车回到或经过黄线中心的安全旋转位置；
5. 舵机完成纸片旋转；
6. 磁铁旋转轴移动到 `place_x_mm, place_y_mm`；
7. Z 轴下降，电磁铁释放，Z 轴抬升；
8. 舵机显式回到 `0°`；
9. STM32 返回当前 `command_id` 的完成应答。

只有收到完成应答，树莓派才把该命令标记为已完成。该标记表示机构动作完成，
不表示视觉已经确认拼接正确。

### 舵机执行约定

磁铁舵机有效绝对范围为 `0°～270°`，每块释放后显式回到同一个 `0°`
基准。视觉求解器仍只输出规范化到 `[-180°, 180°)` 的
`delta_theta_deg`，不直接输出舵机绝对角。

STM32 先通过装机标定确定 `servo_direction ∈ {+1, -1}`：

```text
delta_servo = servo_direction * delta_theta_deg
```

其中 `servo_direction = +1` 表示舵机角度增加会使纸片从相机俯视时
顺时针旋转，否则取 `-1`。

为了让正负旋转都不越过 `0°～270°`，舵机在磁铁未吸附时预定位：

```text
delta_servo >= 0:
    servo_start = 0°
    servo_end = delta_servo

delta_servo < 0:
    servo_start = 270°
    servo_end = 270° + delta_servo
```

随后执行吸附、抬升、从 `servo_start` 转到 `servo_end`、放置、释放，
最后显式回到 `0°`。正常动作不得依赖越界后的自动归零行为。

## 12. 7×7 圆点板的后续位置

`calibration/标定板.jpg` 对应 7×7 对称圆点阵，点中心间距为 25 mm。它将在独立标定阶段用于：

1. 多张不同姿态图像计算相机内参和畸变；
2. 最高观察位建立图像到 A4 毫米坐标的映射；
3. 验证 A4 平面上的毫米重投影误差。

对称 7×7 圆点阵存在 90°/180°方向歧义，因此建立高位映射时必须记录明确的 A4 方向锚点，不能只依赖 `findCirclesGrid` 返回顺序猜测纸张方向。

标定不使用单块纸片的 `solvePnP`，也不向模板匹配器传递纸片 YPR。

## 13. 测试标准

### 数据结构与校验

- 非法数组形状、NaN、重复 ID 和非法阈值抛出明确的 `ValueError`；
- 不是四个观测时返回失败且计划为空；
- 顶点数无法形成完整分配时返回失败。

### 模板匹配

- 四个模板原位输入时身份全部正确；
- 每块施加不同的已知旋转和平移后，身份和当前角度正确；
- 观测顺序任意打乱后，结果仍按 `template_id` 排序；
- 顶点循环起点改变后，匹配结果不变；
- 镜像数据不能被当作合法刚体匹配；
- 顶点噪声在阈值内时成功；
- 顶点误差超过阈值时整次失败。

### 目标与吸附点

- 目标矩形无旋转时，四块目标质心与已知几何一致；
- 目标矩形整体旋转和平移时，四块目标位姿同步变化；
- `delta_theta_deg` 正确归一化到 `[-180°, 180°)`；
- 偏离质心的吸附点经 `T_delta` 后落在正确目标位置；
- 质心、吸附点和目标位姿不因 `instance_id` 排序变化而改变。

### 回归

- 现有 `PieceDetector` 测试保持通过；
- V1 不修改现有检测参数和像素输出语义。

## 14. 完成标准

以下条件同时满足即认为固定四块纯几何 V1 完成：

1. 四个新模块职责与本设计一致；
2. 合成数据能覆盖随机顺序、旋转和平移；
3. 正确输出四个模板身份、当前位姿和目标位姿；
4. 正确输出每块的 `delta_theta_deg` 和 `place_grip_mm`；
5. 不可靠输入不会产生任何可执行计划；
6. 新旧测试全部通过；
7. 模块不依赖相机、OpenCV 图像或机构代码。
