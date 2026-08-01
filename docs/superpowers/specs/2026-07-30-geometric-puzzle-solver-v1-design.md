# GeometricPuzzleSolver V1 设计规格

日期：2026-07-30  
状态：待实施  
适用模式：`PuzzleMode.UNKNOWN_WHITE`（串口/网页模式 `0x02`）

## 1. 目标

在现有毫米坐标链路中增加一个未知白色碎片求解器：

```text
PieceDetector
    -> CoordinateMapper
    -> MetricPieceObservation
    -> GeometricPuzzleSolver
    -> PiecePlacementPlan
    -> PuzzleSession / UART
```

求解器根据 1～4 块未知碎片的轮廓，自动恢复一个符合赛题尺寸的矩形，并为每块碎片生成一次抓取、旋转和直接放置所需的计划。

V1 优先保证核心语义清晰、代码容易修改。参考开源实现的完整边匹配思路，但不复制或嵌入其工程代码。

## 2. 范围

### 2.1 V1 支持

- 1～4 块未知碎片；
- 每块 3～5 条边；
- 凸多边形；
- 整条边与整条边的匹配；
- 纯白碎片的几何拼接；
- 刚体平移和旋转；
- 目标矩形长边 `90～120 mm`；
- 目标矩形短边 `50～90 mm`；
- 目标矩形长边平行于 A4 的 Y 轴；
- 一次识别、一次求解、缓存全部搬运计划；
- 黑底白纸 3/4/5 离线实拍验证。

### 2.2 V1 不支持

- 凹多边形；
- T 形交汇或一条边只匹配另一条边的一部分；
- 扑克牌纹理接缝；
- 缩放、镜像或改变碎片形状；
- 抓取后的重新识别和闭环纠偏；
- 自动改变算法或多级补救策略；
- 复杂的位姿图优化和非线性优化。

模式 `0x01` 继续使用 `FixedPuzzleSolver`。模式 `0x03` 保持未实现，后续在几何候选之上增加纹理评分。

## 3. 坐标与角度

求解器只接受：

```text
frame_id = "a4_landscape_top_left_mm"
```

坐标定义：

- 原点：横向 A4 左上角；
- X：沿 A4 长边向右，范围 `0～297 mm`；
- Y：沿 A4 短边向下，范围 `0～210 mm`；
- 黄线：`X = 148.5 mm`；
- 目标区域：A4 右半区；
- 正角度：在当前 X 向右、Y 向下坐标中，画面上看为顺时针；
- `delta_theta_deg` 归一化到 `[-180, 180)`。

像素坐标、相机安装方向、畸变和单应矩阵均由 `CoordinateMapper` 处理，不进入求解器。

## 4. 公共接口

```python
@dataclass(frozen=True)
class GeometricTarget:
    center_xy_mm: tuple[float, float] = (222.75, 105.0)
    long_axis: TargetAxis = TargetAxis.Y
    frame_id: str = "a4_landscape_top_left_mm"


@dataclass(frozen=True)
class GeometricSolverParams:
    edge_length_abs_tolerance_mm: float = 2.5
    edge_length_relative_tolerance: float = 0.055
    max_search_states: int = 40000
    max_pair_overlap_mm2: float = 80.0
    min_rectangle_fill_ratio: float = 0.90
    dimension_tolerance_mm: float = 5.0
    placement_clearance_mm: float = 3.0


@dataclass
class GeometricPuzzleResult:
    success: bool
    plans: list[PiecePlacementPlan]
    inferred_size_mm: tuple[float, float] | None
    failure_reason: str | None


class GeometricPuzzleSolver:
    def solve(
        self,
        observations: Sequence[MetricPieceObservation],
        *,
        target: GeometricTarget,
        params: GeometricSolverParams | None = None,
    ) -> GeometricPuzzleResult:
        ...
```

`params=None` 等价于 `GeometricSolverParams()`。所有影响求解结果的阈值必须在参数对象中出现，求解器内部不保留隐藏阈值。

## 5. 内部模块

实现按职责拆分为小模块：

```text
piece_vision/geometric_solver/
├── __init__.py
├── types.py
├── edges.py
├── transforms.py
├── search.py
├── validation.py
└── solver.py
```

- `types.py`：参数、目标、内部边和结果数据；
- `edges.py`：轮廓规范化、边提取和边长候选；
- `transforms.py`：二维刚体旋转、平移和角度归一化；
- `search.py`：最多四块碎片的确定性回溯；
- `validation.py`：重叠、尺寸和矩形填充率；
- `solver.py`：组织数据流并生成 `PiecePlacementPlan`。

模块均为纯算法，不显示窗口、不读取文件、不访问相机和串口。

## 6. 求解算法

### 6.1 输入整理

对每个 `MetricPieceObservation`：

1. 验证 `frame_id` 一致；
2. 验证顶点数为 3～5；
3. 验证轮廓为凸多边形；
4. 统一顶点绕行方向；
5. 以碎片质心建立一次求解内使用的局部坐标；
6. 提取每条边的端点、长度、所属碎片和边编号。

未知碎片没有永久模板零度。一次规划中把识别到的当前姿态定义为该碎片的临时 `0°`。

### 6.2 候选边

不同碎片的两条边满足下式时成为候选：

```text
abs(length_a - length_b)
    <= max(
        edge_length_abs_tolerance_mm,
        edge_length_relative_tolerance * min(length_a, length_b)
    )
```

默认值参考已验证的开源仿真实现：

```text
绝对误差：2.5 mm
相对误差：5.5%
```

匹配时必须反向对应：

```text
A.start <-> B.end
A.end   <-> B.start
```

只计算旋转和平移，不缩放边长。长度误差保留为候选质量差异。

### 6.3 回溯搜索

第一块碎片固定为临时根：

1. 从已经放置的碎片中选择一条未使用边；
2. 从未放置碎片中选择一条长度允许的边；
3. 将新边反向刚体对齐到已放置边；
4. 若新碎片与已有碎片的成对重叠超过限制，立即剪枝；
5. 标记两条边已使用，继续加入下一块；
6. 放入全部碎片后验证矩形。

每条边最多使用一次。搜索状态达到 `max_search_states` 后停止扩展，不引入并发和随机搜索。

### 6.4 矩形验证

对完整候选：

1. 使用 `cv2.minAreaRect()` 计算最小外接矩形；
2. 将两条边排序为 `long_side` 和 `short_side`；
3. 尺寸必须处于赛题范围加 `dimension_tolerance_mm` 的检测余量内；
4. 使用 `cv2.intersectConvexConvex()` 计算成对重叠；
5. 计算：

```text
effective_piece_area = sum(piece_area) - overlap_area
fill_ratio = effective_piece_area / rectangle_area
```

6. `fill_ratio` 必须不小于 `min_rectangle_fill_ratio`。

候选排序只使用可解释的顺序：

1. 填充率更高；
2. 重叠面积更小；
3. 匹配边长度残差更小；
4. 碎片编号和边编号字典序更小。

不使用不可解释的综合学习模型或大量权重。

## 7. 目标位姿

选出无缝候选后：

1. 整体旋转，使矩形长边平行于 A4 的 Y 轴；
2. 比较相差 `180°` 的两个合法方向；
3. 选择所有碎片 `abs(delta_theta_deg)` 总和更小的方向；
4. 整体平移，使矩形中心位于 `(222.75, 105.0) mm`；
5. 各碎片沿“矩形中心指向碎片质心”的方向最多外移 `placement_clearance_mm`；
6. 统一校正整体偏移，使布局中心保持在目标中心；
7. 检查目标碎片位于 A4 右半区和 A4 边界内，且没有不可接受重叠；
8. 检查原匹配边的对应端点距离均不超过赛题要求的 `20 mm`。

V1 只尝试配置的一次间隙，不执行 `3 -> 2 -> 1 -> 0 mm` 等自动补救。

## 8. 吸附点和搬运计划

对每块碎片：

```text
pick_grip_mm = observation.grip_point_mm

current_grip_offset
    = pick_grip_mm - current_centroid_mm

place_grip_mm
    = target_centroid_mm
    + R(delta_theta_deg) * current_grip_offset
```

生成：

- `pick_grip_mm`：当前磁铁吸附位置；
- `place_grip_mm`：完成旋转后，同一物理吸附点的目标位置；
- `delta_theta_deg`：舵机相对旋转角；
- `target_centroid_mm`：用于调试和绘图，不直接替代吸附点。

模式 `0x02` 继续复用现有 `PiecePlacementPlan`：

- `instance_id` 保留检测帧内编号；
- `template_id` 暂时设为 `instance_id`，仅为兼容公共结果类型，不代表固定模板身份；
- `current_theta_deg = 0`；
- `target_theta_deg = delta_theta_deg`；
- `fit_rms_mm` 保存本碎片参与匹配边的平均长度残差，没有匹配边的单片情况为 `0`。

计划按目标质心 `(y, x)` 排序，作为确定性的搬运顺序。UART 协议不发送碎片编号，只发送抓取/放置坐标和旋转量。

## 9. 失败策略

公共失败保持简单：

```text
failure_reason = "no_solution"
```

非法 API 参数仍使用 `ValueError` 指明字段。正常图像中识别数量、几何形状、搜索结果或目标布局不满足要求时，统一返回 `no_solution`，由测试结果决定后续替换或改进哪个小模块。

运行时继续保持静默错误协议，不新增 UART 错误返回包。

## 10. PlannerRouter 集成

`PlannerRouter` 注入两个求解器：

```text
FIXED_FOUR     -> FixedPuzzleSolver
UNKNOWN_WHITE -> GeometricPuzzleSolver
UNKNOWN_POKER -> mode_not_implemented
```

三种模式共享：

- `PieceDetector`；
- `CoordinateMapper`；
- `PiecePlacementPlan`；
- `PuzzleSession`；
- 当前 UART 协议。

模式切换时完成一次检测和全部规划，随后 `0x10`/`0x11` 只读取缓存计划。机械运动期间不重新识别。

## 11. 可视化

求解器本身不绘图。调试 Demo 或网页根据：

- 原始 `MetricPieceObservation.vertices_mm`；
- `delta_theta_deg`；
- `target_centroid_mm`；
- `pick_grip_mm`；
- `place_grip_mm`；

重建并绘制：

- 当前碎片轮廓；
- 匹配后的理想矩形；
- 加入间隙后的目标轮廓；
- 抓取点、放置点和旋转角；
- 搬运顺序。

不新增 Tkinter 上位机。树莓派网页是唯一实时调试界面，且网页关闭不影响算法、相机和串口。

## 12. 测试

### 12.1 纯几何单元测试

- 1、2、3、4 块凸多边形均能恢复矩形；
- 输入碎片经过随机平移和旋转后，结果不变；
- 不允许镜像和缩放；
- 边长容差边界；
- 重叠候选被排除；
- 填充率不足被排除；
- 长短边尺寸范围；
- 搜索状态上限；
- 结果确定性；
- 最终矩形长边平行 Y；
- 目标中心位于 `(222.75, 105.0)`；
- 吸附点偏移正确随碎片旋转；
- 输出角度在 `[-180, 180)`；
- 目标碎片位于 A4 右半区内。

### 12.2 上游回归

- `PieceDetector` 现有测试继续通过；
- `CoordinateMapper` 现有测试继续通过；
- `FixedPuzzleSolver` 模式 `0x01` 行为不变；
- 模式 `0x03` 仍明确返回未实现；
- UART 编解码不变；
- 完整测试套件不得出现回归。

### 12.3 黑底白纸 3/4/5

三张图片均为 `1706 × 1279`，不是树莓派正式运行的 `640 × 480` 标定分辨率。仓库当前也没有生成好的生产标定配置。

离线验证为每张图片保存独立的 A4 四角测试标注，生成仅属于该图片的测试单应矩阵：

```text
黑底白纸3.jpg -> test homography 3
黑底白纸4.jpg -> test homography 4
黑底白纸5.jpg -> test homography 5
```

这些配置只放在测试夹具中，不作为树莓派生产标定文件。

每张图验证：

1. `PieceDetector` 检出恰好四块；
2. `CoordinateMapper` 输出合理毫米轮廓；
3. `GeometricPuzzleSolver` 返回四条计划；
4. 输出可视化拼接图和 JSON；
5. 人工确认目标为矩形、长边沿 Y、位于右半区；
6. 记录求解耗时；搜索上限通过独立单元测试验证。

树莓派正式部署前仍需在最终最高位置、最终 `640 × 480` 摄像头配置下重新生成正式标定文件。

## 13. 开源参考边界

参考项目：

- `lvreng/puzzle-vision-simulator`：候选边、邻接组合和布局评分思路；
- `linsen06/2026diansaikaiyuanqingdane`：完整边反向对齐、最多四块回溯、矩形面积评分和吸附点刚体变换。

Gitee 项目采用 AFL-3.0。V1 只参考公开算法思想和默认阈值，在本项目既有类型、坐标系和模块边界内独立实现，不复制其视觉、仿真界面、坐标换算和通信代码。

## 14. 完成标准

- 模式 `0x02` 经过现有 `PieceDetector -> CoordinateMapper` 链路调用新求解器；
- 合成 1～4 块测试通过；
- 黑底白纸 3/4/5 均产出四块直接搬运计划和可视化结果；
- 模式 `0x01`、UART 和现有回归测试全部通过；
- 求解代码按职责拆分，无隐藏阈值；
- 未引入额外运行时依赖；
- 未实现模式 `0x03`、凹片和 T 形匹配。
