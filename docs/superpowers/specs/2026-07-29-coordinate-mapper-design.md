# CoordinateMapper V1 设计

日期：2026-07-29
状态：设计已确认，可进入测试驱动实施

## 1. 目标

在不连接实时摄像头、STM32 或机构控制的前提下，建立从
`PieceObservation` 像素几何到 `MetricPieceObservation` 横向 A4
毫米几何的稳定边界。

V1 使用：

- `640 × 480` 图像；
- `7 × 7` 对称圆点阵；
- `25.0 mm` 圆心间距；
- 圆点板多姿态图片计算相机内参；
- 固定最高识别位置的 A4 四角计算平面单应矩阵。

## 2. 范围

### 包含

- 相机内参和畸变数据类型；
- 最高位 A4 单应数据类型；
- 两份 YAML 配置的保存和加载；
- 像素点批量去畸变；
- 无畸变像素到 A4 毫米的单应变换；
- `PieceObservation` 到 `MetricPieceObservation` 的原子转换；
- 7×7 圆点板离线内参标定；
- 最高位 A4 四角离线单应标定；
- 独立毫米验证点误差报告；
- 合成数据和保存图片测试。

### 不包含

- 实时摄像头采集；
- Transport Vision 网页集成；
- 自动检测 A4 四角；
- 自动修正相机或 A4 位姿变化；
- 模板身份和拼图求解；
- A4 到机构坐标转换；
- 串口、STM32、编码器、舵机和电磁铁控制。

## 3. 坐标域

### 原始像素坐标

- 原点为图像左上角；
- U 向右；
- V 向下；
- 分辨率固定为 `640 × 480`。

### 无畸变像素坐标

由以下操作得到：

```python
cv2.undistortPoints(
    points_px,
    camera_matrix,
    dist_coeffs,
    P=camera_matrix,
)
```

因为指定 `P=camera_matrix`，输出仍使用像素单位。

### A4 毫米坐标

- `frame_id="a4_landscape_top_left_mm"`；
- 原点为横向 A4 左上角；
- X 向右；
- Y 向下；
- 有效物理区域为 `297 mm × 210 mm`。

单应矩阵固定表示：

```text
undistorted_pixel -> a4_landscape_top_left_mm
```

## 4. 公共数据类型

```python
@dataclass(frozen=True)
class CameraIntrinsics:
    image_size_px: tuple[int, int]
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    pattern_size: tuple[int, int]
    spacing_mm: float
    rms_px: float
    mean_reprojection_error_px: float
    per_image_errors_px: np.ndarray
    valid_image_count: int
```

```python
@dataclass(frozen=True)
class A4PlaneMapping:
    image_size_px: tuple[int, int]
    board_size_mm: tuple[float, float]
    homography: np.ndarray
    raw_image_corners_px: np.ndarray
    undistorted_image_corners_px: np.ndarray
    board_corners_mm: np.ndarray
    camera_pose_name: str
    source_point_domain: str
    frame_id: str
```

```python
@dataclass(frozen=True)
class CoordinateCalibration:
    intrinsics: CameraIntrinsics
    plane_mapping: A4PlaneMapping
```

```python
@dataclass(frozen=True)
class CoordinateMappingResult:
    success: bool
    observations: list[MetricPieceObservation]
    failure_reason: str | None
```

`image_size_px` 的顺序固定为 `(width, height)`，`board_size_mm` 的顺序
固定为 `(width, height)`。数组字段必须复制为有限的只读 `float64`
数组。相机矩阵和单应矩阵必须为 `3 × 3`。单应矩阵必须可逆。两份配置的
分辨率必须一致且等于 `640 × 480`，A4 尺寸必须等于
`(297.0, 210.0)`。

## 5. 公共接口

`CoordinateMapper` 不保存隐藏配置：

```python
class CoordinateMapper:
    def map_points(
        self,
        points_px: np.ndarray,
        *,
        calibration: CoordinateCalibration,
    ) -> np.ndarray:
        ...

    def map_pieces(
        self,
        pieces: Sequence[PieceObservation],
        *,
        image_size_px: tuple[int, int],
        calibration: CoordinateCalibration,
    ) -> CoordinateMappingResult:
        ...
```

`map_points` 是低层批量转换接口，输入和输出形状均为 `(N, 2)`。

`map_pieces`：

1. 验证实际图像、内参和单应配置均为 `640 × 480`；
2. 映射每块的 `vertices_px`；
3. 映射每块的 `grip_point_px`；
4. 使用毫米顶点重新计算多边形质心；
5. 保留 `instance_id`；
6. 设置统一 `frame_id`；
7. 任一碎片失败时返回空列表，不返回部分结果。

原 `centroid_px` 不直接映射为 `centroid_mm`，因为一般透视变换不保持面积
质心。

## 6. 配置文件

使用两份配置，因为相机内参与最高位单应的有效期不同：

```text
calibration/configs/camera_intrinsics.yaml
calibration/configs/a4_highest_center.yaml
```

内参配置必须记录：

- schema 版本；
- 图像尺寸；
- 圆点板类型、行列和间距；
- 相机矩阵；
- 畸变系数；
- 有效图片数量；
- 总体 RMS；
- 平均和逐图单点重投影误差。

A4 单应配置必须记录：

- schema 版本；
- `camera_pose_name="highest_center"`；
- `frame_id="a4_landscape_top_left_mm"`；
- `source_point_domain="undistorted_pixel"`；
- 图像尺寸；
- A4 物理尺寸；
- 固定四角顺序；
- 原始和去畸变四角像素；
- A4 四角毫米坐标；
- 3×3 单应矩阵。

实际矩阵只能由标定程序生成，不能使用示例数值代替真实标定。

## 7. 离线标定程序

### `calibrate_intrinsics.py`

输入：

- 一个圆点板图片目录；
- 固定模式 `(7, 7)`；
- 固定间距 `25.0 mm`；
- 固定图像尺寸 `640 × 480`。

行为：

- 检测全部 49 个圆心；
- 拒绝尺寸不一致或检测不完整的图片；
- 使用 `cv2.calibrateCamera`；
- 使用单点 RMS 定义计算逐图误差；
- 报告并保存标定结果；
- 不负责调用实时摄像头。

### `calibrate_a4_homography.py`

输入：

- 一张固定最高位 A4 图片；
- 内参配置；
- 人工按左上、右上、右下、左下指定的四个角。

行为：

- 显示并编号四个点击点；
- 用户确认顺序后才计算；
- 对点击点去畸变；
- 映射到 `(0,0)、(297,0)、(297,210)、(0,210)`；
- 保存原始角点、去畸变角点和单应矩阵；
- 不实现自动 A4 轮廓检测。

### `validate_mapping.py`

输入：

- 一张最高位验证图片；
- 两份标定配置；
- 至少五个已知 A4 毫米位置；
- 按已知位置顺序人工指定的像素点。

输出：

- 每个点的映射坐标；
- `dx`、`dy` 和欧氏距离误差；
- 平均距离误差；
- 最大距离误差；
- 是否达到 V1 验收标准。

## 8. 失败行为

配置或调用错误抛出 `ValueError`，消息必须指出具体字段：

```text
invalid_camera_matrix
invalid_dist_coeffs
invalid_homography
invalid_frame_id
calibration_resolution_mismatch
```

运行时映射失败返回：

```text
wrong_image_size
point_mapping_failed
mapped_point_outside_a4
mapped_grip_outside_piece
```

失败结果必须满足：

```python
result.success is False
result.observations == []
result.failure_reason is not None
```

不得自动缩放、裁剪、翻转或继续输出部分计划。

## 9. 验收标准

相机内参：

```text
有效圆点板图片数 ≥ 15
总体 RMS ≤ 1.0 px
平均单点重投影误差 ≤ 0.5 px
```

单张图片单点 RMS 超过 `1.0 px` 时，剔除并重新标定。

A4 毫米映射使用至少五个独立内部点：

```text
平均距离误差 ≤ 1.0 mm
最大距离误差 ≤ 2.0 mm
```

## 10. 测试

### 数据类型与配置

- 数组形状、有限性、只读性和复制语义；
- 相机矩阵、畸变系数和单应矩阵校验；
- 单应矩阵不可逆时拒绝；
- frame、坐标域和分辨率不一致时拒绝；
- YAML 保存和加载往返不改变数值。

### 坐标转换

- 恒等和已知单应矩阵；
- 零畸变和合成已知畸变；
- 批量点顺序和形状；
- 顶点与吸附点映射；
- 毫米多边形质心重算；
- `instance_id` 保留；
- 越界点拒绝；
- 映射后吸附点不在纸片内部时拒绝；
- 任一碎片失败时不返回部分观测。

### 标定工具

- `calibration/标定板.jpg` 检测出 49 个圆心；
- 不完整圆点阵拒绝；
- 混合图像尺寸拒绝；
- 四角顺序固定；
- 误差统计公式正确；
- 配置文件能够由公共加载器重新读取。

## 11. Git 与部署

纳入 Git：

- `calibration/README.md`；
- `calibration/标定板.jpg`；
- 标定程序；
- 验收合格的两份 YAML；
- 一张最高位参考图。

默认忽略大量原始采图。树莓派从 GitHub 拉取代码和验收合格的 YAML 后，可以
直接构造 `CoordinateCalibration`。如果树莓派上的分辨率、相机安装或 A4
位置与生成 YAML 时不一致，系统必须拒绝运行而不是复用旧配置。

## 12. 标定失效条件

必须重新计算最高位 A4 单应：

- 相机位置或角度变化；
- 相机杆弯曲或松动；
- 最高识别位置变化；
- A4 位置变化；
- 分辨率变化；
- 内参变化。

必须重新计算相机内参：

- 相机或镜头更换；
- 镜头调节；
- 分辨率变化；
- 对焦状态变化。
