# CoordinateMapper 标定与使用说明

## 1. 目标

`CoordinateMapper` 负责把 `PieceDetector` 输出的 OpenCV 像素坐标转换为
横向 A4 平面的毫米坐标：

```text
PieceObservation
    vertices_px
    centroid_px
    grip_point_px
        ↓
CoordinateMapper
        ↓
MetricPieceObservation
    vertices_mm
    centroid_mm
    grip_point_mm
    frame_id = "a4_landscape_top_left_mm"
```

它不负责模板身份、拼图目标、机构坐标、串口或电机控制。

固定坐标约定：

- 横向 A4 尺寸为 `297 mm × 210 mm`；
- 原点位于 A4 左上角；
- X 轴向右；
- Y 轴向下；
- 单位为毫米；
- 相机运行和全部标定图片固定为 `640 × 480`。

## 2. 两类标定

### 2.1 相机内参

使用 `calibration/标定板.jpg` 对应的 `7 × 7` 对称圆点阵：

- 圆心数量：49；
- 圆心间距：25.0 mm；
- 圆点板可以大于 A4；
- 内参标定时不需要放置 A4；
- 相机保持最终使用的分辨率、镜头和对焦状态；
- 移动并倾斜圆点板，不能移动或重新调节相机镜头。

内参标定输出：

```text
camera_matrix
dist_coeffs
rms_px
mean_reprojection_error_px
per_image_errors_px
```

配置保存到：

```text
calibration/configs/camera_intrinsics.yaml
```

### 2.2 最高位 A4 单应

移走圆点板，把黑色 A4 固定在正常工作位置。机构回到黄线中心，相机回到
最高识别位置。

在一张 `640 × 480` 清晰图片中按以下顺序指定四角：

```text
1. 左上
2. 右上
3. 右下
4. 左下
```

四角的 A4 毫米坐标固定为：

```text
(0, 0)
(297, 0)
(297, 210)
(0, 210)
```

程序先使用相机内参对四个像素点去畸变，再计算：

```text
H_undistorted_pixel_to_a4_mm
```

配置保存到：

```text
calibration/configs/a4_highest_center.yaml
```

第一版采用人工指定 A4 四角，不实现自动轮廓检测。相机安装方向由四角对应
关系吸收，不单独配置图像旋转或 X/Y 翻转。

## 3. 内参采图要求

采集 15～25 张有效圆点板图片。每张必须完整检测到 49 个圆心。

图片组合至少覆盖：

- 画面中央；
- 左上、右上、右下、左下；
- 上边、右边、下边、左边；
- 正视；
- 左右倾斜；
- 上下倾斜；
- 两种以上拍摄距离。

拒绝以下图片：

- 缺少圆点；
- 圆点被遮挡；
- 运动模糊；
- 严重反光；
- 分辨率不是 `640 × 480`；
- 相机对焦状态与运行时不同。

圆心检测使用：

```python
cv2.findCirclesGrid(
    gray,
    patternSize=(7, 7),
    flags=(
        cv2.CALIB_CB_SYMMETRIC_GRID
        | cv2.CALIB_CB_CLUSTERING
    ),
)
```

每个圆心的标定物坐标为：

```text
(column × 25.0, row × 25.0, 0.0) mm
```

## 4. 验收标准

### 4.1 相机内参

必须同时满足：

```text
有效图片数 ≥ 15
总体 RMS ≤ 1.0 px
平均单点重投影误差 ≤ 0.5 px
```

单张图片的单点 RMS 超过 `1.0 px` 时，剔除该图片并重新标定。

单张误差使用：

```text
sqrt(mean((u_detected-u_projected)^2
        + (v_detected-v_projected)^2))
```

### 4.2 A4 毫米映射

A4 四角是单应矩阵的输入，不能再作为独立精度证明。需要临时测量并标记至少
五个内部验证点。推荐：

```text
(50.0, 50.0)
(247.0, 50.0)
(148.5, 105.0)
(50.0, 160.0)
(247.0, 160.0)
```

逐点计算：

```text
dx = x_mapped - x_reference
dy = y_mapped - y_reference
distance_error = sqrt(dx^2 + dy^2)
```

必须同时满足：

```text
平均距离误差 ≤ 1.0 mm
最大距离误差 ≤ 2.0 mm
```

## 5. 运行时转换

标定文件中的单应矩阵源坐标域固定为：

```text
source_point_domain = "undistorted_pixel"
```

转换顺序：

```python
undistorted_px = cv2.undistortPoints(
    points_px,
    camera_matrix,
    dist_coeffs,
    P=camera_matrix,
)

points_mm = cv2.perspectiveTransform(
    undistorted_px,
    homography,
)
```

对一块碎片：

1. 映射 `vertices_px` 得到 `vertices_mm`；
2. 映射 `grip_point_px` 得到 `grip_point_mm`；
3. 使用 `vertices_mm` 重新计算多边形质心，得到 `centroid_mm`；
4. 保留原 `instance_id`；
5. 设置 `frame_id="a4_landscape_top_left_mm"`。

不直接转换原像素面积质心作为毫米质心，因为透视变换不保持面积质心关系。

## 6. 离线实拍图四角夹具不是生产标定

`tests/fixtures/real_a4_corners.json` 只用于把三张历史
`1706 × 1279` 实拍图在缩放到 `640 × 480` 后做离线透视校正。它不是相机
内参，也绝不能安装成
`calibration/configs/a4_highest_center.yaml`。

树莓派部署时，必须在最终装机的最高相机位置重新完成内参标定与 A4 四角单应
标定。

## 7. 配置文件

两份 `.yaml` 使用 JSON 兼容的 YAML 子集，可直接阅读，也可以使用 Python
标准库 `json` 加载，不要求树莓派额外安装 PyYAML。

### 7.1 `camera_intrinsics.yaml`

文件必须包含以下固定字段和类型。矩阵数值全部由标定程序写入：

```json
{
  "schema_version": 1,
  "kind": "camera_intrinsics",
  "image_size_px": [640, 480],
  "circle_grid": {
    "type": "symmetric",
    "pattern_size": [7, 7],
    "spacing_mm": 25.0
  },
  "camera_matrix": "3×3有限浮点矩阵",
  "dist_coeffs": "有限浮点向量",
  "quality": {
    "valid_image_count": "正整数",
    "rms_px": "非负有限浮点数",
    "mean_reprojection_error_px": "非负有限浮点数",
    "per_image_errors_px": "非负有限浮点列表"
  }
}
```

### 7.2 `a4_highest_center.yaml`

文件必须包含以下固定字段和类型。像素角点和单应矩阵由标定程序写入：

```json
{
  "schema_version": 1,
  "kind": "a4_plane_mapping",
  "camera_pose_name": "highest_center",
  "frame_id": "a4_landscape_top_left_mm",
  "source_point_domain": "undistorted_pixel",
  "image_size_px": [640, 480],
  "board_size_mm": [297.0, 210.0],
  "corner_order": [
    "top_left",
    "top_right",
    "bottom_right",
    "bottom_left"
  ],
  "raw_image_corners_px": "4×2有限浮点矩阵",
  "undistorted_image_corners_px": "4×2有限浮点矩阵",
  "board_corners_mm": [
    [0.0, 0.0],
    [297.0, 0.0],
    [297.0, 210.0],
    [0.0, 210.0]
  ],
  "homography": "3×3有限可逆浮点矩阵"
}
```

两份配置的分辨率必须一致。

## 7. 现场标定顺序与命令

必须按以下顺序执行：

1. 固定相机、镜头焦点、`640×480` 模式、最高中心位置和 A4 位置；
2. 在不同位置、距离和倾角采集至少 15 张完整圆点阵图片；
3. 运行内参标定，只有程序返回 `0` 才保留输出；
4. 移走尺寸大于 A4 的圆点板；
5. 放回横向 A4 工作面，在最高中心位置拍摄参考图片；
6. 按左上、右上、右下、左下点击 A4 四角；
7. 另行测量并点击至少 5 个 A4 内部验证点；
8. 只有平均误差不超过 `1.0 mm` 且最大误差不超过 `2.0 mm` 才验收。

内参标定：

```bash
/usr/bin/python3 -m calibration.calibrate_intrinsics \
  --images-dir calibration/captures/intrinsics \
  --output calibration/configs/camera_intrinsics.yaml
```

A4 单应标定：

```bash
/usr/bin/python3 -m calibration.calibrate_a4_homography \
  --image calibration/captures/a4_highest_center.jpg \
  --intrinsics calibration/configs/camera_intrinsics.yaml \
  --output calibration/configs/a4_highest_center.yaml
```

验证点文件示例：

```json
{
  "frame_id": "a4_landscape_top_left_mm",
  "points_mm": [
    [50.0, 50.0],
    [247.0, 50.0],
    [148.5, 105.0],
    [50.0, 160.0],
    [247.0, 160.0]
  ]
}
```

独立误差验证：

```bash
/usr/bin/python3 -m calibration.validate_mapping \
  --image calibration/captures/a4_validation.jpg \
  --intrinsics calibration/configs/camera_intrinsics.yaml \
  --plane-mapping calibration/configs/a4_highest_center.yaml \
  --known-points calibration/configs/validation_points.yaml \
  --output calibration/artifacts/mapping_validation.json
```

圆点板比 A4 大不影响内参标定，因为圆点只建立相机成像模型，不定义 A4
原点。A4 原点只由移走圆点板以后点击的 A4 左上角定义。

## 8. 文件布局与版本管理

```text
calibration/
├── README.md
├── 标定板.jpg
├── calibrate_intrinsics.py
├── calibrate_a4_homography.py
├── validate_mapping.py
├── configs/
│   ├── camera_intrinsics.yaml
│   └── a4_highest_center.yaml
└── captures/
    ├── intrinsics/
    └── a4_highest_center/
```

标定程序和验收合格的 YAML 配置纳入 Git。大量原始采图默认忽略，只保留一张
最高位参考图用于检查机构是否发生变化。

当前仓库在实际树莓派相机完成标定前不提供示例 YAML；虚构矩阵不能用于运动
控制。

## 9. 失败规则

配置结构错误属于编程或部署错误，抛出明确的 `ValueError`：

```text
invalid_camera_matrix
invalid_dist_coeffs
invalid_homography
invalid_frame_id
calibration_resolution_mismatch
```

实际映射失败返回原子失败结果，不产生部分毫米观测：

```text
wrong_image_size
point_mapping_failed
mapped_point_outside_a4
mapped_grip_outside_piece
```

不得自动缩放像素、裁剪毫米坐标、猜测相机方向或在映射失败后继续拼图。

## 10. 标定失效条件

出现以下任一情况，必须重新计算最高位 A4 单应矩阵：

- 相机安装位置或角度改变；
- 相机杆弯曲或松动；
- 最高识别位置改变；
- 黑色 A4 位置改变；
- 分辨率改变；
- 重新生成了相机内参。

出现以下任一情况，必须重新拍摄圆点板并计算相机内参：

- 更换相机；
- 更换或调整镜头；
- 改变分辨率；
- 改变对焦状态。
