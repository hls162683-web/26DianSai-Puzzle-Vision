#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
未知形状拼图视觉识别（2~4片，单片3~5条边）

功能：
1. 从红色背景上自动检测带白色/彩色花纹的碎片；
2. 输出碎片数量、中心坐标、多边形顶点和边数；
3. 不依赖固定碎片模板，通过“矩形外边约束 + 边对齐 + 无重叠波束搜索”
   在图像下半区域规划矩形拼接；
4. 输出每片碎片中心的 dx、dy、像素移动距离和旋转角；
5. 保存识别图、拼接规划图、预览图、JSON和CSV。

坐标系：图像左上角为(0,0)，x向右，y向下。
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np


# ============================================================
# 固定配置：只需修改这里
# ============================================================

IMAGE_PATH = Path(r"E:\桌面\electric\2.jpg")
OUTPUT_DIR = IMAGE_PATH.parent / "output_unknown"

# 上、下区域分界。碎片初始位于分界线上方，目标矩形放在下方。
SPLIT_RATIO = 0.52

# 赛题现场碎片数量不大于4片。
MAX_PIECES = 5
MIN_PIECES = 3

# 检测参数
CANNY_LOW = 28
CANNY_HIGH = 105
MIN_COMPONENT_AREA_RATIO = 0.0015
POLYGON_EPSILON_RATIO = 0.010

# 未知形状拼接搜索参数
BEAM_WIDTH = 900
EDGE_ANGLE_TOLERANCE_DEG = 13.0
MIN_EDGE_OVERLAP_RATIO = 0.22
MAX_PAIR_OVERLAP_RATIO = 0.004

# 目标放置参数
TARGET_MARGIN_PX = 55


# ============================================================
# 数据结构
# ============================================================

@dataclass
class Piece:
    piece_id: int
    hull: np.ndarray             # OpenCV轮廓：(N,1,2)
    polygon: np.ndarray          # 多边形顶点：(M,2)
    center: np.ndarray           # 源中心：(2,)
    area: float
    vertex_count: int


@dataclass
class SearchState:
    placed_polygons: Dict[int, np.ndarray]
    transforms: Dict[int, np.ndarray]
    score: float
    contacts: List[dict]


# ============================================================
# 图像读写（兼容Windows中文路径）
# ============================================================

def imread_unicode(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"找不到图片：{path}")
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"OpenCV无法读取图片：{path}")
    return image


def imwrite_unicode(path: Path, image: np.ndarray) -> None:
    suffix = path.suffix if path.suffix else ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise RuntimeError(f"图片编码失败：{path}")
    encoded.tofile(str(path))


# ============================================================
# 基础几何
# ============================================================

def polygon_signed_area(points: np.ndarray) -> float:
    p = np.asarray(points, dtype=np.float64)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def order_polygon(points: np.ndarray) -> np.ndarray:
    """按中心极角排序，保证所有多边形顶点方向一致。"""
    p = np.asarray(points, dtype=np.float64)
    center = p.mean(axis=0)
    angle = np.arctan2(p[:, 1] - center[1], p[:, 0] - center[0])
    p = p[np.argsort(angle)]
    if polygon_signed_area(p) < 0:
        p = p[::-1]
    return p


def polygon_area(points: np.ndarray) -> float:
    return abs(float(cv2.contourArea(np.asarray(points, np.float32))))


def polygon_center(points: np.ndarray) -> np.ndarray:
    contour = np.asarray(points, np.float32).reshape(-1, 1, 2)
    m = cv2.moments(contour)
    if abs(m["m00"]) < 1e-9:
        return np.asarray(points, np.float64).mean(axis=0)
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]], dtype=np.float64)


def apply_transform(matrix: np.ndarray, points: np.ndarray | Sequence[float]) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    single = p.ndim == 1
    p = p.reshape(-1, 2)
    result = (matrix[:2, :2] @ p.T).T + matrix[:2, 2]
    return result[0] if single else result


def rotation_matrix_about_center(
    polygon: np.ndarray,
    angle_deg: float,
    target_center: np.ndarray,
) -> np.ndarray:
    source_center = np.asarray(polygon, np.float64).mean(axis=0)
    angle = math.radians(angle_deg)
    c, s = math.cos(angle), math.sin(angle)
    r = np.array([[c, -s], [s, c]], dtype=np.float64)
    h = np.eye(3, dtype=np.float64)
    h[:2, :2] = r
    h[:2, 2] = np.asarray(target_center, np.float64) - r @ source_center
    return h


def translation_matrix(dx: float, dy: float) -> np.ndarray:
    h = np.eye(3, dtype=np.float64)
    h[0, 2] = dx
    h[1, 2] = dy
    return h


def rotation_deg_from_transform(matrix: np.ndarray) -> float:
    angle = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
    while angle <= -180.0:
        angle += 360.0
    while angle > 180.0:
        angle -= 360.0
    return angle


def rigid_align_edge_mode(
    source_start: np.ndarray,
    source_end: np.ndarray,
    target_start: np.ndarray,
    target_end: np.ndarray,
    mode: str,
) -> np.ndarray:
    """
    将源边反向贴合目标边，支持：
    - midpoint：中点对齐，适用于整边匹配；
    - end1：源起点贴到目标终点，适用于短边贴长边的一端；
    - end0：源终点贴到目标起点，适用于短边贴长边的另一端。
    """
    s0 = np.asarray(source_start, np.float64)
    s1 = np.asarray(source_end, np.float64)
    t0 = np.asarray(target_start, np.float64)
    t1 = np.asarray(target_end, np.float64)

    source_vector = s1 - s0
    target_reverse = t0 - t1
    if np.linalg.norm(source_vector) < 1e-8 or np.linalg.norm(target_reverse) < 1e-8:
        raise ValueError("存在零长度边")

    angle = math.atan2(target_reverse[1], target_reverse[0]) - math.atan2(
        source_vector[1], source_vector[0]
    )
    c, s = math.cos(angle), math.sin(angle)
    r = np.array([[c, -s], [s, c]], dtype=np.float64)

    if mode == "end1":
        offset = t1 - r @ s0
    elif mode == "end0":
        offset = t0 - r @ s1
    else:
        offset = 0.5 * (t0 + t1) - r @ (0.5 * (s0 + s1))

    h = np.eye(3, dtype=np.float64)
    h[:2, :2] = r
    h[:2, 2] = offset
    return h


def convex_overlap_area(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    try:
        area, _ = cv2.intersectConvexConvex(
            np.asarray(poly_a, np.float32),
            np.asarray(poly_b, np.float32),
        )
        return float(area)
    except cv2.error:
        return float("inf")


def edge_lengths(polygon: np.ndarray) -> List[float]:
    p = np.asarray(polygon, np.float64)
    return [
        float(np.linalg.norm(p[(i + 1) % len(p)] - p[i]))
        for i in range(len(p))
    ]


# ============================================================
# 未知花纹碎片检测
# ============================================================

def odd_number(value: int) -> int:
    value = max(3, int(value))
    return value if value % 2 == 1 else value + 1


def clean_polygon(points: np.ndarray) -> np.ndarray:
    """删除很短的伪边和近似共线的伪顶点。"""
    p = order_polygon(points)

    changed = True
    while changed and len(p) > 3:
        changed = False
        lengths = np.asarray(edge_lengths(p))
        perimeter = float(lengths.sum())

        short_index = int(np.argmin(lengths))
        if lengths[short_index] < 0.035 * perimeter:
            remove_a = short_index
            remove_b = (short_index + 1) % len(p)
            area_before = polygon_area(p)
            candidates = []
            for remove_index in (remove_a, remove_b):
                q = np.delete(p, remove_index, axis=0)
                candidates.append((abs(area_before - polygon_area(q)), q))
            p = min(candidates, key=lambda item: item[0])[1]
            changed = True
            continue

        # 删除接近180°的顶点
        for i in range(len(p)):
            previous = p[(i - 1) % len(p)] - p[i]
            following = p[(i + 1) % len(p)] - p[i]
            norm = np.linalg.norm(previous) * np.linalg.norm(following)
            if norm < 1e-9:
                continue
            cosine = float(np.clip(previous @ following / norm, -1.0, 1.0))
            angle = math.degrees(math.acos(cosine))
            if angle > 172.0 and len(p) > 3:
                p = np.delete(p, i, axis=0)
                changed = True
                break

    return order_polygon(p)


def approximate_polygon(hull: np.ndarray) -> np.ndarray:
    perimeter = cv2.arcLength(hull, True)
    epsilon = POLYGON_EPSILON_RATIO
    polygon = cv2.approxPolyDP(hull, epsilon * perimeter, True)[:, 0, :].astype(np.float64)

    # 保证赛题限制的3~5条边。
    if len(polygon) > 5:
        for eps in np.linspace(epsilon, 0.055, 100):
            candidate = cv2.approxPolyDP(hull, float(eps * perimeter), True)[:, 0, :]
            if 3 <= len(candidate) <= 5:
                polygon = candidate.astype(np.float64)
                break
    elif len(polygon) < 3:
        for eps in np.linspace(epsilon, 0.002, 100):
            candidate = cv2.approxPolyDP(hull, float(eps * perimeter), True)[:, 0, :]
            if 3 <= len(candidate) <= 5:
                polygon = candidate.astype(np.float64)
                break

    polygon = clean_polygon(polygon)
    if not 3 <= len(polygon) <= 5:
        raise RuntimeError(f"多边形拟合得到{len(polygon)}个顶点，不符合3~5边限制")
    return polygon


def detect_unknown_pieces(image: np.ndarray) -> Tuple[List[Piece], np.ndarray, np.ndarray]:
    """
    使用“纹理边缘聚类”识别碎片。

    这种方法不是只找白色，因此对图片中的红白花纹碎片同样有效：
    背景平滑、碎片内部纹理和外轮廓边缘密集，膨胀后可形成独立连通区域。
    """
    height, width = image.shape[:2]
    split_y = int(round(height * SPLIT_RATIO))

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    raw_edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    raw_edges[split_y:, :] = 0
    raw_edges[:4, :] = 0
    raw_edges[:, :4] = 0
    raw_edges[:, -4:] = 0

    kernel_size = odd_number(round(min(height, width) * 0.008))
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    grouped = cv2.dilate(raw_edges, kernel, iterations=1)
    grouped = cv2.morphologyEx(grouped, cv2.MORPH_CLOSE, kernel, iterations=2)

    count, labels, stats, _ = cv2.connectedComponentsWithStats((grouped > 0).astype(np.uint8))
    min_component_area = MIN_COMPONENT_AREA_RATIO * height * width

    components = []
    for label_id in range(1, count):
        x, y, w, h, area = stats[label_id]
        if area < min_component_area:
            continue
        if y >= split_y:
            continue
        components.append((int(area), label_id, (x, y, w, h)))

    components.sort(reverse=True)
    components = components[:MAX_PIECES]

    if not MIN_PIECES <= len(components) <= MAX_PIECES:
        raise RuntimeError(
            f"检测到{len(components)}片碎片，要求为{MIN_PIECES}~{MAX_PIECES}片。"
            "请检查01_edges.png，并适当调整CANNY_LOW、CANNY_HIGH或"
            "MIN_COMPONENT_AREA_RATIO。"
        )

    pieces: List[Piece] = []
    for piece_id, (_, label_id, _) in enumerate(components):
        ys, xs = np.nonzero((labels == label_id) & (raw_edges > 0))
        if len(xs) < 20:
            continue
        edge_points = np.column_stack([xs, ys]).astype(np.int32).reshape(-1, 1, 2)
        hull = cv2.convexHull(edge_points)
        polygon = approximate_polygon(hull)
        center = polygon_center(polygon)
        area = polygon_area(polygon)
        pieces.append(
            Piece(
                piece_id=piece_id,
                hull=hull,
                polygon=polygon,
                center=center,
                area=area,
                vertex_count=len(polygon),
            )
        )

    # 面积从大到小重新编号，便于让最大碎片作为搜索基准片。
    pieces.sort(key=lambda item: item.area, reverse=True)
    for new_id, piece in enumerate(pieces):
        piece.piece_id = new_id

    return pieces, raw_edges, grouped


# ============================================================
# 未知形状矩形拼接搜索
# ============================================================

def unique_orientations(polygon: np.ndarray, root_horizontal_only: bool) -> List[dict]:
    """
    赛题保证每片至少有一条边在目标矩形外边上。
    因此枚举“某一条边为水平/竖直外边”的所有旋转姿态。
    """
    p = np.asarray(polygon, np.float64)
    axes = (0.0,) if root_horizontal_only else (0.0, 90.0)
    orientations: List[dict] = []
    recorded_angles: List[float] = []

    for edge_id in range(len(p)):
        vector = p[(edge_id + 1) % len(p)] - p[edge_id]
        edge_angle = math.degrees(math.atan2(vector[1], vector[0]))
        for axis in axes:
            for flip in (0.0, 180.0):
                angle = axis - edge_angle + flip
                angle = (angle + 180.0) % 360.0 - 180.0
                if any(abs((angle - old + 180.0) % 360.0 - 180.0) < 0.2 for old in recorded_angles):
                    continue
                recorded_angles.append(angle)
                transform = rotation_matrix_about_center(p, angle, np.zeros(2))
                oriented = apply_transform(transform, p)
                orientations.append(
                    {
                        "angle": angle,
                        "polygon": oriented,
                        "transform": transform,
                        "outer_edge": edge_id,
                    }
                )
    return orientations


def partial_state_score(placed: Dict[int, np.ndarray], contact_penalty: float) -> float:
    polygons = list(placed.values())
    total_area = sum(polygon_area(p) for p in polygons)
    all_points = np.vstack(polygons)
    minimum = all_points.min(axis=0)
    maximum = all_points.max(axis=0)
    bbox_area = max(float(np.prod(maximum - minimum)), 1.0)
    fill_ratio = total_area / bbox_area

    # 奖励落在当前外包框四边附近的水平/竖直边。
    boundary_length = 0.0
    tolerance = max(5.0, 0.015 * float(np.max(maximum - minimum)))
    for polygon in polygons:
        for edge_id in range(len(polygon)):
            p0 = polygon[edge_id]
            p1 = polygon[(edge_id + 1) % len(polygon)]
            vector = p1 - p0
            angle = abs(math.degrees(math.atan2(vector[1], vector[0]))) % 180.0
            axis_error = min(abs(angle), abs(angle - 90.0), abs(angle - 180.0))
            if axis_error > 10.0:
                continue
            midpoint = 0.5 * (p0 + p1)
            side_distance = min(
                abs(midpoint[0] - minimum[0]),
                abs(midpoint[0] - maximum[0]),
                abs(midpoint[1] - minimum[1]),
                abs(midpoint[1] - maximum[1]),
            )
            if side_distance <= tolerance:
                boundary_length += float(np.linalg.norm(vector))

    normalized_boundary = boundary_length / max(math.sqrt(total_area), 1.0)
    return -1000.0 * fill_ratio - 18.0 * normalized_boundary + contact_penalty


def state_key(state: SearchState) -> tuple:
    values = []
    for piece_id in sorted(state.placed_polygons):
        center = state.placed_polygons[piece_id].mean(axis=0)
        angle = rotation_deg_from_transform(state.transforms[piece_id])
        values.extend(
            [
                piece_id,
                round(float(center[0]) / 10.0),
                round(float(center[1]) / 10.0),
                round(float(angle) / 3.0),
            ]
        )
    return tuple(values)


def solve_unknown_rectangle(pieces: List[Piece]) -> Tuple[SearchState, float, Tuple[np.ndarray, np.ndarray]]:
    polygons = [piece.polygon for piece in pieces]
    count = len(polygons)

    orientation_lists = [unique_orientations(polygon, False) for polygon in polygons]
    root_orientations = unique_orientations(polygons[0], True)

    beam: List[SearchState] = []
    for orientation in root_orientations:
        transform = orientation["transform"]
        target_polygon = apply_transform(transform, polygons[0])
        placed = {0: target_polygon}
        beam.append(
            SearchState(
                placed_polygons=placed,
                transforms={0: transform},
                score=partial_state_score(placed, 0.0),
                contacts=[],
            )
        )

    for _depth in range(1, count):
        expanded: List[SearchState] = []

        for state in beam:
            unplaced = [piece_id for piece_id in range(count) if piece_id not in state.placed_polygons]

            for new_piece_id in unplaced:
                source_polygon = polygons[new_piece_id]

                for orientation in orientation_lists[new_piece_id]:
                    oriented_polygon = orientation["polygon"]
                    orientation_transform = orientation["transform"]

                    for placed_piece_id, placed_polygon in state.placed_polygons.items():
                        for placed_edge_id in range(len(placed_polygon)):
                            target_start = placed_polygon[placed_edge_id]
                            target_end = placed_polygon[(placed_edge_id + 1) % len(placed_polygon)]
                            target_vector = target_end - target_start
                            target_length = float(np.linalg.norm(target_vector))
                            target_angle = math.degrees(math.atan2(target_vector[1], target_vector[0]))

                            for source_edge_id in range(len(oriented_polygon)):
                                source_start = oriented_polygon[source_edge_id]
                                source_end = oriented_polygon[(source_edge_id + 1) % len(oriented_polygon)]
                                source_vector = source_end - source_start
                                source_length = float(np.linalg.norm(source_vector))

                                overlap_ratio = min(target_length, source_length) / max(
                                    target_length, source_length
                                )
                                if overlap_ratio < MIN_EDGE_OVERLAP_RATIO:
                                    continue

                                source_angle = math.degrees(math.atan2(source_vector[1], source_vector[0]))
                                correction = (target_angle + 180.0 - source_angle + 180.0) % 360.0 - 180.0
                                if abs(correction) > EDGE_ANGLE_TOLERANCE_DEG:
                                    continue

                                for mode in ("midpoint", "end1", "end0"):
                                    mode_name = "midpoint" if mode == "midpoint" else mode
                                    local_transform = rigid_align_edge_mode(
                                        source_start,
                                        source_end,
                                        target_start,
                                        target_end,
                                        mode_name,
                                    )
                                    target_new_polygon = apply_transform(local_transform, oriented_polygon)

                                    overlap_area = 0.0
                                    for existing_polygon in state.placed_polygons.values():
                                        overlap_area += convex_overlap_area(
                                            target_new_polygon,
                                            existing_polygon,
                                        )
                                    if overlap_area > MAX_PAIR_OVERLAP_RATIO * polygon_area(target_new_polygon):
                                        continue

                                    new_placed = dict(state.placed_polygons)
                                    new_placed[new_piece_id] = target_new_polygon

                                    # 过于分散的组合提前剪枝。
                                    all_points = np.vstack(list(new_placed.values()))
                                    bbox_area = float(np.prod(all_points.max(axis=0) - all_points.min(axis=0)))
                                    total_area = sum(polygon_area(p) for p in new_placed.values())
                                    if bbox_area > 3.0 * total_area:
                                        continue

                                    final_transform = local_transform @ orientation_transform
                                    new_transforms = dict(state.transforms)
                                    new_transforms[new_piece_id] = final_transform

                                    contact_penalty = (
                                        8.0 * (1.0 - overlap_ratio)
                                        + 0.45 * abs(correction)
                                        + (2.0 if mode == "midpoint" else 0.0)
                                    )
                                    score = partial_state_score(new_placed, contact_penalty)

                                    expanded.append(
                                        SearchState(
                                            placed_polygons=new_placed,
                                            transforms=new_transforms,
                                            score=score,
                                            contacts=state.contacts
                                            + [
                                                {
                                                    "piece_a": placed_piece_id,
                                                    "edge_a": placed_edge_id,
                                                    "piece_b": new_piece_id,
                                                    "edge_b": source_edge_id,
                                                    "mode": mode,
                                                    "edge_overlap_ratio": overlap_ratio,
                                                    "angle_correction_deg": correction,
                                                }
                                            ],
                                        )
                                    )

        if not expanded:
            raise RuntimeError("未知碎片拼接搜索失败：没有满足无重叠与边方向约束的候选。")

        expanded.sort(key=lambda item: item.score)
        unique_states: List[SearchState] = []
        keys = set()
        for state in expanded:
            key = state_key(state)
            if key in keys:
                continue
            keys.add(key)
            unique_states.append(state)
            if len(unique_states) >= BEAM_WIDTH:
                break
        beam = unique_states

    # 最终只按照“无重叠后对矩形外包框的填充率”选最优解。
    best_state = None
    best_fill_ratio = -1.0
    best_bbox = None

    for state in beam:
        polygons_target = list(state.placed_polygons.values())
        total_area = sum(polygon_area(p) for p in polygons_target)
        overlap_area = 0.0
        for i in range(len(polygons_target)):
            for j in range(i + 1, len(polygons_target)):
                overlap_area += convex_overlap_area(polygons_target[i], polygons_target[j])
        if overlap_area > 0.01 * total_area:
            continue

        all_points = np.vstack(polygons_target)
        minimum = all_points.min(axis=0)
        maximum = all_points.max(axis=0)
        rectangle_area = max(float(np.prod(maximum - minimum)), 1.0)
        fill_ratio = (total_area - overlap_area) / rectangle_area

        if fill_ratio > best_fill_ratio:
            best_fill_ratio = fill_ratio
            best_state = state
            best_bbox = (minimum, maximum)

    if best_state is None or best_bbox is None:
        raise RuntimeError("没有找到无重叠的完整拼接方案。")

    return best_state, float(best_fill_ratio), best_bbox


# ============================================================
# 将求解结果整体移动到图像下半区域
# ============================================================

def global_rotation_about_center(
    polygons: Dict[int, np.ndarray],
    transforms: Dict[int, np.ndarray],
    angle_deg: float,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    all_points = np.vstack(list(polygons.values()))
    center = 0.5 * (all_points.min(axis=0) + all_points.max(axis=0))
    angle = math.radians(angle_deg)
    c, s = math.cos(angle), math.sin(angle)
    r = np.array([[c, -s], [s, c]], dtype=np.float64)
    h = np.eye(3, dtype=np.float64)
    h[:2, :2] = r
    h[:2, 2] = center - r @ center

    new_polygons = {piece_id: apply_transform(h, polygon) for piece_id, polygon in polygons.items()}
    new_transforms = {piece_id: h @ matrix for piece_id, matrix in transforms.items()}
    return new_polygons, new_transforms


def place_in_lower_half(
    state: SearchState,
    image_shape: Tuple[int, int],
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    height, width = image_shape
    split_y = int(round(height * SPLIT_RATIO))

    polygons = dict(state.placed_polygons)
    transforms = dict(state.transforms)

    def bbox(polygons_dict: Dict[int, np.ndarray]):
        points = np.vstack(list(polygons_dict.values()))
        return points.min(axis=0), points.max(axis=0)

    minimum, maximum = bbox(polygons)
    assembly_size = maximum - minimum
    available_size = np.array(
        [width - 2 * TARGET_MARGIN_PX, height - split_y - 2 * TARGET_MARGIN_PX],
        dtype=np.float64,
    )

    if np.any(assembly_size > available_size):
        rotated_polygons, rotated_transforms = global_rotation_about_center(
            polygons, transforms, 90.0
        )
        rotated_minimum, rotated_maximum = bbox(rotated_polygons)
        rotated_size = rotated_maximum - rotated_minimum
        if np.all(rotated_size <= available_size):
            polygons, transforms = rotated_polygons, rotated_transforms
            minimum, maximum, assembly_size = rotated_minimum, rotated_maximum, rotated_size
        else:
            raise RuntimeError(
                f"求得的矩形约为{assembly_size[0]:.1f}x{assembly_size[1]:.1f}px，"
                f"下半区域可用空间约为{available_size[0]:.1f}x{available_size[1]:.1f}px。"
                "请提高相机高度或减小目标边距。"
            )

    target_left = 0.5 * (width - assembly_size[0])
    target_top = split_y + TARGET_MARGIN_PX
    shift = np.array([target_left, target_top], dtype=np.float64) - minimum
    shift_matrix = translation_matrix(float(shift[0]), float(shift[1]))

    final_polygons = {
        piece_id: apply_transform(shift_matrix, polygon)
        for piece_id, polygon in polygons.items()
    }
    final_transforms = {
        piece_id: shift_matrix @ matrix
        for piece_id, matrix in transforms.items()
    }
    final_minimum, final_maximum = bbox(final_polygons)
    return final_polygons, final_transforms, (final_minimum, final_maximum)


# ============================================================
# 输出与可视化
# ============================================================

def build_move_plan(
    pieces: List[Piece],
    final_polygons: Dict[int, np.ndarray],
    final_transforms: Dict[int, np.ndarray],
) -> List[dict]:
    moves = []
    for order, piece in enumerate(pieces, start=1):
        source_center = piece.center
        target_center = polygon_center(final_polygons[piece.piece_id])
        dx = float(target_center[0] - source_center[0])
        dy = float(target_center[1] - source_center[1])
        distance = float(math.hypot(dx, dy))
        angle = float(rotation_deg_from_transform(final_transforms[piece.piece_id]))

        moves.append(
            {
                "order": order,
                "piece_id": piece.piece_id,
                "shape": {3: "triangle", 4: "quadrilateral", 5: "pentagon"}.get(
                    piece.vertex_count, f"{piece.vertex_count}-gon"
                ),
                "vertex_count": piece.vertex_count,
                "source_center_px": [float(source_center[0]), float(source_center[1])],
                "target_center_px": [float(target_center[0]), float(target_center[1])],
                "center_dx_px": dx,
                "center_dy_px": dy,
                "center_move_distance_px": distance,
                "rotation_deg_image": angle,
                "source_polygon_px": piece.polygon.tolist(),
                "target_polygon_px": final_polygons[piece.piece_id].tolist(),
            }
        )
    return moves


def draw_detected(image: np.ndarray, pieces: List[Piece]) -> np.ndarray:
    output = image.copy()
    split_y = int(round(image.shape[0] * SPLIT_RATIO))
    cv2.line(output, (0, split_y), (image.shape[1] - 1, split_y), (0, 255, 255), 3)

    for piece in pieces:
        hull = piece.hull.astype(np.int32)
        polygon = np.round(piece.polygon).astype(np.int32)
        center = tuple(np.round(piece.center).astype(int))

        cv2.polylines(output, [hull], True, (0, 255, 0), 3)
        cv2.polylines(output, [polygon], True, (255, 255, 0), 4)
        cv2.circle(output, center, 8, (0, 0, 255), -1)

        for vertex_id, point in enumerate(polygon):
            cv2.circle(output, tuple(point), 6, (255, 0, 255), -1)
            cv2.putText(
                output,
                str(vertex_id),
                (int(point[0]) + 5, int(point[1]) - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        text = f"P{piece.piece_id}  vertices={piece.vertex_count}  C=({center[0]},{center[1]})"
        cv2.putText(
            output,
            text,
            (center[0] + 10, center[1] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.64,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            output,
            text,
            (center[0] + 10, center[1] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.64,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return output


def draw_solution(
    image: np.ndarray,
    final_polygons: Dict[int, np.ndarray],
    bbox: Tuple[np.ndarray, np.ndarray],
    moves: List[dict],
    fill_ratio: float,
) -> np.ndarray:
    output = image.copy()
    overlay = image.copy()
    split_y = int(round(image.shape[0] * SPLIT_RATIO))
    cv2.line(output, (0, split_y), (image.shape[1] - 1, split_y), (0, 255, 255), 3)

    colors = [(80, 220, 80), (255, 170, 70), (180, 100, 255), (70, 210, 255)]
    for piece_id, polygon in final_polygons.items():
        target = np.round(polygon).astype(np.int32)
        cv2.fillPoly(overlay, [target], colors[piece_id % len(colors)])
        cv2.polylines(output, [target], True, (0, 180, 0), 4)

    output = cv2.addWeighted(overlay, 0.46, output, 0.54, 0)

    minimum, maximum = bbox
    cv2.rectangle(
        output,
        tuple(np.round(minimum).astype(int)),
        tuple(np.round(maximum).astype(int)),
        (0, 255, 255),
        4,
    )

    for move in moves:
        source = tuple(np.round(move["source_center_px"]).astype(int))
        target = tuple(np.round(move["target_center_px"]).astype(int))
        cv2.arrowedLine(output, source, target, (255, 0, 0), 3, tipLength=0.025)
        cv2.circle(output, source, 7, (0, 0, 255), -1)
        cv2.circle(output, target, 7, (0, 255, 255), -1)

        midpoint = ((source[0] + target[0]) // 2, (source[1] + target[1]) // 2)
        label = (
            f"P{move['piece_id']} d={move['center_move_distance_px']:.1f}px "
            f"a={move['rotation_deg_image']:.1f}deg"
        )
        cv2.putText(
            output,
            label,
            midpoint,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            output,
            label,
            midpoint,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        output,
        f"UNKNOWN SHAPE RECTANGLE  fill={fill_ratio:.3f}",
        (30, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (255, 255, 255),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        output,
        f"UNKNOWN SHAPE RECTANGLE  fill={fill_ratio:.3f}",
        (30, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    return output


def create_preview(
    image: np.ndarray,
    pieces: List[Piece],
    final_transforms: Dict[int, np.ndarray],
) -> np.ndarray:
    output = image.copy()
    height, width = image.shape[:2]

    for piece in pieces:
        source_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(source_mask, np.round(piece.polygon).astype(np.int32), 255)

        affine = final_transforms[piece.piece_id][:2, :].astype(np.float32)
        warped_image = cv2.warpAffine(
            image,
            affine,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        warped_mask = cv2.warpAffine(
            source_mask,
            affine,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        output[warped_mask > 0] = warped_image[warped_mask > 0]

    return output


def save_csv(path: Path, moves: List[dict]) -> None:
    fields = [
        "order",
        "piece_id",
        "shape",
        "vertex_count",
        "source_center_x_px",
        "source_center_y_px",
        "target_center_x_px",
        "target_center_y_px",
        "center_dx_px",
        "center_dy_px",
        "center_move_distance_px",
        "rotation_deg_image",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for move in moves:
            writer.writerow(
                {
                    "order": move["order"],
                    "piece_id": move["piece_id"],
                    "shape": move["shape"],
                    "vertex_count": move["vertex_count"],
                    "source_center_x_px": move["source_center_px"][0],
                    "source_center_y_px": move["source_center_px"][1],
                    "target_center_x_px": move["target_center_px"][0],
                    "target_center_y_px": move["target_center_px"][1],
                    "center_dx_px": move["center_dx_px"],
                    "center_dy_px": move["center_dy_px"],
                    "center_move_distance_px": move["center_move_distance_px"],
                    "rotation_deg_image": move["rotation_deg_image"],
                }
            )


def print_results(pieces: List[Piece], moves: List[dict], fill_ratio: float) -> None:
    print("\n================ 未知碎片识别结果 ================")
    print(f"碎片数量：{len(pieces)}")
    for piece in pieces:
        cx, cy = piece.center
        print(
            f"P{piece.piece_id}: {piece.vertex_count}边形，"
            f"中心=({cx:.1f},{cy:.1f})，面积={piece.area:.1f}px^2"
        )

    print("\n================ 中心移动像素结果 ================")
    print(
        f"{'顺序':<6}{'碎片':<7}{'源中心(x,y)':<24}{'目标中心(x,y)':<24}"
        f"{'dx':>10}{'dy':>10}{'距离(px)':>13}{'旋转(°)':>12}"
    )
    for move in moves:
        sx, sy = move["source_center_px"]
        tx, ty = move["target_center_px"]
        print(
            f"{move['order']:<6}P{move['piece_id']:<6}"
            f"({sx:7.1f},{sy:7.1f})   "
            f"({tx:7.1f},{ty:7.1f})   "
            f"{move['center_dx_px']:10.1f}"
            f"{move['center_dy_px']:10.1f}"
            f"{move['center_move_distance_px']:13.1f}"
            f"{move['rotation_deg_image']:12.1f}"
        )

    print(f"\n矩形填充率：{fill_ratio:.4f}")
    if fill_ratio < 0.90:
        print(
            "警告：当前矩形填充率低于0.90。通常表示轮廓边缘受反光、阴影或"
            "透视影响较大。可提高相机垂直度，并调整Canny阈值后再次运行。"
        )


# ============================================================
# 主程序
# ============================================================

def run(image_path: Path = IMAGE_PATH, output_dir: Path | None = None) -> dict:
    image_path = Path(image_path)
    output_dir = Path(output_dir) if output_dir is not None else image_path.parent / "output_unknown"
    output_dir.mkdir(parents=True, exist_ok=True)

    image = imread_unicode(image_path)
    pieces, raw_edges, grouped = detect_unknown_pieces(image)

    state, fill_ratio, _ = solve_unknown_rectangle(pieces)
    final_polygons, final_transforms, final_bbox = place_in_lower_half(
        state,
        image.shape[:2],
    )
    moves = build_move_plan(pieces, final_polygons, final_transforms)

    detected = draw_detected(image, pieces)
    solution = draw_solution(image, final_polygons, final_bbox, moves, fill_ratio)
    preview = create_preview(image, pieces, final_transforms)

    imwrite_unicode(output_dir / "01_edges.png", raw_edges)
    imwrite_unicode(output_dir / "02_grouped_edges.png", grouped)
    imwrite_unicode(output_dir / "03_detected.png", detected)
    imwrite_unicode(output_dir / "04_solution.png", solution)
    imwrite_unicode(output_dir / "05_preview.png", preview)

    result = {
        "algorithm": "UNKNOWN_POLYGON_RECTANGLE_BEAM_V1",
        "image_path": str(image_path),
        "image_size_px": [image.shape[1], image.shape[0]],
        "split_y_px": int(round(image.shape[0] * SPLIT_RATIO)),
        "piece_count": len(pieces),
        "rectangle_fill_ratio": fill_ratio,
        "contacts": state.contacts,
        "moves": moves,
    }

    with (output_dir / "result.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    save_csv(output_dir / "result.csv", moves)

    print_results(pieces, moves, fill_ratio)
    print(f"\n输出目录：{output_dir.resolve()}")
    return result


def main() -> None:
    run(IMAGE_PATH, OUTPUT_DIR)


if __name__ == "__main__":
    main()
