# 26DianSai Puzzle Vision

2026 E题拼图小车视觉工程，包含 A4 纸标定、碎片轮廓识别、扑克牌碎片拼接、坐标映射、串口协议和网页监视。

## Raspberry Pi

```bash
python3 main.py --config config/runtime_v1.json
```

systemd 服务文件位于 `deploy/systemd/diansai-vision.service`。

## Mode 3 扑克牌流程

1. 自动识别 A4 纸并完成透视映射。
2. 检测 2 至 4 个有效碎片及其真实轮廓。
3. 使用切边几何匹配，纹理特征用于消除相近边的歧义。
4. 拼接后检查矩形质量和碎片重叠，并输出各碎片目标位姿。

当前版本不使用角标角度作为硬约束，也不限制固定扑克牌尺寸。

## Tests

```bash
pytest -q
```
