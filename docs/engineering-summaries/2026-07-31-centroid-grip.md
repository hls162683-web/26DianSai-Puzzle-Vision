# 质心抓取与凹形保底工程总结

日期：2026-07-31

## 目标

将 `0x01/0x02` 规划的基础抓取点由旧的图像内切圆最大间隙点改为规划多边形的面积质心，
消除旧抓取点与绿色简化多边形不一致造成的 `mapped_grip_outside_piece` 失败。同时为未来
凹形纸片增加可抓取保底，不因面积质心落在凹口外而直接失败。

## 实际改动

- `piece_vision/coordinate_mapper.py`
  - 只映射绿色规划顶点，在毫米平面重算面积质心；
  - 凸形及质心在内部的多边形：`grip_point_mm == centroid_mm`；
  - 凹形且质心在外：在该规划多边形内部计算距离边界最远的栅格点作为抓取点；
  - 不再映射、验证或使用检测器旧的 `grip_point_px`，因此它不会再造成整帧
    `mapped_grip_outside_piece`。
- `piece_vision/visualizer.py`
  - 紫色点改画在质心，移除旧内切圆半径圈，避免页面继续把旧内切圆点误认为实际抓取点。

Pick/Place 的模板补偿、`theta`、固定模板、动态拼图求解、UART 帧格式均未修改。基础抓取点
改为质心后，已有 Pick X/Y 补偿仍按向量叠加；放置点仍按模板目标质心及 Place/角度补偿计算。

## 验证证据

- TDD：先确认旧实现对质心用例、忽略旧抓取点用例及凹形用例均失败，再实现最小改动；
- 本地：`tests/test_coordinate_mapper.py tests/test_outputs.py tests/test_fixed_puzzle_solver.py`
  共 `36 passed`；全量测试收集 `628 tests`，并完成无输出失败的全量运行；
- 本地：`/usr/bin/python3 -m compileall -q piece_vision main.py` 与
  `git diff --check` 通过；
- 树莓派：相同 36 项测试 `36 passed`，编译通过；`diansai-vision.service` 重启后为
  `active`，HTTP 状态接口正常返回 `idle`。

## 部署记录

- 树莓派：`pi@10.206.116.221:/home/pi/Desktop/Dian_sai/26DianSai`；
- 部署前备份：`.codex-backups/centroid-grip-20260731-191500/`，含被替换的两个源码和
  两个测试文件；
- 覆盖文件：`piece_vision/coordinate_mapper.py`、`piece_vision/visualizer.py`、
  `tests/test_coordinate_mapper.py`、`tests/test_outputs.py`；
- 未覆盖：`config/runtime_v1.json`、日志、其他现场改动；配置 SHA-256 部署前后均为
  `d86d1ed0b1c1fc6b1668cd158b675bb0d1fc436e14f56da630150dec85bb1ce5`；
- 重启仅由 systemd 向树莓派主进程发送 SIGINT，释放 Pi 侧相机/UART；没有向 STM32
  发送额外停止或运动指令。

## 现场复测

服务已处于空闲状态。请由电控先发送 `0x00`（若仍保留旧失败会话），再发送新的 `0x01`。
预期紫色抓取点在质心；普通四片均使用质心，只有实际凹形且质心在外时才会切换为内部保底点。
建议连续实测五次并记录 `fixed_plan_diagnostics` 的抓取/放置坐标极差与实体落点。
