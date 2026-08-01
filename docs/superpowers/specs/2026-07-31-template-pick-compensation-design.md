# 固定模板 Pick/Place 独立补偿面板设计

日期：2026-07-31

## 目标

在现有“固定四片模板补偿”卡片中，为每个模板新增独立的 Pick X/Y 补偿，并把
现有三列明确标为 Place X、Place Y、旋转 θ。操作者可分别修正抓取和放置，不需要
重启；保存只影响下一次 `0x01` 固定四片规划。

采用用户确认的方案 A：Pick X/Y 是**仅作用于抓取命令**的独立经验补偿，不自动
旋转、叠加或回写到 Place。这样 Pick 和 Place 可以分别按实测结果调节。

## 不变约束

- 不修改 UART 帧结构、STM32 协议、相机/标定或 `magnet_home_yellow_mm`。
- 不上传、恢复或预设 B5 当前 `runtime_v1.json` 的 Place/θ 值。
- 已冻结或执行中的任务不得变化；保存从下一次 `0x01` 生效。
- 不新增网页框架、页面或进程控制，只重写现有卡片和 API 负载。

## 串口与坐标语义

| 面板字段 | 计划字段 | 实际命令 |
|---|---|---|
| Pick X/Y | `plan.pick_grip_mm` | `0x11 / 0x21 / 0x31 / 0x41` 的 X/Y |
| Place X/Y | `plan.place_grip_mm` | `0x12 / 0x22 / 0x32 / 0x42` 的 X/Y |
| 旋转 θ | `plan.delta_theta_deg` | 随 `0x11 / 0x21 / 0x31 / 0x41` 发送 |

所有 X/Y 都在 A4 毫米坐标中定义：X 正向右、Y 正向下。运行时仍经现有
`MotionVectorTransform` 减去相机原点和固定磁铁偏置；因此本设计不是直接改串口字节，
但在当前线性换算下，单独的 X/Y 补偿等量传到对应命令的运动量。

Pick 的定义刻意保持独立：

```text
pick_grip_mm  = observed_grip_mm + pick_translation_xy_mm
place_grip_mm = 现有 Place/θ 求解结果（不读取 pick_translation_xy_mm）
```

这符合“单独补偿”的操作含义。若 Pick 偏移来自真实接触点变化而导致最终落点偏差，
操作者使用已有 Place X/Y 单独消除该实测残差。

## 数据模型与配置兼容性

保留现有字段及含义：

```json
{"translation_xy_mm": [place_x, place_y], "theta_deg": theta}
```

新增可选字段：

```json
{"pick_translation_xy_mm": [pick_x, pick_y]}
```

`FixedTemplatePoseCorrection` 增加末尾默认字段
`pick_translation_xy_mm: XY = (0.0, 0.0)`，不破坏现有的三位置参数构造调用。配置加载器
遇到缺失字段必须默认 `[0.0, 0.0]`；这样 B5 已保存的 revision 6 Place/θ 完全不变。

Pick 与 Place 的每个平移分量都限制在 `[-20.0, 20.0] mm`，θ 继续限制在
`[-15.0, 15.0]°`。所有四模板数据继续由同一 revision、同一锁、同一次原子 JSON
替换和同一审计记录管理。

## 后端改动

1. `runtime_config.py` 解析可选 Pick 字段并默认零。
2. `runtime_tuning.py` 校验、快照、JSON payload、备份审计旧/新值均包含 Pick 字段。
3. `fixed_puzzle_solver.py` 按已匹配的 `template_id` 将 Pick 向量加到
   `PiecePlacementPlan.pick_grip_mm`；目标质心、Place、θ 计算保持原样。
4. `web_dashboard.py` 的 GET/PUT payload 增加 Pick 字段；缺失、非两项或非数值返回
   `400`，revision 冲突仍返回 `409`。

`RuntimeController` 不需增加新分支：它已经在 Pick 请求中读取
`plan.pick_grip_mm`，包括动态相机重定位后的 `0x11/21/31/41`。

## 面板

仍是一张四行表和一个保存按钮，采用两级表头以避免六列表达混乱：

| 模板 | 抓取补偿 Pick（X、Y） | 放置补偿 Place（X、Y） | 旋转 θ |
|---|---|---|---|
| template 1～4 | 两个 0.1 mm 输入框 | 两个 0.1 mm 输入框 | 一个 0.1° 输入框 |

固定提示必须明确：

```text
Pick X/Y 仅影响 0x11/21/31/41；Place X/Y 仅影响 0x12/22/32/42；
θ 随 Pick 指令发送。保存后下一次 0x01 生效，当前冻结任务不变。
```

页面加载、保存、revision 冲突和保存状态继续复用现有 API、按钮禁用和状态行，不增加
新的控制按钮。

## 验证

必须先写并观察失败的测试，再实现：

- 旧 JSON 不含 Pick 字段时加载为零；含 Pick 时正确加载。
- Pick 越界被 store 拒绝，成功保存只修改 `template_pose_corrections`，且写入/审计
  包含 Pick 字段。
- 非零 Pick 仅改变相应模板的 `pick_grip_mm` 和经 `MotionVectorTransform` 得到的 Pick
  X/Y；Place、目标质心和 θ 均不变。
- GET/PUT round-trip 返回 Pick 字段；网页含正确的 Pick/Place/θ 命令说明。
- 运行现有相关测试、全量 `pytest`、`compileall` 和 `git diff --check`。

部署前备份每一个将覆盖的 B5 源码文件及 `runtime_v1.json`；部署时绝不上传本地
`runtime_v1.json`。只做 API 读取验证，不通过保存接口测试现场配置。
