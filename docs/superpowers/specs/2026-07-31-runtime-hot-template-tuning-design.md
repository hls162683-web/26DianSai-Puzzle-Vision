# 运行时模板补偿热调参与安全生命周期设计

日期：2026-07-31

## 目标

为 B5 上的 `26DianSai` 正式运行网页增加固定四片模板补偿面板，使操作者可以查看、
修改并持久化四个模板的 X/Y 平移和角度补偿，而无需重启程序。新值从下一次固定四片
规划开始生效，已经冻结或正在执行的 UART 任务不得变化。

同时完善程序生命周期：

- `Ctrl+C` 和 `SIGTERM` 都安全释放树莓派侧网页、串口、规划/预览线程和摄像头；
- 不新增或猜测 STM32 急停协议；
- `python3 main.py` 默认以真实相机和 `config/runtime_v1.json` 启动；
- 启动时始终重新读取持久化后的最新配置；
- 不要求也不推荐使用 `sudo`。

## 当前坐标语义

`template_pose_corrections` 不是在打包阶段直接改串口字节。固定四片求解器先把模板补偿
应用到绝对 A4 放置目标：

```text
target_centroid = exact_template_centroid + translation_xy_mm
target_theta    = exact_template_theta    + theta_deg
```

随后运行时才把绝对放置吸附点换算成机构运动矢量：

```text
send_x = place_x - 148.5 - Pcamera_x - magnet_offset_x
send_y = place_y         - Pcamera_y - magnet_offset_y
```

因此在角度补偿不变时，平移补偿对 Place 串口 X/Y 是 1:1 的矢量增量：

```text
delta(send_x, send_y) = delta(translation_x, translation_y)
```

它不改变 Pick。A4 坐标 X 正方向向右、Y 正方向向下，所以第二片向下应增大模板2的
Y，第四片向左应减小模板4的 X。`theta_deg` 会改变目标角度；因为实际吸附点可能不在
质心，角度变化也可能间接改变 Place X/Y。

## 不在本次范围内

- 不把 `control_frame.magnet_home_yellow_mm` 暴露到网页；
- 不修改 UART 包结构或 STM32 行为；
- 不让保存动作重算当前冻结计划；
- 不从网页启动、停止或重启主进程；
- 不修改 `0x02` 未知拼图的求解参数；
- 不使用文件轮询线程监控外部编辑；网页保存走显式热更新接口，手工编辑 JSON 仍需
  重启后读取。

## 方案选择

采用线程安全运行时配置存储，而不是保存后重启程序或直接修改求解器私有字段。

新建 `RuntimeTuningStore`，同时承担：

1. 保存当前四模板补偿不可变快照；
2. 用锁串行化网页读取和写入；
3. 校验模板集合、数值范围和并发版本；
4. 只修改 JSON 中的 `fixed_puzzle.template_pose_corrections`；
5. 在同目录临时文件完整写入并 `os.replace` 原子替换；
6. 保存修改前备份和旧值/新值/时间审计记录；
7. 成功持久化后才发布新的内存快照。

`PlannerRouter` 不再永久缓存一份模板补偿，而是在每次进入固定四片 `plan()` 时从
provider 读取一次完整快照。`_SerializedPlanner` 已保证同一时刻只有一个规划调用，
所以一次规划内不会混用两个版本。

## 数据模型与线程边界

新增：

```python
@dataclass(frozen=True)
class TemplateCorrectionSnapshot:
    revision: int
    corrections: tuple[FixedTemplatePoseCorrection, ...]
    saved_at: str | None


class RuntimeTuningStore:
    def snapshot(self) -> TemplateCorrectionSnapshot: ...

    def update_template_corrections(
        self,
        corrections: Sequence[FixedTemplatePoseCorrection],
        *,
        expected_revision: int,
    ) -> TemplateCorrectionSnapshot: ...
```

规则：

- 必须恰好包含模板 `1,2,3,4`，不能重复或缺失；
- `translation_xy_mm` 每个分量范围为 `[-20.0, 20.0] mm`；
- `theta_deg` 范围为 `[-15.0, 15.0]°`；
- 所有值必须有限；
- UI 步进为 `0.1`；
- `expected_revision` 与当前版本不一致时返回冲突，防止两个浏览器互相覆盖；
- revision 只在配置文件完成原子替换后增加；最终审计追加失败不回滚已经落盘的配置，
  但必须随成功响应返回 warning；
- 更新失败时继续使用旧内存快照；
- 读取快照只短暂持锁，不在锁内执行视觉求解。

启动时先由现有 `load_runtime_settings()` 校验整份配置，再用其中的
`fixed_template_pose_corrections` 初始化 store。配置缺少某模板时，store 用该模板
`[0,0], 0°` 补齐到四行供 UI 显示和下一次保存。

## 持久化与可追踪性

每次保存前把当前完整配置复制到：

```text
.codex-backups/runtime-tuning/YYYYMMDD-HHMMSS-ffffff-runtime_v1.json
```

配置更新只替换：

```text
fixed_puzzle.template_pose_corrections
```

其他字段按原 JSON 内容保留。新配置在 `config/` 下创建同文件系统临时文件，执行
flush/fsync 后使用 `os.replace()` 覆盖，避免断电或进程中断留下半份 JSON。

每次成功保存向以下文件追加一行 JSON：

```text
logs/runtime_config_changes.jsonl
```

每条记录包含：

- ISO 8601 本地时间；
- 配置路径；
- revision 旧值和新值；
- 四模板旧补偿；
- 四模板新补偿；
- 来源固定为 `web_dashboard`；
- 备份路径。

如果备份创建、配置写入或审计日志准备失败，则不发布新内存快照并返回明确错误。配置
原子替换成功但最终审计追加失败属于“持久化成功、审计告警”，API 返回成功及 warning，
避免页面错误地提示配置未保存。

## Web API

新增：

```text
GET /api/template-corrections
PUT /api/template-corrections
```

GET 返回：

```json
{
  "revision": 0,
  "saved_at": null,
  "effective_policy": "next_fixed_plan",
  "limits": {
    "translation_min_mm": -20.0,
    "translation_max_mm": 20.0,
    "theta_min_deg": -15.0,
    "theta_max_deg": 15.0
  },
  "corrections": [
    {"template_id": 1, "translation_xy_mm": [0.0, 0.0], "theta_deg": 0.0}
  ]
}
```

PUT 请求携带当前 revision 和恰好四行 corrections。响应状态：

- `200`：保存成功，返回新快照和“下一次固定四片规划生效”；
- `400`：字段、模板集合或数值范围非法；
- `409`：revision 冲突，要求页面重新加载；
- `500`：备份或持久化失败，继续使用旧快照。

API 不接受任意配置字段名或文件路径，避免网页成为通用文件写入口。

## 网页面板

在现有监视页动作计划表附近增加“固定四片模板补偿”卡片：

| 模板 | X / mm | Y / mm | 角度 / ° |
|---|---:|---:|---:|
| 1 | 输入框 | 输入框 | 输入框 |
| 2 | 输入框 | 输入框 | 输入框 |
| 3 | 输入框 | 输入框 | 输入框 |
| 4 | 输入框 | 输入框 | 输入框 |

卡片固定显示：

```text
X 正=向右，X 负=向左；Y 正=向下，Y 负=向上。
只影响 Place；保存后从下一次 0x01 规划生效，当前冻结任务不变。
```

按钮为“保存并应用到下一轮”。保存期间禁用按钮；成功后显示保存时间和 revision；
校验失败、冲突和服务器错误直接显示中文原因，不静默吞掉。页面刷新或重新打开时从
GET API 读取当前内存快照，不从旧 DOM 值推断。

## 当前任务与下一任务

正式任务的 `PiecePlacementPlan` 和 `ControlMovePlan` 继续由 `PuzzleSession` 冻结。
网页保存不调用当前 controller 的重新规划接口，也不修改 session。

时序为：

```text
当前 0x01 已规划/执行
  -> 网页保存 revision N+1
  -> 当前四片继续使用 revision N 的冻结计划
  -> STM32 完成并回到可接收下一任务状态
  -> 下一次 0x01 调用 PlannerRouter.plan()
  -> 一次性读取 revision N+1
  -> 新计划全部使用新补偿
```

本地网页预览的下一次固定四片分析同样使用最新 revision。

## 安全关闭

现有 `LiveRuntimeApplication.stop()` 的资源关闭顺序保留：

1. WebDashboard；
2. SerialTransport；
3. PreviewController；
4. RuntimeController；
5. LatestFrameCamera。

补充 SIGTERM 处理，使它和 Ctrl+C 最终都进入同一个 `finally:
application.stop()`。`stop()` 继续幂等，启动中途失败也调用相同清理链。

本次“安全关闭”仅指释放树莓派侧资源：

- 关闭 Web 监听 socket；
- 停止并关闭 `/dev/ttyAMA10`；
- 等待规划和预览线程退出；
- `VideoCapture.release()` 释放摄像头。

不向 STM32 发送任何未定义的停止包。

## 简化启动

CLI 保持原有参数兼容，但当既没有 `--image` 也没有显式 `--camera` 时，默认选择真实
相机。配置参数已有默认值 `config/runtime_v1.json`，因此正式启动命令简化为：

```bash
cd /home/pi/Desktop/Dian_sai/26DianSai
python3 main.py
```

显式旧命令仍有效：

```bash
python3 main.py --camera --config config/runtime_v1.json
```

不使用 `sudo`。当前 `pi` 用户已经能够访问摄像头、UART 和 5000 端口；sudo 会增加
误覆盖范围并可能生成 root 所有的配置、备份和日志。

## 测试策略

按 TDD 实现以下回归：

1. store 初始化补齐四模板并返回不可变、有序快照；
2. 非法模板集合、NaN、越界平移/角度被拒绝；
3. revision 冲突不写文件也不更新内存；
4. 成功保存只改变 JSON 的模板补偿，产生备份和审计记录；
5. 持久化失败保留旧内存快照；
6. PlannerRouter 两次固定规划之间读取新版本，但单次规划只取一次快照；
7. 已冻结 PuzzleSession 不因 store 更新而变化；
8. Web GET/PUT 的成功、400、409、500；
9. 页面包含四行输入、方向说明、下一轮生效说明和错误提示逻辑；
10. `python3 main.py` 无参数进入相机分支并读取默认配置；
11. Ctrl+C、SIGTERM 和启动异常均恰好执行同一幂等清理链；
12. 原有显式 `--camera`、离线 `--image`、UART 和规划测试继续通过。

部署到 B5 前运行全量测试、`compileall` 和 `git diff --check`。部署时逐文件备份并记录
覆盖清单；重启后验证配置 API、保存热更新、下一轮规划值变化、进程、5000 端口和日志。
不主动驱动 STM32 完成真实机械动作，最终机械方向由操作者在网页确认计划后执行。
