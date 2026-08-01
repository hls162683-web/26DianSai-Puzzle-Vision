# 固定模板补偿热调参与安全退出

日期：2026-07-31

## 目标与完成时间

- 树莓派：`pi@10.206.116.221`
- 工程：`/home/pi/Desktop/Dian_sai/26DianSai`
- 部署前核对：2026-07-31 15:27:46 +0800
- 备份与源码部署：2026-07-31 15:29 +0800
- 最终启动并验证：2026-07-31 15:30 +0800

目标是用现有监视页中的一个简单表格调节四片模板的 X/Y/角度补偿，保存后
无需重启程序；同时让主程序可直接 `python3 main.py` 启动，并在 Ctrl+C 或
SIGTERM 时只安全释放树莓派侧资源。

## 实际改动

1. 新增线程安全的 `RuntimeTuningStore`：
   - 一次读取四片补偿快照；
   - 保存前校验模板 ID、数值和范围；
   - 配置采用同目录临时文件、`fsync` 和原子替换；
   - 每次保存前自动备份原配置；
   - 追加 `logs/runtime_config_changes.jsonl` 审计记录。
2. 固定四片规划在每次规划最开始冻结一份补偿快照。网页保存只影响下一次
   `0x01` 规划，不修改已经冻结或正在执行的任务。
3. 现有监视页增加一个简单四行表格和一个保存按钮：
   - X 正向右、X 负向左；
   - Y 正向下、Y 负向上；
   - 平移范围 `[-20, 20] mm`，角度范围 `[-15, 15]°`。
4. 无命令行参数时默认使用真实相机和 `config/runtime_v1.json`。
5. Ctrl+C/SIGTERM 按现有资源关闭顺序停止网页、UART、线程和相机。没有新增
   STM32 停止包，退出只释放树莓派侧资源。

## 补偿进入运动量的位置

平移补偿先加到模板目标质心：

```text
target_centroid = template_target_centroid + translation_xy_mm
```

随后重新计算 `place_grip`，最后再经过现有运动坐标换算生成 UART 的 Place
X/Y。纯 X/Y 平移会等量传到最终 Place X/Y，但它不修改 Pick。角度补偿会同时
改变目标角度，并因抓取点相对质心的旋转而可能改变 Place X/Y，所以角度并非
只在串口角度字段末端简单相加。

## 部署时保留的配置

部署前后 `config/runtime_v1.json` 的 SHA-256 均为：

```text
b56c9a0527c3f039bcc53ed3fde81c7a891de1f1815d0df71484668e6488627e
```

文件修改时间保持为 `2026-07-31 14:45:52 +0800`。部署没有上传或覆盖该文件。
当前实际配置原样保留为：

```text
magnet_home_yellow_mm = [12.0, 80.0]
template 1: translation [ 0.0,  0.0] mm, theta  0.0°
template 2: translation [-2.0, -1.0] mm, theta  0.0°
template 3: translation [-2.0,  0.0] mm, theta  0.0°
template 4: translation [-1.0,  0.0] mm, theta -2.0°
```

这组值与上一份工程总结中的模板2 Y=`-2.0`、模板4 X=`0.0` 不同，是部署前
B5 上已经存在的后续手动调整。本次只读取并保留，没有替用户改回旧值。

## 覆盖、新建与备份

部署前完整备份目录：

```text
.codex-backups/runtime-hot-tuning-20260731-152900/
```

覆盖的现有文件：

```text
piece_vision/runtime/application.py
piece_vision/runtime/planner_router.py
piece_vision/runtime/web_dashboard.py
tests/test_live_runtime_application.py
tests/test_planner_router.py
tests/test_web_dashboard.py
docs/engineering-summaries/LATEST.md
docs/engineering-summaries/README.md
```

新建的文件：

```text
piece_vision/runtime/runtime_tuning.py
tests/test_runtime_tuning.py
docs/superpowers/specs/2026-07-31-runtime-hot-template-tuning-design.md
docs/superpowers/plans/2026-07-31-runtime-hot-template-tuning.md
docs/engineering-summaries/2026-07-31-runtime-template-hot-tuning.md
```

备份目录还额外保存了部署前的 `config/runtime_v1.json`，但没有用任何本地配置
覆盖它。

## 验证证据

开发工作区全量测试：

```text
618 passed in 33.77s
python3 -m compileall -q piece_vision main.py
git diff --check
```

B5 部署后相关测试：

```text
75 passed in 1.37s
python3 -m compileall -q piece_vision main.py
```

运行验证：

```text
Ctrl+C/SIGINT: PID 5199 正常退出
退出后: 5000 端口释放
最终 PID: 5286
最终命令: /usr/bin/python3 main.py
监听: 0.0.0.0:5000
API phase: idle
API source: preview
API effective_policy: next_fixed_plan
```

网页只读检查确认“固定四片模板补偿”“保存并应用到下一轮”和方向说明均已显示。
没有调用保存接口，避免为了测试而改动现场配置。

## 使用方法

浏览器打开：

```text
http://10.206.116.221:5000/
```

在“固定四片模板补偿”表格中修改四片数值，点击“保存并应用到下一轮”。保存会
立即写入 `config/runtime_v1.json`，不需要重启；下一次 `0x01` 规划读取新值。

手工启动：

```bash
cd /home/pi/Desktop/Dian_sai/26DianSai
/usr/bin/python3 main.py
```

前台运行时按 Ctrl+C 即可安全退出。无需 `sudo`，也无需再写
`--camera --config config/runtime_v1.json`。

## 已知限制与硬件状态

- 本次没有向 STM32 发送任务，也没有驱动机构运动。
- 没有现场执行 PUT 保存，持久化和热更新由自动化测试覆盖。
- 下一步建议由用户在机构安全状态下发送一次 `0x01`，观察模板2和模板4实际
  落点后再按 0.5～1.0 mm 小步调整。
