# 工程总结索引

本目录用于保存 `26DianSai` 长任务完成后的工程状态。开始新的长任务前，先读
[`LATEST.md`](LATEST.md)，再读取它指向的完整总结。

总结按完成时间倒序排列：

1. [`2026-07-31-dashboard-refresh-cleanup.md`](2026-07-31-dashboard-refresh-cleanup.md)
   - 监视页禁止缓存，移除实际落点验证；模板补偿和冻结图不受影响。
2. [`2026-07-31-centroid-grip.md`](2026-07-31-centroid-grip.md)
   - 抓取基准改为规划多边形的面积质心；凹形质心在外时自动使用内部最深点；
   - 部署保留现场热调配置，Pi 服务已安全重启。
2. [`2026-07-31-fixed-plan-diagnostics.md`](2026-07-31-fixed-plan-diagnostics.md)
   - 每次成功的 `0x01` 追加纯数值规划快照，页面展示最近五次及逐项极差；
   - 日志记录故障不影响正式规划、串口或现场配置。
2. [`2026-07-31-systemd-autostart.md`](2026-07-31-systemd-autostart.md)
   - `diansai-vision.service` 已启用为开机自启动，停止时以 SIGINT 安全释放
     树莓派侧资源；
   - 部署不覆盖现场热调配置，已确认其由网页调参保存且早于服务启动。
2. [`2026-07-31-template-pick-compensation.md`](2026-07-31-template-pick-compensation.md)
   - 每片模板的 Pick X/Y、Place X/Y 和角度独立热调；Pick 只影响抓取命令，
     Place 只影响放置命令；
   - 部署没有覆盖现场 `runtime_v1.json`，新 Pick 字段以 `[0,0]` 兼容读取。
2. [`2026-07-31-runtime-template-hot-tuning.md`](2026-07-31-runtime-template-hot-tuning.md)
   - 监视页增加四片模板补偿表格，保存后从下一次 `0x01` 线程安全生效；
   - 无参数启动、Ctrl+C/SIGTERM 释放 Pi 侧资源，部署未覆盖现场配置。
2. [`2026-07-31-restore-live-offset-and-template-corrections.md`](2026-07-31-restore-live-offset-and-template-corrections.md)
   - B5 机械偏置从误覆盖的 `[0,0]` 恢复为实测 `[12,80]` mm；
   - 逐项确认模板2/3的 2 mm 平移补偿和模板4的 -2° 旋转补偿，没有重复叠加。
3. [`2026-07-31-restore-fixed-exact-target.md`](2026-07-31-restore-fixed-exact-target.md)
   - 撤销两版共享边间隙优化，固定四片恢复为精确 100×60 模板几何；
   - 落点残差只作为后续机械补偿证据，不再预先变形拼图目标。
4. [`2026-07-31-minimum-energy-clearance.md`](2026-07-31-minimum-energy-clearance.md)
   - 所有共享边均以目标间隙拟合，最小总位移避免某一边被过度拉开；
   - 20 mm 仍为连续缩放偏好，不会造成求解失败或 UART 阻塞。
5. [`2026-07-31-shared-edge-clearance.md`](2026-07-31-shared-edge-clearance.md)
   - 固定四片按共享拼接边法线产生机械间隙，不再按目标中心径向推开；
   - 5 mm / 20 mm 仅为优化目标，无法完全满足时仍输出最佳布局。
6. [`2026-07-31-detection-robustness.md`](2026-07-31-detection-robustness.md)
   - A4 外框可贴近检测，黄色分隔线侧仍作为独立排除边界；
   - 少片才启动内部可见边界拆分，`0x01` 在短时多帧成功候选中按软 RMS 择优。
7. [`2026-07-31-retain-done-validation.md`](2026-07-31-retain-done-validation.md)
   - STM32 完成后发送 `0x00` 时，释放下一任务但保留上一轮落点验证；
   - 下一模式才清除旧记录，失败任务的 `0x00` 重试语义不变。
8. [`2026-07-31-fixed-clearance-landing-verification.md`](2026-07-31-fixed-clearance-landing-verification.md)
   - `0x01` 复用 3 mm 机械间隙，页面保存每次动作的绝对目标、Pcamera 和实发量；
   - 任务完成后用冻结 H 只检测右半区，叠加并量化实际落点。
9. [`2026-07-31-action-relocalization.md`](2026-07-31-action-relocalization.md)
   - 后续动作使用上方自然特征相对首帧定位，重新计算当前相对移动量；
   - 定位失败自动发送首帧旧向量，不阻塞 STM32 动作协议。
10. [`2026-07-31-web-idle-failed-reset.md`](2026-07-31-web-idle-failed-reset.md)
   - 网页 `0x00` 可将正式 UART 会话从 `FAILED` 复位到 `IDLE`；
   - 下位机再次发送模式命令后重新取帧求解，复位过程不发送串口包。
11. [`2026-07-31-bottom-registration-soft-rms.md`](2026-07-31-bottom-registration-soft-rms.md)
   - 底边候选只平移预测底边并按预测距离选择，不再采用纸片边缘倾角；
   - 0x01 模板 RMS 保留诊断但取消硬门禁，当前摆放实拍 20/20 成功。
12. [`2026-07-30-optional-bottom-camera-reference.md`](2026-07-30-optional-bottom-camera-reference.md)
   - 底边改为预测后的可选校正证据，实拍遮底 10/10 注册成功；
   - Pick/Place 改为当前 A4 光轴落点加固定磁铁偏置的相对矢量。
13. [`2026-07-30-automatic-a4-registration.md`](2026-07-30-automatic-a4-registration.md)
   - 每次求解自动更新黑色 A4 四角，只在黄线左侧识别；
   - 当前实拍 `0x01` 连续 20 次成功，表格显示识别片/模板对应关系。
14. [`2026-07-30-uart-frozen-plan-live-motion.md`](2026-07-30-uart-frozen-plan-live-motion.md)
   - 正式 UART 规划结果冻结显示，运动期间不重新求解；
   - 新增实时相机和当前 PICK/PLACE 行高亮，树莓派约 27.7 fps。
15. [`2026-07-30-live-monitor-runtime.md`](2026-07-30-live-monitor-runtime.md)
   - 完成真实相机、V2 UART、算法监视页和树莓派实测；
   - `0x01/0x02` 已跑通，`0x03` 尚未实现。
