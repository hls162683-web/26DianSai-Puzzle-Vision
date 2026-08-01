# 26DianSai systemd 开机自启动

日期：2026-07-31

## 目标与完成时间

- 树莓派：`pi@10.206.116.221`
- 工程：`/home/pi/Desktop/Dian_sai/26DianSai`
- 部署与启动验证：2026-07-31 17:35--17:36 +0800

为现场主程序配置 systemd 开机自启动，使用已确认的无参数启动方式，不新增或改变
任何 UART、相机或 STM32 协议行为。

## 实际改动

新增受版本控制的服务模板：

```text
deploy/systemd/diansai-vision.service
```

安装到树莓派：

```text
/etc/systemd/system/diansai-vision.service
```

服务以 `pi` 用户在工程目录运行：

```text
/usr/bin/python3 /home/pi/Desktop/Dian_sai/26DianSai/main.py
```

服务在 `network-online.target` 后启动，安装到 `multi-user.target`；异常退出会在
3 秒后重试。systemd 停止或关机时向主程序发送 `SIGINT`，因此沿用已有的树莓派
侧安全释放顺序（网页、UART、线程、相机）；不会额外向 STM32 发送停止包。

## 覆盖、新建与备份

远端备份目录：

```text
.codex-backups/systemd-autostart-20260731-173540/
```

部署前 Pi 上没有 `diansai-vision.service`，所以没有旧服务文件被覆盖。服务文件
安装为 `root:root`、权限 `0644`；配置已执行 `daemon-reload` 并 `enable`。

本次没有上传、覆盖或保存 `config/runtime_v1.json`。启动后发现该文件在
17:26 已由网页调参保存，早于 17:35 的服务启动；审计记录也证实保存来源为
`web_dashboard`。当前值由现场保留：四片 Pick 均为 `[-1.0, 0.0] mm`；模板 2
Place 为 `[-1.0, 5.0] mm`，模板 3 为 `[-4.0, 0.5] mm`，模板 4 为
`[-6.0, 0.0] mm`。

## 验证证据与状态

```text
本地 systemd-analyze verify: 通过
Pi 上 systemd-analyze verify: 通过
systemctl is-enabled diansai-vision.service: enabled
systemctl is-active diansai-vision.service: active
```

部署前的手工进程 PID `6193` 收到 `SIGINT` 后 2 秒内退出；随后 systemd 启动的
主进程 PID `11904` 运行，监听 `0.0.0.0:5000`。`GET /api/template-corrections`
返回四片现场补偿，说明主程序、网页和热配置均正常读取。

没有重启树莓派，以免在现场额外中断硬件；但 `enabled` 的 `multi-user.target`
软链接和已成功由 systemd 启动的实例共同验证了下次开机的启动路径。

## 常用操作

```bash
sudo systemctl status diansai-vision.service
sudo systemctl restart diansai-vision.service
sudo systemctl stop diansai-vision.service
sudo systemctl start diansai-vision.service
journalctl -u diansai-vision.service -f
```

现在不再需要手工运行 `python3 main.py`。如需临时前台调试，应先执行
`sudo systemctl stop diansai-vision.service`，结束后再 `start`，避免双实例占用
相机或串口。
