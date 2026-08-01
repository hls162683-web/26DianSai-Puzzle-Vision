# 监视页刷新修复与落点验证下线

日期：2026-07-31

- 首页补充 `Cache-Control: no-store`，避免浏览器继续使用旧的内联脚本；
- 删除“实际落点验证”面板、图片接口、POST 接口和页面脚本调用；运行应用不再构造
  `LandingVerifier`；
- 模板补偿 API、正式 UART 冻结图、规划诊断和 Pick/Place 热调保持不变；
- 验证：网页测试 19 项、运行时应用与控制器测试 31 项通过，编译通过。

## 后续根因修复

现场浏览器请求日志显示只加载首页和 MJPEG，完全没有发出状态、模式或补偿 API 请求。独立
JavaScript 解析器进一步定位到“最近五次规划诊断”摘要中的嵌套模板字符串，报错为
`Unexpected quasi`，导致整段页面脚本在启动前终止。该行已改为简单字符串拼接；部署后对
树莓派实际返回的 HTML 再次解析，结果为 `deployed_javascript_parse_ok`。

本次覆盖 `piece_vision/runtime/web_dashboard.py`；覆盖前备份位于
`.codex-backups/dashboard-js-syntax-20260731-192500/`。现场 `runtime_v1.json` 未覆盖且哈希
保持不变。

部署时仅覆盖网页与应用源码及相关测试，不覆盖 `runtime_v1.json`。
