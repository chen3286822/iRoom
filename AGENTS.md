# iRoom 重建工作约定

涉及扫描、训练、导出和漫游时先读 [重建方案与进度](docs/reconstruction/README.md)、[实验协议](docs/reconstruction/experiments.md) 和 [采集协议](docs/reconstruction/capture.md)。每次交接更新进度、证据、未通过项与下一步，区分代码完成、编译通过、真机通过和画质达标。

- 只用新采集。不要恢复旧 ZIP、IRSCAN v1、旧厨房迁移或加入新旧双读。不要清理用户历史资产。
- 用户只看到一套自动流程。MacBook 36 GB 必须能独立重建，桌面 RTX 3070 是 Windows 基准。5080 可选。禁止在实验决策前指定正式内核。现有 Brush 仅作实验基线。
- 预览不能增加完成度。只有同帧 RGB、深度、标定成功落盘后才累计质量。追踪或深度失效时不能显示旧绿区。
- 实验数据、传感器日志、家庭照片、模型、令牌留在私有目录。无授权不上传、不发布、不覆盖房间。
- 修改采集协议时同步检查 iOS、Studio、服务端、合成样本和导入负例。按文档运行测试。Windows 上无法验证 Xcode 或 LiDAR 时明确标记未验证。
