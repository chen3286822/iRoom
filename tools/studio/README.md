# iRoom Studio · Windows 与 macOS

Windows 采用原生 WPF 界面，Mac 仍使用 Tk 界面，两端共用 Python 训练核心。Windows x64 已在 RTX 5080 上实测。Apple Silicon 的打包路径待在 Mac 验收。当前为本地开发版，尚未签名或公证。

## 用电脑重建

1. Windows 解压整个便携包，双击文件夹中的 `iRoom Studio.exe`，保留同级 `StudioCore`。包内有 Python、Pillow、Web 界面和 Brush，无需另装 CUDA 工具链。
2. **NAS 或电脑** 中输入服务根地址和配对码，点击「连接并选择房间」。选择带高清采集包的房间，点「开始重建」。服务需支持 X-Content-SHA256。HTTP 只用于可信局域网，配对码仅保存在当前会话。
3. **本地文件** 可直接打开 iRoom 的 frames.zip。在此模式只生成本机结果。点「用示例试一试」可用合成客厅体验重建流程，默认只运行 100 步，正式训练默认原始位姿、SH3、种子 42、30000 步。默认每 15000 步保存 PLY。进度取自 Brush 日志，日志暂时不更新时只显示最近报告和耗时。
4. **连接 iPhone** 需明确开启共享，使用 TCP 8765。手机配对页面输入界面上的本机地址和随机配对码。若有多个网卡，请选与手机同网段的地址。关闭共享或退出后停止服务，数据保留，下次开启会换码。不要把服务暴露在公网。
5. **发布到房间** 只适用于由该服务下载的采集包。完成训练不会自动发布。核对房间和服务后再确认。发布前后检查 revision、原模型 ID 与采集包 ID，回读并比对 SHA-256 后才更新关联。旧模型 ID 保存在 job.json 的 baseline 第三项。若版本已变化，保留本地结果并停止，不强行覆盖。网络中断后先刷新确认最新关联。未发生版本变化时可在原服务选中原房间，通过「载入已有结果」打开已完成的 job.json 再发布。
6. 手机刷新家庭数据，查看新实景。IRGS v2 需要支持该格式的手机端。缺少高阶系数时导出 v1。v2 超过 2,097,151 个可见点时按重要性截取以符合 256 MiB 限制，完整 PLY 保留。

## 文件与任务

- Windows 使用 `%LOCALAPPDATA%\iRoomStudio`，macOS 使用 `~/Library/Application Support/iRoomStudio`。home 为本机服务数据库和媒体。runs 的每个子目录包含私人采集包、数据集、Brush 日志、导出、room.splat 和 job.json。妥善保管，勿提交到仓库。
- 启动前最低检查 5 GiB 可用空间，大房间建议预留更多空间。训练期间阻止系统休眠，允许显示器关闭。同一数据目录同时只允许运行一个训练任务。取消会停止 Brush，正在解码、拷贝、转换或等待网络时可能需要等当前操作结束。中断后保留已导出的 PLY，尚不支持从中间步恢复优化器。
- 在「重建记录」中打开结果，拖动旋转点云，滚轮缩放。「查看本机文件」打开任务文件夹。预览抽取最多 95,000 个高斯中心，用于检查空间结构，完整实景效果以手机漫游为准。旧任务需要手动清理。程序没有后台自动领取任务，也不会上传本地 ZIP。退出后不会继续训练。

## 构建与验收

在仓库根目录用带 Tk 的原生 Python 3.10 或 3.11 建立独立虚拟环境。Windows 使用 x64 和 .NET SDK 9 或更新版本，需安装 .NET Framework 4.8 开发包，运行时使用系统 .NET Framework 4.8。Mac 使用 arm64。构建器从 [Brush 0.3.0 官方发布](https://github.com/ArthurBrussee/brush/releases/tag/v0.3.0) 下载对应平台的归档并核验固定 SHA-256。Brush 的 Apache 2.0 许可及说明保留在 brush-0.3.0 下。

```sh
python -m pip install "pyinstaller>=6.10,<7" "pillow>=11,<13"
python -m tools.studio.build
python -m tools.studio.desktop
python -m AITest.Integration.studio_sample sample.zip
python -m unittest AITest.Integration.test_studio -v
```

构建缓存、临时文件与发布包分别位于仓库内已被 Git 忽略的 `artifacts/studio/cache`、`artifacts/studio/build` 和 `artifacts/studio/dist`。Windows 的 EXE 在 dist/iRoom Studio 文件夹，ZIP 在 dist 下。家庭数据库和训练任务仍属于用户数据，不随重建发布包而移除。Windows 可运行 `"iRoom Studio.exe" --smoke sample.zip`，这会启动隐藏窗口、完成 100 步训练并载入结果预览。使用 --check-ui 后接输出目录可验证来源切换并保存窗口渲染图。设置环境变量 IROOM_GPU_TEST=1 可启用真实训练、取消和临时家庭发布测试。Mac 需验证 .app 中 Brush 的执行权限、Metal、局域网访问与休眠断言。

## 共用核心和原生 UI

`core.py` 管理 Job、Source、LocalServer 与系统适配，复用 tools/splat 的下载、转换和发布。Mac 桌面入口直接调用核心。Windows 通过随包的 StudioCore.exe 调用同一协议。开发时可调用 `python -m tools.studio.protocol`，每个进程从标准输入读一行 UTF-8 JSON，标准输出每行一个 JSON 事件。不要通过命令行参数或日志传配对码。

- `{"action":"train","archive":"sample.zip","steps":100}` 启动本机任务。folder 事件返回任务目录。
- rooms 需要 address、code，返回 revision 和房间列表。服务端 train 需要 address、code、room、revision 和 steps。
- publish 另需 folder 和 confirm=true。已有实景还需 replace=true。请在用户明确同意后调用。
- 错误返回 error 事件和非零退出码。进程协议还支持 reopen 载入、share 共享。训练或共享期间保持标准输入管道打开，关闭管道即可取消训练或停止共享。

## Windows 验收记录

合成 12 张 320 × 240 照片和 1600 个初始点，RTX 5080 使用 Brush 0.3.0。100 步打包应用冒烟测试通过。30000 步桌面训练约 112 秒，导出第 15000 和 30000 步，最终 IRGS v2 含 23995 点。该测试不代表真实房间的速度或质量。未对现网家庭执行写入。
