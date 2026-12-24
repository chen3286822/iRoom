# iRoom Studio · Windows 与 macOS

Windows 使用 WPF，Apple Silicon Mac 使用 SwiftUI、AppKit 和 Metal，均通过私有管道调用同一 StudioCore。Python 运行时随核心分发。Mac 开发版采用本机临时签名，未公证。

## 用电脑重建

1. Windows 解压整个便携包，双击文件夹中的 `iRoom Studio.exe`，保留同级 `StudioCore`。包内有 Python、Pillow、Web 界面和 Brush，无需另装 CUDA 工具链。
2. **云端**（已有 NAS 或电脑） 中输入服务根地址和配对码，点击「连接并选择房间」。选择带高清采集包的房间，点「开始重建」。服务需支持 X-Content-SHA256。HTTP 只用于可信局域网，配对码仅保存在当前会话。
3. **本地文件** 仅接受 .iroomscan 文件。在此模式只生成本机结果。点「用示例试一试」可用合成客厅体验重建流程，默认只运行 100 步，正式训练默认原始位姿、SH3、种子 42、30000 步。默认每 15000 步保存 PLY。进度取自 Brush 日志，日志暂时不更新时只显示最近报告和耗时。
4. **连接iPhone** 用数据线连接时，Windows 需安装 Apple 设备，解锁并信任电脑。先在新版 iRoom 房间选择「导出到电脑」，再在 Studio 选择「读取手机扫描」。仅读取导出的共享文稿，导入副本保存在 imports。也可使用 Apple 设备或 Mac Finder 文件共享保存后本地打开。使用无线连接时需明确开启共享，使用 TCP 8765。手机配对页面输入界面上的本机地址和随机配对码。若有多个网卡，请选与手机同网段的地址。关闭共享或退出后停止服务，数据保留，下次开启会换码。不要把服务暴露在公网。
5. **发布到房间** 只适用于由该服务下载的采集包。完成训练不会自动发布。核对房间和服务后再确认。发布前后检查 revision、原模型 ID 与采集包 ID，回读并比对 SHA-256 后才更新关联。旧模型 ID 保存在 job.json 的 baseline 第三项。若版本已变化，保留本地结果并停止，不强行覆盖。网络中断后先刷新确认最新关联。未发生版本变化时可在原服务选中原房间，通过「载入已有结果」打开已完成的 job.json 再发布。
6. 手机刷新家庭数据，查看新实景。IRGS v2 需要支持该格式的手机端。缺少高阶系数时导出 v1。v2 超过 2,097,151 个可见点时按重要性截取以符合 256 MiB 限制，完整 PLY 保留。

## 扫描文件

仅接受 [RGB-D v2](../../docs/reconstruction/capture.md) 新采集。签名为 IRSCAN 版本 2。请同步更新 iPhone、Studio、服务端和随包示例，旧扫描包不提供转换。现有 Brush 仅作为研究基准，不使用深度监督。

运行 `python -m tools.studio.check_capture 房间.iroomscan` 可离线核对 RGB-D、静态照片分辨率、IMU 对齐数量与断采。静态图和原始 IMU 保留在数据集中，供后续实验。

Windows USB 使用 [iMobileDevice-net 1.3.17](https://www.nuget.org/packages/iMobileDevice-net/1.3.17) 的动态库，包括 [libimobiledevice](https://github.com/libimobiledevice/libimobiledevice)、[libusbmuxd](https://github.com/libimobiledevice/libusbmuxd)、[libplist](https://github.com/libimobiledevice/libplist) 和 [OpenSSL 1.1](https://github.com/openssl/openssl/tree/OpenSSL_1_1_1-stable)。该开发版待真机验证，正式发行前需复核依赖版本与再分发许可。

## 文件与任务

- Windows 使用 `%LOCALAPPDATA%\iRoomStudio`，macOS 使用 `~/Library/Application Support/iRoomStudio`。home 为本机服务数据库和媒体。runs 的每个子目录包含私人采集包、数据集、Brush 日志、导出、room.splat 和 job.json。妥善保管，勿提交到仓库。
- 启动前最低检查 5 GiB 可用空间，大房间建议预留更多空间。训练期间阻止系统休眠，允许显示器关闭。同一数据目录同时只允许运行一个训练任务。取消会停止 Brush，正在解码、拷贝、转换或等待网络时可能需要等当前操作结束。中断后保留已导出的 PLY，尚不支持从中间步恢复优化器。
- Windows 重建完成后或从「重建记录」打开结果，点「进入漫游」。需要 Edge WebView2 和 WebGL 2。拖动环视，方向键或 WASD 移动，Q/E 升降，R 回到起点，Esc 退出。模型留在本机。也可在结果页拖动旋转点云，滚轮缩放。「查看本机文件」打开任务文件夹。预览抽取最多 95,000 个高斯中心，用于检查空间结构，进入漫游后使用完整 room.splat。旧任务需要手动清理。程序没有后台自动领取任务，也不会上传本地扫描。退出后不会继续训练。

## 构建与验收

在仓库根目录用原生 Python 3.10 或 3.11 建立独立虚拟环境。Windows 使用 x64 和 .NET SDK 9 或更新版本，需安装 .NET Framework 4.8 开发包，运行时使用系统 .NET Framework 4.8。Mac 使用 arm64，需 Xcode 和 macOS 14 以上。构建器从 [Brush 0.3.0 官方发布](https://github.com/ArthurBrussee/brush/releases/tag/v0.3.0) 下载对应平台的归档并核验固定 SHA-256。Brush 的 Apache 2.0 许可及说明保留在 brush-0.3.0 下。

```sh
python -m pip install "pyinstaller>=6.10,<7" "pillow>=11,<13"
python -m tools.studio.build
python -m tools.studio.desktop
python -m AITest.Integration.studio_sample sample.zip
python -m tools.studio.scan sample.zip
python -m unittest AITest.Integration.test_studio -v
```

构建缓存、临时文件与发布包分别位于仓库内已被 Git 忽略的 `artifacts/studio/cache`、`artifacts/studio/build` 和 `artifacts/studio/dist`。Windows 的 EXE 在 dist/0.3.0/iRoom Studio 文件夹，ZIP 在 dist/0.3.0 下。家庭数据库和训练任务仍属于用户数据，不随重建发布包而移除。Windows 可运行 `"iRoom Studio.exe" --smoke sample.iroomscan`，这会启动隐藏窗口、完成 100 步训练并载入结果预览。使用 --check-ui 后接输出目录可验证来源切换并保存窗口渲染图。设置环境变量 IROOM_GPU_TEST=1 可启用真实训练、取消和临时家庭发布测试。Mac 打开 dist/0.3.0/iRoom Studio.app，选择或拖入文件。支持访达、隔空投送、家庭服务、共享和重建记录。运行 python -m tools.studio.desktop --smoke /path/to/new.iroomscan 可验证 100 步和 Metal 读回。M3 Pro 实测通过，配对、局域网共享、发布和休眠断言仍需独立验收。

## 共用核心和原生 UI

`core.py` 管理 Job、Source、LocalServer 与系统适配，复用 tools/splat 的下载、转换和发布。Mac 入口为 mac/App.swift，核心位于 Contents/Resources/StudioCore。Windows 通过随包的 StudioCore.exe 调用同一协议。开发时可调用 `python -m tools.studio.protocol`，每个进程从标准输入读一行 UTF-8 JSON，标准输出每行一个 JSON 事件。不要通过命令行参数或日志传配对码。

- `{"action":"train","archive":"sample.iroomscan","steps":100}` 启动本机任务。folder 事件返回任务目录。
- rooms 需要 address、code，返回 revision 和房间列表。服务端 train 需要 address、code、room、revision 和 steps。
- publish 另需 folder 和 confirm=true。已有实景还需 replace=true。请在用户明确同意后调用。
- 错误返回 error 事件和非零退出码。进程协议还支持 reopen 载入、share 共享。训练或共享期间保持标准输入管道打开，关闭管道即可取消训练或停止共享。

## Windows 验收记录

合成 12 张 320 × 240 照片和 1600 个初始点，RTX 5080 使用 Brush 0.3.0。100 步打包应用冒烟测试通过。30000 步桌面训练约 112 秒，导出第 15000 和 30000 步，最终 IRGS v2 含 23995 点。该测试不代表真实房间的速度或质量。未对现网家庭执行写入。
