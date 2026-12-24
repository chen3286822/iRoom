# iRoom 开发交接 · iPhone 独立运行与 Mac Studio

更新于 2026-12-23。第一阶段先解决 iPhone「刷新数据」下载大模型、无需服务器启动和离线补同步。第二阶段交付能直接打开的 Mac 客户端。继续支持现有 NAS Docker 和 Web，普通用户无需操作 Python、Brush 或 Docker。

## 从这里接手

| 位置 | 已完成 | 尚未完成 |
|---|---|---|
| `main` 的 `27073d3` | iOS Metal 排序修复、亮屏管理、位姿精修、真机基准，正常调试版已装回手机 | 这个版本仍从配对页启动，媒体放在临时目录 |
| `main` 的 `c66066b` | 已验证 NAS 媒体单范围下载与 SHA-256，9 个工作流测试通过 | 服务器支持续传不等于手机已支持 |
| `wip/ios-local-first` 的 `b67f876` | iOS 数据层草稿，含本地示例、扫描暂存、配对信息、缓存与下载代理 | 尚未编译验收，有已知接口缺口。不要直接合入主线或安装到用户手机 |
| Mac Studio | 已有命令行训练与服务端代码，Mac 上 Brush CLI 0.3.0 已实测可用 | 没有 Studio 工程、安装包或已运行的桌面服务 |

在干净工作区从主线建立开发分支，取回草稿。若在已有 WIP 分支继续，直接合并最新 main，不要重复 cherry-pick。

```sh
git fetch origin
git switch -c feature/offline-studio origin/main
git cherry-pick b67f876
git status -sb
```

先构建记录错误，再逐项打通下面的闭环。不要依赖上次会话的临时目录、配对码或某台 Mac 的绝对路径。根目录未跟踪的 `target/autotune/` 是 Brush 运行缓存。不要提交家庭照片、模型、数据库、个人地址、配对码和编译产物。

## 现网与基线

- 群晖项目为 `iroom`，目录 `/volume1/docker/iroom`。设备上的 Compose 指定了本地镜像名 `iroom-local:media-v2` 以触发重建。这个名称只用于该部署。保留设备原有 `.env`、基础镜像设置和 `data` 绑定挂载。
- 项目更新前已备份 `backups/before-resume-20261223-222823/project.tar.gz` 和同目录的 Compose 文件。该压缩包只含部署文件，**不含家庭数据库、媒体或密钥**。厨房旧模型及切换记录另存于 `backups/kitchen-20261223-221154/`。恢复时按 before.json 找到旧媒体，重新读当前 revision，再用 POST /api/splat 恢复关联，不能直接回写旧 revision。
- NAS 已关联原始位姿 30000 步 IRGS v2，1,441,689 点，184,536,224 字节。重建后从运行中的服务请求 `bytes=1048576-1048591`，实际返回 206、16 字节、正确的 Content-Range 和全文 SHA-256。无需重复部署。后续用测试家庭验证写入，禁止把自动训练指向现有厨房并覆盖成果。
- [训练文档](../tools/splat/README.md) 记录了实拍对比。固定采集机位下原始位姿 v2 平均 24.97 dB，锚定精修版 23.76 dB。默认用原始位姿，精修作为可选实验。该指标只评价参与训练的视角。
- 当前相同版本 iPhone 已测原始位姿 30000 步 v2，约 32.8 FPS，进程内存采样峰值约 511 MiB。该数据不包含本次尚未完成的下载器。

## 第一阶段 A · 先修复草稿和刷新入口

1. **恢复编译**。草稿 `Service.swift` 调用了尚未实现的 `LocalHome.edit`。`iRoomApp.swift` 调用的 `unpair()` 已改为 throws。修好这两处并逐一核对 Xcode 的并发隔离、系统版本和文件资源错误。确认 ExampleHome.json 被复制到 App 包内，能被 HomeState 解码。示例来自 server.example.example_state，不要使用私人家庭快照。
2. **入口改为本地首页**。首次安装且无服务时展示「扫描房间」「浏览示例家庭」「连接 Mac 或 NAS」。当前首页会在家庭为空时自动展示示例，需让用户能直接扫描。将 PairView 接入首页菜单和设置，成功后关闭配对页。显示当前同步目标、上次成功时间、离线状态和待同步数。处理 Keychain 暂不可用及快照损坏，不要把读取失败当成空库覆盖。
3. **重新打开自动连接**。首次升级旧版需要输入一次配对码，此后 Keychain 保存地址和配对码。启动先读磁盘再后台连接；进入前台、网络恢复和用户刷新时重试。合并并发请求，网络反复切换时退避。配对失败继续浏览本地；401 显示重新配对入口，不能清空缓存。用户主动断开时清除凭据，明确说明本机和该服务器各自保留的数据。切换家庭不能把前一家庭的待上传任务发给另一台机器。
4. **显示真正的下载进度**。用户特指首页右上角「刷新数据」把训练好的模型从 NAS 拉到 iPhone。上拉或下拉刷新、打开漫游和自动重连共用同一下载。把草稿的 busy、transferLabel、received、total、status 和 waiting 绑定到可见的进度条，例如「厨房实景 68.2 / 176.0 MiB · 39%」。等待响应、校验、成功、失败和续传要区分。多房间显示名称和序号，不让另一个小附件覆盖进度。不要仅显示旋转图标或把上传当作下载。
5. **修正启动时的离线体验**。草稿的 loadModels 按顺序先请求实景，再加载其他附件。改为先检查全部本地文件，立刻发布可用模型和贴图，再下载缺失项。网络不可达时不应逐个阻塞，不要在 refresh 失败时丢掉可用的旧模型映射。新版本发布前同时保存旧关联与可用文件，避免元数据先切到未下载的新 ID 后离线无法看旧版。旧版显示「上次已下载」，用户可以重试新版。
6. **下载协议**。参考 [服务实现](../server/__main__.py) 和开发分支的 MediaCache.swift。GET /api/media/{id} 带 Bearer。部分文件按服务、媒体 ID 和类型隔离，保存 .part 和强 ETag。恢复时读取实际文件长度 N，请求 Range: bytes=N- 与 If-Range。206 须核对起点、总长、ETag 和 SHA-256 后追加。200 表示完整响应，截断重写；416 须先判断文件是否已完整，再决定校验或自动重试一次。旧 NAS 没有校验头时仅保证本地完整性，应在 UI 说明不支持服务器校验与续传。
7. **落盘和并发**。使用 Application Support，流式写文件和计算 SHA-256，禁止一次读入整个模型。成功后原子替换，失败保留上个可用版本。草稿已实现部分文件和摘要复用，仍需补齐校验失败自动恢复、校验与切换的一致性、磁盘不足、取消、用户清理缓存和多窗口去重。手动刷新必须重新校验本地摘要；相同不可变媒体 ID 校验成功后不得再次下载正文。远端可能原地替换文件时增加轻量元数据检查。草稿使用前台 URLSession，重启能续传与后台持续下载是两个不同的验收项。
8. **验收**。首次刷新真实大模型，记录已收字节；约 40% 时断网并强制结束 App，再打开联网刷新，确认服务收到非零偏移并返回 206。完成后核对完整 SHA-256 和模型头。再刷新两次，确认无重复模型正文流量。对测试文件分别模拟截断、相同长度篡改、ETag 改变、416、旧版 200、重连和多个入口同时请求。飞行模式冷启动后进入厨房漫游，确保已有实景、家具模型、贴图都能加载。

## 第一阶段 B · 本地扫描、编辑和补同步

- 本地快照、上传队列和媒体索引需要一致提交。草稿用 Codable JSON 原子写入，后续可迁移 SQLite。不要把 .zip、USDZ、大图编码进 JSON。可重新下载的缓存排除系统备份，尚未上传的原件不能自动清理。持久化原始扫描和关键帧后再开始烘焙，补上打包过程中被系统终止的恢复逻辑。
- 现有 `syncScan()` 已改为先在本地烘焙、复制附件并保存扫描组。UI 文案改成「保存到本机」「等待同步」「重试保存」。保存完成后再触发同步，离线也允许连续扫描多组。配对已有本地房间时提供「将本机扫描同步到此家庭」明确选项，默认不外传。
- `FurnitureEditor.save` 仍要求 house.service，需改用 saveLocal 保存 USDZ；本地可编辑家具、抽屉和物品。SearchView 改用 Household.search，去掉 service 必须存在的限制，支持别名、中文路径和语音结果。在线识别和 AI 拼合需要网络与单次同意，离线时解释不可用原因。
- 实现 LocalHome.edit，至少支持待同步组删除、布局草稿、手调、预览、应用和撤销；校验房间边界、障碍、固定家具和重复 ID。复用现有 SplitGeometry 辅助判断。明确尚未实现的拆分、拼合或 AI 建议，禁用对应入口并解释，不能静默成功。同步已有房间的位姿必须走 layout/apply，server.scene.check_edit 不允许直接改变结构。
- `LocalHome.merge`、`Room.resolveMedia`、`Household.synchronize` 是队列起点。记录本地 ID 到远端 ID 的映射，每个附件成功后落盘，同组完成才 POST /api/rooms。补全物品照片等嵌套引用，分离服务端 revision 与本地编辑版本。处理保存完成但响应丢失、重发、同一房间本机与 NAS 同改、远端刚生成新实景的情况。当前冲突只抛错，需提供保留本机副本、使用服务器版本或明确合并的操作。不要用整户数据覆写远端。未同步项存在时，断开或切换配对前提示并保留可恢复队列。
- 验收用独立测试库。离线扫描两间、编辑抽屉、搜索、退出重开、配对后补传；传一半断网、服务端另加房间、重连后检查无重复组、无丢失、无错绑。断开服务器后仍可浏览已缓存家庭。未配对时网络日志不应出现媒体或扫描外发。

## 桌面端进展 · Windows 与 Mac 共享核心

2026-12-24 已实现 [Studio 共享核心、桌面界面和构建入口](../tools/studio/README.md)。在 Windows 上已用 RTX 5080 完成合成场景 30000 步训练、真实 GPU 取消、独立家庭发布与便携包解压启动测试。在 Mac 上继续使用 tools/studio，Windows 已使用原生 WPF 前端，发布目录为仓库内的 artifacts/studio/dist。Mac 先验收 arm64 打包、Metal、文件权限、配对和休眠，再决定是否替换 Tk 界面。不要复制训练与发布逻辑。后文为初始设计目标，当前 Windows 实现不包含自动领取、优化器断点恢复或系统凭据持久化。

## 第二阶段 · iRoom Studio for Mac

**交付目标**：在 Apple Silicon Mac 上打开一个 .app，选择家庭和房间，点击一次「开始高清重建」，完成后回到手机点刷新。用户无需安装独立 Python、Brush 或运行终端命令。以下是建议设计，尚未实现。

1. 新建 SwiftUI macOS 工程，提供「这台 Mac」「已有 NAS」两种模式。本机模式由 Studio 管理内置服务，数据放 Application Support，不依赖当前工作目录。首次明确开启局域网共享后生成随机配对码，显示局域网地址、二维码及手动配对方式。已有 NAS 模式只当训练客户端，通过现有 API 读取任务并回传结果，无需给 NAS 安装 GPU 依赖。配对信息存 Keychain，日志不写令牌。
2. 打包 [服务端](../server/__main__.py) 和 [训练 worker](../tools/splat/worker.py) 所需的 Python 运行时、资源及本机 Brush。可用独立 helper 进程和 Swift Process，先验证 arm64 干净机。保留第三方许可，确认再分发条件、签名、沙盒、子进程权限和公证。Mac 上已有的 /Applications/Brush/brush_app 仅作开发验证，不能当成用户已安装。原始位姿为默认；可选精修再按需引入 PyCOLMAP。
3. 任务按服务器、房间 ID、frames ID、参数去重。有 frames 且无 splat 可排队；已有模型必须明确选择重建。自动领取任务默认关闭。显示 GPU、磁盘空间、下载量、阶段、已完成检查点、运行时长和错误。Brush CLI 非交互运行曾长时间不输出步数，不能用计时器伪造百分比。训练时防系统休眠但允许屏幕变暗，取消、崩溃和完成都要释放断言。
4. 从 GET /api/state 读取快照，下载 frames.zip 并校验。先强化 [解压器](../tools/splat/prepare_from_zip.py)，拒绝绝对路径、目录逃逸、符号链接、重复文件和超额解压；限定输出目录，校验 transforms.json 引用、有限数值和图片尺寸。每次用独立目录，避免混用旧数据。可复用已校验采集包。
5. 用 Brush 0.3.0 实测参数 SH3、种子 42、30000 步、每 15000 步导出一次。先用合成小场景跑 100 步冒烟测试。通过 [转换器](../tools/splat/ply_to_splat.py) 输出 IRGS v2，校验头、点数、文件长度和 256 MiB 上传上限；无高阶系数时提示降级 v1。上传前重新核对 frames、旧模型 ID 和 revision。下载校验新媒体成功后才 POST /api/splat，保留旧关联和 PLY 以便回滚。冲突时保留本地结果，不能盲重试。对现有 worker 的直接 attach 流程需要额外增加这些保护。
6. 测试无 Python、无 Brush 的 Mac；分别完成本机和 NAS 模式，从手机新扫到 Studio 一键训练再到手机刷新。测试中断重启、取消、低磁盘、重复点击、无效包、NAS 掉线、旧模型已更新和回滚。最终提供可启动 .app、打包脚本、运行说明与测试记录。

## 回归测试和发布边界

```sh
python3 -B -m unittest discover -s AITest/Integration -v
python3 -B -m unittest discover -s AITest/Geometry -v
python3 -B -m unittest discover -s AITest/Web -v
# 独立终端，启动一次性模拟器测试库
python3 -B -m AITest.Integration.demo
# 另一终端
xcodebuild -project iOS/iRoom.xcodeproj -scheme iRoom -destination 'platform=iOS Simulator,name=iPhone 17' -parallel-testing-enabled NO test
```

依赖与可选测试见 [3DGS 文档](../tools/splat/README.md)。记录跳过项。现有 UI 测试依赖 IROOM_TEST_URL 和 IROOM_TEST_CODE，改首页时保留测试注入并隔离 Keychain、临时库和用户数据。新增无配对冷启动、离线重开、缓存复用与分段下载测试。模拟器不能替代 LiDAR 真机。通过各阶段验收后再合并，禁止将开发分支视为已经交付的客户端。
