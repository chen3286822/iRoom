# iRoom

iPhone 扫描房间，在配对的 Mac 保存场景和家具库存。App 与 Web 使用同一份当前布局。默认单户、一层、中文界面。跨端数据契约见 [API.md](API.md)。

[iRoom Studio 使用与构建 · Windows RTX / macOS 共用训练核心](tools/studio/README.md)

[开发交接：iPhone 本地优先、NAS 断点续传与 Mac Studio](docs/local-first-studio.md)

> **论文发表分支与私有数据仓库 / Paper Branch & Private Data Repo**：
> - 本分支 `paper/publication` 专门用于论文研究与实验复现。
> - 私有数据集、原始 `.iroomscan` 扫描、基准包与双端（`win/`、`mac/`）实验产物统一直接通过 Git 提交至关联私有仓库 [`chen3286822/iRoom-data`](https://github.com/chen3286822/iRoom-data)（本地路径 `D:\GitProjects\iRoom-data`），**不再使用 GitHub Releases 上传**；历史 7 个 Release 已迁移回 Git 并对单文件 > `45 MiB` 采用无损分片（`scripts/chunks.py`）。

> **学术著作权与引用声明 / Academic Rights & Citation Notice**：`docs/paper/` 下的研究论文预印稿（*Band-Limited Adaptive Textured Surfels*，作者 Feifei Chen，ORCID `0009-0001-3392-415X`）及配套实验算法代码均受著作权保护，**保留所有权利（All Rights Reserved）**，仅允许非商业学术审阅与规范引用。详见 [docs/paper/ACADEMIC_RIGHTS.md](docs/paper/ACADEMIC_RIGHTS.md) 与 [CITATION.cff](CITATION.cff)。

## 第一人称漫游

只想体验示例家庭时，在仓库根目录运行 `python3 -m tools.interior.preview`，用同一台电脑的浏览器打开 http://127.0.0.1:3000/ 。这个入口只读，不连接家庭数据库。

Web 端在「设置」开启「显示示例家庭」，选择「漫游」。用 WASD 移动、拖动环视，或用房间按钮直接切换。当前版本的服务端、网页和 iOS App 需要一起更新，旧服务端提供的示例不含模型索引。

独立预览左上角会显示渲染状态。WebGL 2 初始化失败时，预览服务会尝试在本机后台使用 Chromium 渲染示例家庭。也可以打开 http://127.0.0.1:3000/?render=server 直接选择服务端渲染。服务端渲染需要安装 Playwright 和 Chromium（`python3 -m pip install playwright`、`python3 -m playwright install chromium`）。浏览器传给预览服务的只有示例房间、相机位置、朝向和画面尺寸。没有这些依赖时，页面会显示兼容模式提示。

WebGL 2 浏览器按需加载本地 Three.js、GLB、HDR 全景和材质。支持浮点渲染目标的桌面浏览器额外启用 GTAO 环境光遮蔽和 FXAA 抗锯齿。触屏设备降低渲染分辨率上限并省略后期处理。WebGL 1 使用原有拼装家具，禁用 WebGL 时使用 Canvas 示意图。

iOS 端用 RealityKit 加载随 App 分发的 USDZ，并在扫描房间包含 `room.splat` 时默认启用零依赖原生 Metal 3DGS 实景渲染（支持一键在「3DGS 实景」与「结构白模」之间切换）。示例模型与实拍重建使用各自的资源路径。服务端运行不需要安装建模工具。资源来源与重建步骤见 [室内资源](tools/interior/README.md)。

## 3DGS 照片级实景重建

**换 Mac、重训已有厨房或启用 IRGS v2** 请先看 [高清重建与迁移手册](tools/splat/README.md)。先升级服务端和客户端，再启用新版格式。

实拍房间支持 **RoomPlan 结构几何 + 3D Gaussian Splatting（3DGS）实景** 双模数字孪生：计算放在 iPhone 与 Mac，低算力 NAS 仅负责纯标准库存储与分发，无需安装 Pillow、PyTorch 等第三方依赖。

1. **iPhone 采集与打包**。仅支持新扫的 [RGB-D v2](docs/reconstruction/capture.md)。扫描时红色提示补拍，橙色提示靠近稳住，黄色提示横移，绿色代表采集条件达标，灰色代表深度不可靠。Studio 导入后生成训练标定。请同步更新手机、Studio 和服务端。[技术方案、复现与验收](docs/reconstruction/README.md) 记录当前进度。
2. **Mac Apple Silicon 训练与打包**：安装 [Brush](https://github.com/ArthurBrussee/brush)（如放在 `/Applications/Brush/brush_app`），在仓库根目录启动自动轮询 worker：

   ```sh
   python3 -m tools.splat.worker \
     --url http://<NAS-IP>:8765 \
     --code <PAIR_CODE> \
     --brush /Applications/Brush/brush_app \
     --steps 30000
   ```

   也支持上传已训练好的 `.ply` 文件：

   ```sh
   python3 -m tools.splat.worker \
     --url http://<NAS-IP>:8765 \
     --code <PAIR_CODE> \
     --upload-ply path/to/output.ply \
     --room-id <ROOM_ID> \
     --max-splats 0
   ```

   `tools/splat/ply_to_splat.py` 默认输出紧凑高精度 **`IRGS` v1** 格式（`32B` 文件头 + `32B/splat`：`float32 pos + float16 scale[3] + float16 alpha + float16 rot[4] + uint8 rgb[4]`，只保留固定颜色），同时向后兼容旧版 antimatter15 `.splat`。默认 `--max-splats 0` 不按数量截断，仍过滤低透明度点。使用 `--format irgs2` 可保留球谐系数，需要新版客户端。

3. **双端实时漫游渲染**：
   - **iOS**：[iOS/iRoom/SplatView.swift](iOS/iRoom/SplatView.swift) 原生 Metal 渲染，零第三方 SPM/MetalToolchain 依赖，sRGB 预乘混合对齐 Brush，采用屏幕原生倍率、复用缓冲区的 `16384` 桶计数排序与深度裁剪，与 RoomPlan 共享摇杆、小地图和防穿墙碰撞。
   - **Web**：[web/splat.js](web/splat.js) 零依赖 WebGL2 渲染器（离线可用，符合 `default-src 'self'` CSP），同时支持 `IRGS` v1 与旧版 `.splat`。

4. **拍摄建议**：尽量横屏持机，在房间两端和走廊内慢速平移，分 **低（地面/地柜）→ 中（台面/电器）→ 上（吊柜/天花）** 三层覆盖；对透明玻璃、不锈钢等反光物体多换 2~3 个角度，减少训练边缘区域的细长浮渣。

## 启动

Mac 需要 Python 3.9+；正式服务仅用标准库。项目根目录运行：

```sh
python3 -m server --host 0.0.0.0
```

1. Mac 打开 `http://127.0.0.1:8765`，输入终端显示的配对码。刷新网页或重新启动 App 需要重新输入。服务重启默认重新生成配对码。
2. 用 Xcode 16 或更高版本打开 `iOS/iRoom.xcodeproj`，选择 `iRoom` scheme，在 Signing & Capabilities 选择自己的 Team，按需换成唯一的 Bundle Identifier。连接支持 LiDAR 的 iPhone Pro / Pro Max（iOS 17+），运行 App。
3. 手机与 Mac 连同一可信 Wi-Fi，允许本地网络访问，填终端显示的 `http://主机名.local:8765` 和配对码。若名称不可用，改用 Mac 的局域网 IPv4 地址。没有手机时可用下方独立演示库。

只在 Mac 上用时省略 `--host 0.0.0.0`。服务默认绑定回环地址；`0.0.0.0` 会监听所有 IPv4 接口。当前 HTTP 传输未加密，所有知道配对码的客户端都有完整读写权限。不要暴露公网、设置端口转发或在不可信网络上使用。配对码不用于保护磁盘文件。

默认数据目录 `~/Library/Application Support/iRoom/`（Linux 默认 `$XDG_DATA_HOME/iRoom` 或 `~/.local/share/iRoom`），包含 `home.sqlite3` 和媒体文件。可用 `--data 路径`、`--port 端口` 或环境变量 `IROOM_HOST`、`IROOM_PORT`、`IROOM_DATA`、`IROOM_PAIR_CODE` 覆盖（命令行参数优先）。备份前先按 Ctrl+C 停止服务，备份整个目录。删除记录、取消识别或上传中断后，已经成功上传的附件不会自动删除，避免误删仍被引用的模型或照片。

## 部署到 NAS

### 方式一：Docker Compose（推荐）

适用于群晖 Container Manager、威联通 Container Station、飞牛 fnOS、绿联 UGOS、Unraid、TrueNAS 等支持 Docker 的 NAS（默认基础镜像为 `python:3.12-alpine`，可通过 `BASE_IMAGE` 覆盖，零第三方 Python 依赖，支持 `linux/amd64` 与 `linux/arm64`）。

1. 将项目文件复制到 NAS 上的目录（如 `/volume1/docker/iroom`）。
2. 复制环境变量模板并按需修改：

```sh
cp .env.example .env
```

3. 启动服务：

```sh
docker compose up -d --build
```

4. 浏览器打开 `http://<NAS-IP>:8765`，iPhone App 填入同一个地址。若 `.env` 中未设置 `IROOM_PAIR_CODE`，可通过 `docker compose logs iroom` 查看重启后生成的随机配对码；建议在 `.env` 中固定为至少 8 位英文字母或数字。

NAS 部署注意：

- **数据目录**：`data/` 目录挂载到容器内 `/data`，建议放在 NAS 本地卷（ext4/btrfs）上，避免放在 NFS/SMB 远程挂载上运行 SQLite。备份前先 `docker compose stop`，再备份整个 `data/` 目录。
- **权限**：服务默认以 `umask 0077` 写入文件。如需让数据文件归属 NAS 指定用户，可在 `docker-compose.yml` 中增加 `user: "UID:GID"` 并提前建好且授权对应 `data/` 目录。
- **反向代理 / HTTPS**：若通过 Nginx Proxy Manager、Caddy 或群晖反向代理暴露 HTTPS（或仅限 Tailscale / VPN 访问），请将上传大小限制调大（如 Nginx 的 `client_max_body_size 512m;`），否则大体积 USDZ 上传会被代理拦截。
- **本地 AI 服务**：`IROOM_AI_BASE` 当前仅允许 `https://` 或回环地址 `http://127.0.0.1` / `localhost`；若 AI 容器与 iRoom 不在同一网络命名空间，需通过 HTTPS 反代访问。
- **安全**：仍不要直接向公网暴露未加密的 HTTP 端口。

### 方式二：直接用 Python 运行

如果 NAS 已安装 Python 3.9+，无需 Docker 也可直接运行（零第三方依赖）：

```sh
IROOM_HOST=0.0.0.0 IROOM_PORT=8765 IROOM_DATA=/path/to/data IROOM_PAIR_CODE=myRoom2026 python3 -m server
```

可用 systemd / 群晖任务计划保持后台运行。

## 典型流程

- **扫描**：逐间缓慢扫描墙根、转角、门窗、家具。界面显示已识别数量、低置信度和 RoomPlan 提示，不把识别数量当成完整覆盖率。命名后保存或保持跟踪继续下一间。连续扫描在手机用 StructureBuilder 合并并导出 USDZ，同时保留每间原始 JSON、USDZ 和打包后的单个 `frames.zip`（含 `capture.json`、初始点云和同帧 RGB-D）。不需要的房间可在工具栏菜单「删除当前房间」或长按房间胶囊菜单中确认删除。上传失败时请保持 App 打开，恢复连接后刷新并重试。
- **实物**：家具「管理 → 绕拍并重建 USDZ」，按提示框选、绕拍、补不同高度视角，保持前台，完成后保存。设备还需支持 Object Capture 和摄影测量。原始绕拍照片在手机处理，仅重建模型同步到 Mac。反光、无纹理、靠墙或体积过大的家具可能无法完整重建；失败时需补拍，不使用款式库或贴图替代。App 的线框和 Web 的结构示意都不是实物模型，Web 可下载实拍 USDZ。
- **录入**：可手改名称、属性、别名，添加抽屉和物品。AI 识别需要单独选择照片、授权、勾选候选并核对名称。App 返回家具页后还需点「保存」。Web 可编辑或移动物品、审核标签、管理房间。两端同时改动时，旧版本提交被拒绝，刷新后重做编辑。
- **寻物**：输入「护照放在哪里」或使用本机中文语音。手机先获取最新数据，命中后点路径以高亮家具。查询使用名称、别名、常用同义表达、属性和近似字串，不将家庭索引发往外部模型；非通用向量问答。语音不可用时可打字。
- **拼合**：同组直接整组查看。分次扫描从「… → AI 拼合房间」选择共用门洞的两间房，授权后，用本地几何筛选与模型确认合并整个扫描组。模型只能选候选编号；没有共同开口、匹配冲突、低置信度、房间重叠时拒绝。结果受扫描质量影响；没有通用无重叠场景推断或自动拆分，重要数据先备份。
- **布局**：单间点击「改布局」，输入「书桌靠窗」「腾出活动空间」等目标，或拖动可移动家具、双指旋转。生成或保存方案不会改变当前布局。切换前后预览后再应用，旧候选归档，应用前布局存为候选。当前导出为带媒体 ID 的 JSON，不会改写原始 USDZ。约束是几何近似，不保证物理可实施，搬动前仍需核对门扇、管线和通道。

## AI 可选配置

在启动服务的进程环境中配置 `IROOM_AI_BASE`（默认 `https://api.openai.com/v1`，不含 `/chat/completions`）、`IROOM_AI_MODEL` 与 `IROOM_AI_KEY`。服务需要兼容 OpenAI Chat Completions、图片 data URL 和 JSON 文本输出。外部地址要求 HTTPS，本机回环可用 HTTP。不要把密钥写进项目、前端或手机。

未配置时，RoomPlan 类别、手工录入、库存查询、实拍重建、连续扫描和本地布局规则仍可用；外部识别、分次 AI 拼合和 AI 排序不可用。照片识别只发送本次所选照片；拼合发送候选开口摘要，排序发送目标、候选标题、家具类别和位姿。每次均需单独同意。外部服务如何留存数据取决于其政策。

## 独立演示与自动测试

```sh
python3 -m AITest.Integration.demo
```

此命令只监听 `http://127.0.0.1:18765`，配对码 `testOnly`，使用临时书房和卧室数据，不读写正式库，不访问外部模型。终止后数据不保留。模拟器只能体验非传感器流程。保持演示服务运行，在另一个终端或 Xcode 中对模拟器执行 UI 测试：

```sh
xcodebuild -project iOS/iRoom.xcodeproj -scheme iRoom -destination 'platform=iOS Simulator,name=iPhone 17' -parallel-testing-enabled NO test
```

其余测试使用临时 HTTP 服务、SQLite 和本机模型替身，需要 Pillow 和 macOS Swift/JavaScriptCore：

```sh
python3 -B -m unittest AITest.Integration.test_enhance AITest.Geometry.test_geometry AITest.Integration.test_workflow AITest.Web.test_web -v
```

模拟器、合成户型和本机模型替身不能验证 LiDAR 实测精度、绕拍质量、真实中文语音或第三方模型效果。真机验收建议连续扫描一间书房和相邻走廊，另做一次分次扫描；绕拍一件可移动家具，补拍抽屉后只勾选一件物品；在 Web 改名，手机用语音寻物；比较、应用并恢复一次布局，确认名称、库存和模型保持一致。
