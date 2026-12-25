# 论文复现、消融和验收

## 固定输入

新扫厨房、书房、客厅、卧室、卫生间各至少一组，分别覆盖小字、书脊、织物和窗景、弱光、镜面。另取开发场景调参。扫描前列出标牌真实文字、测距点、边缘、遮挡和反光区域。每场景额外保留至少 12 个清晰机位和一段连续短路径。参考照片与训练照片去近重复，按轨迹段划分，固定曝光参考和评价掩膜。验证相机用固定标记或独立定位配准，报告配准误差。不得针对每个候选单独调测试机位。

锁定数据哈希、单位、坐标、相机内参、裁剪、采样清单、初始点云来源和种子。预留帧不可用于初始化、校色或训练。采集对照用相同路径、光照、操作者和时间预算重新扫描，交替引导开启顺序。训练对照复用同一输入。真实数据和可识别的图片只保留在本地。

## 内部实验矩阵

每项先在作者样例复跑，记录仓库提交、子模块、许可证、驱动、完整命令与作者配置偏差，再在共同新场景单独开关该项。没有作者权重、目标数据或显存时标明阻塞。小场景、降分辨率只能标记为可行性测试。

|编号及原始来源|控制变量和主要观测|
|---|---|
|E00 [Brush](https://github.com/ArthurBrussee/brush) 与 [gsplat](https://github.com/nerfstudio-project/gsplat)|分别建立跨平台与 CUDA 基准，固定输入分辨率、种子、步数，另给等时间结果|
|E01 [Splatify-Anything](https://github.com/KuoFengYuan/splatify-anything)|研究视角筛选、覆盖引导与多视角融合。比较相同扫描时长的漏扫、误绿和照片数|
|E02 [COLMAP](https://github.com/colmap/colmap)|固定米制 ARKit 参考与内参，比较精修前后重投影、尺度漂移、留出边缘重影|
|E03 [DN-Splatter / AGS-Mesh](https://github.com/maturk/dn-splatter)|RGB、加深度、再加法线分开试。区分光轴深度与射线距离，屏蔽断边。测独立距离、平面残差及局部文字|
|E04 [PPISP](https://github.com/nv-tlabs/ppisp)|固定几何对照每帧成像校正，比较色偏、跨视角闪烁和中性视角输出。禁止用留出照片拟合曝光|
|E05 [BAD-Gaussians](https://github.com/WU-CVGL/BAD-Gaussians) 与 [3DGS on the Move](https://github.com/SpectacularAI/3dgs-deblur)|分开做位姿、曝光积分、卷帘快门实验。先验依赖曝光时间、IMU 对时及读出方向，缺失时明确标记。比较快扫、慢扫和静止负对照|
|E06 [LiteTex-GS](https://github.com/insightlab-CG-3DV/LiteTex-GS) 与 [TextureSplat](https://github.com/maeyounes/TextureSplat)|与普通高斯局部增密对照。固定像素预算，另测等模型体积。记录小字、显存、纹理接缝和手机渲染适配成本|
|E07 组合与移植|仅合并有效模块，逐一去除查交互。用微型固定输入核对投影、颜色、深度、损失、梯度及单步更新，然后在双平台跑完整场景|

## 判定规则

1. 优先复现相同协议的论文指标，偏差须解释。每个决策实验至少三个种子，报告每场景中位数和范围。按原项目支持的 Linux/CUDA 环境做参考，原版跑通不能作为 Mac 移植证据。
2. 固定分辨率、色域和掩膜，按帧报告 PSNR、SSIM、LPIPS。同步报告指定区域 OCR 字符正确率、10%–90% 边缘宽度、独立测距绝对误差中位数及 P95。稳定性用同一路径重投影后非遮挡静态区亮度残差和盲看视频复核。
3. 初拟门槛为组合相对 E00 的留出 LPIPS 中位数下降至少 5%，可读小字区域字符正确率提高至少 10 个百分点或达到 95%，且深度误差与闪烁不恶化超过 5%。逐场景附原尺寸裁图。出现新增虚构文字、明显漂浮、穿透或严重局部退化时暂停合入，不能靠均值抵消。
4. FP32 小样本先用绝对误差 1e-5 加相对误差 1e-4 检查可微区域，抽样有限差分核对梯度。非确定性排序及遮挡边界另测。原版收益大于重复波动时才计算收益保留率，目标至少 90%，按指标方向分别计算。收益不显著就报告不确定。
5. 同一完整输入在 36 GB Mac 和桌面 3070 各完成三次离线运行，无崩溃、内存不足或暗降分辨率。手机回读相对训练渲染 LPIPS 劣化初拟不超过 5%，同机位各场景复核，连续漫游目标 30 fps，记录设备、分辨率、P95 帧时及内存。
6. 只有双平台、端到端画质、分发许可和原始报告齐备后才能提交选型。缺证据保持未定，实验开关不进入用户界面。

## Mac 开发实验 M3 / E00 / E02

在仓库根目录使用 arm64 Python 3.11、NumPy 2.0.2、Pillow 12.3.0、PyCOLMAP 3.13.0、Xcode 和本地缓存的 Brush 0.3.0。将 OUT 设为私有目录下未使用的新路径，输入为五个原始 v2 包的绝对路径。以下为内部实验命令，不改 Studio 产品流程，不能用于正式留出集。

```sh
umask 077
python -m tools.experiments.mac_poses "$OUT" "$SCAN1" "$SCAN2" "$SCAN3" "$SCAN4" "$SCAN5"
python -m tools.experiments.train_poses "$OUT"
python -m tools.experiments.score_poses "$OUT"
python -m tools.experiments.report_poses "$OUT"
```

- 每包独立训练。按帧序号取中间连续三帧做开发评测，两端各隔一帧，另排除距离任一评测机位小于 3 cm 且转角小于 3° 的帧。按序号距离取最近的最多 32 帧训练。输入仅支持 4:3。split.json 固定源文件 SHA-256、训练、评测、排除与未用序号、种子及初始点云哈希。针对训练帧的置信度 2、0.25–6.5 m 光轴深度反投影，种子 42 抽取至多 30000 点。禁止复用全包点云。静态图、IMU 和评测图不进入训练目录。
- E00 使用原始位姿。E02 使用同一组 960×720 图、已缩放内参和相同初始点云，仅改变训练位姿。沿用 tools/splat/refine.py 的 CPU SIFT、顺序匹配、三角化和固定锚点束调整，固定内参，每 12 帧、末帧和弱观测帧固定。对可用但未收敛的求解记录 termination，不把误差下降视作验收。
- 每组种子 42、43、44，各 300 步，SH3，训练长边 640。导出 IRGS2，复用 iRoom Metal 着色器按原始评测位姿回读，按深度从远到近排序。包含黑区，以 sRGB 640×480 整图与中央 320×240 计算 PSNR 和非重叠 8×8 分块 SSIM，三个通道等权。这里只衡量导出后画面，未隔离训练渲染、量化和手机实际显示的损失。
- 用浏览器打开 OUT 下的 compare.html，保留相邻目录。results.json 含每帧数据。每次训练取三帧中位数，再按相同种子计算差值，报告差值中位及范围。两组各自中位数之差可与配对中位差不同。比较时固定输入名单与裁图，保留失败样本。新实验必须另选输出目录。

## E01 固定预算视角筛选

沿用上节环境和已完成的 M3 开发包目录。FROZEN 指向单包目录（例如 OUT/01），其中有 split.json、raw、reference 和原始位姿三个种子的模型。E01_OUT 必须是未使用的私有新目录。执行后打开其中的 compare.html，保留相邻文件。

```sh
umask 077
python -m tools.experiments.run_coverage "$SCAN1" "$FROZEN" "$E01_OUT"
```

四组共享同一个扫描包、原始位姿、评测区间、照片预算、训练参数和种子。只允许从冻结名单中的 train 和 unused 取帧，保持 evaluation、excluded 不变。每组用各自训练照片的深度与颜色重建 30000 点初始化，因此测得的是换帧和配套点云变化的合计效果。未使用全包点云。

- 原时间窗口复用 E00 模型。均匀组在候选帧序列上等距取样。优先补缺组将置信度 2、0.25–6.5 m 的深度点投到世界坐标中的 8 cm 格。单帧每格权重为该格采样数平方根除以平均光轴深度（分母至少 1 米）。按已选照片中观测该格的次数将权重乘以 1、0.55、0.2、0，逐次取总分最高帧，同分取最早帧。混合组预留一半预算给原窗口中部，再按相同规则补齐。
- 选图不看评测图、评测深度和渲染分数。事后诊断才检查评测点在训练图中的支持度。重投影深度差容许 5 cm 和 5% 中的较大者，两侧均需高置信度。支持度分母为可靠深度点，空洞率分母为整张渲染图，二者不能混用。
- 在测试用 Metal 渲染器中清除背景透明度并累计不透明度。以不透明度低于 10% 为主要空洞指标，另记 RGB 最大通道值小于 3 的比例。每个种子取三视角中位数，再取三个种子中位数，另报九次最大值。开发目标为九次均低于 5%，且整图 PSNR 和分块 SSIM 中位均不低于 E00。此项不验收真实几何、小字、独立场景或漫游。
- 本轮为独立实现的覆盖选图对照。[Splatify-Anything](https://github.com/KuoFengYuan/splatify-anything/tree/d8b59848daa64672ca1e4c0ec004e19a7e63119d) 仅在私有目录运行上游覆盖及训练质量检查。未引入其源码或声称复现完整选择器。

## E03 LiDAR 深度与法线约束消融

在安装 NumPy、Pillow 和 Xcode 的 Apple Silicon Mac 上运行，输出目录 `E03_OUT` 必须是未使用的私有路径。保留原始 ARKit 位姿与冻结训练划分（`01_cover` 使用 E01 补缺划分，`02`/`04`/`05` 使用 M3 冻结划分），校验原包与初始点云 SHA-256，留出照片与留出深度绝不进入训练目录。

```sh
umask 077
python -m tools.experiments.run_depth_e03 "$E03_OUT" \
  --case "01_cover:$SCAN1:$E01_01/cover.json:$E01_01/cover:$M3_01/reference" \
  --case "02:$SCAN2:$M3_02/split.json:$M3_02/raw:$M3_02/reference" \
  --case "04:$SCAN4:$M3_04/split.json:$M3_04/raw:$M3_04/reference" \
  --case "05:$SCAN5:$M3_05/split.json:$M3_05/raw:$M3_05/reference" \
  --steps 1000 --seeds 42,43,44 --include-brush
```

- 上游参考 [DN-Splatter / AGS-Mesh](https://github.com/maturk/dn-splatter)（提交 `4fa5410a49906ae08034cbea78c2cbf953d89f35`，Apache-2.0）依赖 Linux/CUDA，无法在 Mac 原生运行。本轮在 `tools/experiments/MetalE03Shaders.metal` 与 `MetalE03Trainer.swift` 实现独立 Apple Silicon Metal 可微 3DGS 训练器，并在 `AITest/Integration/test_depth_e03.py` 中对 58 项参数执行 FP32 中心有限差分梯度检验（`atol=1e-5, rtol=1e-4`）。
- 严格区分光轴深度（ARKit `sceneDepth` 沿 `-Z_cam`）与射线距离，256×192 深度图用最近邻像素中心上采样至 640×480，避免在深度断边产生插值伪影。五组对照固定相同 640×480 图像、原始位姿、30000 初始点云、SH3 与 1000 步预算：`brush`（Brush 0.3.0 外部对照）、`rgb`（Metal 纯 RGB 内部对照，L1 + 0.2 DSSIM）、`depth_naive`（`conf >= 1` 无断边屏蔽与去漂浮的 `LogL1` 深度）、`depth_edge`（`conf == 2` + 3×3 跳变超过 `max(3 cm, 3%)` 并膨胀 1 格的断边屏蔽 + `EdgeAwareLogL1` 深度 + 自由空间前景去漂浮）、`depth_normal`（在 `depth_edge` 上叠加边缘加权 LiDAR 平面法线约束与扁平/防膨胀尺度正则）。
- 所有导出模型统一转为 `IRGS2`，通过与 `iOS/iRoom/SplatView.swift` 一致的 Metal 着色器（`RenderDepthViews.swift`）在留出视角回读 RGB、FP32 期望光轴深度、深度标准差与前景空域不透明度，按置信度与断边分组统计测距误差、局部平面垂直 RMS、平面起伏、法线角误差、漂浮率、边缘 PSNR、梯度锐度比及 10%–90% 边宽。打开 `E03_OUT/compare.html` 目视核查，私有数据不入库。

## E06 纹理面片与 4032×3024 静态图消融

在安装 NumPy、Pillow、PyCOLMAP 和 Xcode 的 Apple Silicon Mac 上运行，输出目录 `E06_OUT` 必须是未使用的私有路径。输入为含原生 `4032×3024` 静态图的 `03`、`04`、`05` 包及其冻结 M3 划分，留出帧、隔离帧及其对应静帧均严格禁止进入联合 BA、光电点云融合或训练。

```sh
umask 077
PYTHONPATH=. python -u tools/experiments/run_hd_texture.py "$E06_OUT" \
  --case "03:$SCAN3:$M3/03/split.json:$M3/03/raw/points3d.ply" \
  --case "04:$SCAN4:$M3/04/split.json:$M3/04/raw/points3d.ply" \
  --case "05:$SCAN5:$M3/05/split.json:$M3/05/raw/points3d.ply" \
  --steps 1500 --seeds 42,43,44 --include-brush \
  --arms plain_jba_eq,tex16_stills_raw,tex16_rgbd_jba,tex16_stills_jba
```

- 上游参考 [LiteTex-GS](https://github.com/insightlab-CG-3DV/LiteTex-GS)（无许可证）与 [TextureSplat](https://github.com/maeyounes/TextureSplat)（非商用研究许可）均仅支持 CUDA，无法商用或直接运行于 Mac。本轮在 `tools/experiments/MetalE03Shaders.metal`、`MetalE03Trainer.swift` 与 `RenderDepthViews.swift` 中实现洁净室每面片 `16×16` 量化 `int8` 纹理残差（`IRGT` v1，射线与面片局部切平面 `±1.8σ` 求交双线性采样），并采用仅观测 texel 更新的 Sparse Tex Adam 与 Stage 2 几何冻结。
- 联合训练 BA（`run_joint_training_ba`）仅对训练视频帧与安全训练 4K 静帧运行 PyCOLMAP 增量重建，以训练集 ARKit 相机中心做 Umeyama Sim3 米制对齐，再将重投影误差 `< 1.5 px` 且轨迹长度 ≥ 3 的光学三角化点与外部 LiDAR 背景点融合（规避塑料袋等近景物体 LiDAR `+37–47 mm` 深度偏深）；4K 静帧按自身 Sobel 梯度能量选取高细节 `960×720` 原像素裁块并做严格主点平移。
- 全部模型均导出 `IRGS2`（纹理组另导出 `IRGT` v1），在未修改的留出 `1920×1440` 机位回读并输出原尺寸 ROI 裁图、整图、漂浮热图与深度误差热图；文字区域采用关闭语言纠错的非生成式 Apple Vision OCR（`tools/experiments/VisionOCR.swift`）计算编辑距离字符准确率。单元测试与 GPU 数值梯度/回环测试见 `AITest/Integration/test_hd_texture.py`（开启 `IROOM_RUN_GPU_TESTS=1` 运行）。

## E07 组合留一、微样本核对与单文件 `IRGS v3` 移植

1. **微样本跨平台 FP32 核对（规则 4）**：
   ```sh
   PYTHONPATH=. python tools/experiments/e07_parity.py
   # Windows RTX 3070 侧同口径核对：
   PYTHONPATH=. python tools/experiments/torch_e07_trainer.py --mode parity --device cuda --out parity_3070.json
   PYTHONPATH=. python tools/experiments/e07_parity.py --dump parity_3070.json
   ```
   固定 4 面片 × 16×16 视口 × 4×4 纹理，逐阶段检查投影、前向渲染（RGB/深度/自由空间/法线）、Stage 1/2 损失、解析梯度与单步 Adam/Sparse Tex Adam 更新（`atol=1e-5, rtol=1e-4`）。

2. **7 方案组合留一消融**：在 E06 命令基础上追加 `e07_no_lidar`（去 E03 LiDAR 深度/去漂浮/法向与法向扁平初始化）和 `e07_compact_sh0`（去 SH1..3，仅 SH0 + `16×16 int8` 纹理），3 场景 × 3 种子共 63 次训练。

3. **单文件 `IRGS v3` 与连续路径漫游帧时/闪烁基准（规则 2/5）**：
   ```sh
   PYTHONPATH=. python tools/experiments/run_e07_roaming.py "$E06_OUT" "$E07_OUT/roaming" --frames 60
   ```
   将几何与 `int8` 纹理封装为单一 32B 对齐 `IRGS v3` 文件（32B 头含 `version=3`、`count`、`tex_res`、`flags`），用 `BenchRoaming.swift`（同款 16384 桶 CPU 深度排序 + Metal 着色器）在 `1320×2868` 跑 60 帧稳态帧时并在 `960×720` 30 帧路径上计算重投影非遮挡静态区亮度 MAE 闪烁残差。自动化测试见 `AITest/Integration/test_e07_portability.py`。
