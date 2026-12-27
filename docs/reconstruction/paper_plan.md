# iRoom 3D 重建预印本论文推进计划（V1 Preprint → V2 期刊/会议）

> 目标：在 4 个周末内，以独立研究者身份完成一篇结构规范、数据完全脱敏、可复现的英文技术论文/系统预印本，先在 **Zenodo（获取正式 DOI）** 与 **arXiv（主分类 `cs.GR`，交叉 `cs.CV`）** 发布；后续按需补充原创算法模块升级投递正规同行评审会议或期刊。

---

## 1. 论文定位与核心叙事

- **暂定标题（Working Title）**：
  *Read Every Label: Co-Designing Active Capture and Cross-Platform Textured Surfels from Asynchronous Smartphone RGB-D and 4K Stills*
- **核心问题**：
  现有室内 3DGS / RGB-D 重建方法多面向同构视频流并以整图 PSNR 为核心指标，在真实消费级手机采集条件下，墙面易出现半透明漂浮层，且在不引入生成式超分/补字（hallucination-free）的前提下，小字标牌、说明书与电器面板几乎不可辨认。
- **核心贡献（聚焦 V1 已有扎实实证的 4 点）**：
  1. **前端可解释主动采集与异构协议**：空间覆盖引导（`CoverageGrid`，双最宽参考方向视差 + 传感器原图局部对比度 + 拒绝未落盘预览与前景遮挡误绿）与 `IRSCAN v2` 异步高分辨率 4K 静帧 + 100 Hz IMU 同步协议。
  2. **异构流物理冲突与稀疏纹理优化洞察**：定量揭示 iPhone LiDAR 在近景半透明/反光材质上相对光学三角化系统性偏深 `37–47 mm`、多圈长轨迹 ARKit 漂移高达 `295.1 px`（经闭环 Joint-BA 收敛至 `1.137 px`），以及稀疏 texel 观测下常规 Adam 的 TV/L2 正则导致高频文字模糊的问题（通过 `Sparse Tex Adam` 与光电点云融合解决）。
  3. **洁净室跨平台同口径纹理面片内核**：Apple Metal 与 Windows CUDA NVRTC（零 MSVC / 零 CUDA Toolkit 依赖）1:1 同口径可微训练器，通过 28/28 项 FP32 核对与 70/70 项中心有限差分梯度检验；RTX 3070 Ti（8 GiB VRAM）在 `1.75 GiB` 峰值显存内 5.8 分钟完成 600 帧 + 85 张 4K 全屋闭环重建。
  4. **单文件端侧实时漫游与非生成式可读性评测视角**：单文件 `IRGS v3 SH3` 在 iPhone 17 Pro Max 原生 `1320×2868` 下达 `74–89 fps`（`150–160 MiB` 内存，2,488 万像素与 Mac 逐像素零差 `MAE = 0.00000`）；定量揭示真实漂移场景下“高 PSNR 不等于小字可读”，非生成式 OCR 从 `0.0%`（Brush / 原始位姿）提升至 `88.5%–96.2%`。
- **V1 边界原则（防范围蔓延）**：
  - V1 预印本锁定当前已经验证的完整重建与漫游系统，重点补齐**无隐私公开评测集、公开强基线（Brush 0.3.0 + gsplat）、LPIPS 与测试位姿对齐评测**。
  - **V2（后续冲同行评审期刊/会议）**再引入增量算法创新（二选一或结合）：
    - 候选 A：按局部梯度/信息量自适应分配面片纹理分辨率（`0 / 4×4 / 8×8 / 16×16` 压降体积 50%+）+ 每帧仿射曝光/白平衡补偿（E04）；
    - 候选 B：结合已采集的 100 Hz IMU 元数据做运动模糊与卷帘快门联合补偿（E05）。

---

## 2. 隐私、合规与证据纪律

1. **独立个人研究边界**：全文、代码与学术账号均以 `Independent Researcher` 身份独立完成，使用个人业余时间与个人设备，不挂靠无关单位，不包含任何非公开业务信息。
2. **严格隐私脱敏**：**禁止把历史私有家庭扫描图片或任何可识别个人/家庭隐私的图像放入论文插图或公开仓库**。论文定性配图与公开评测指标全部基于全新采集的 4 组无隐私公开场景。
3. **本地私有隔离**：原始 `.iroomscan` 采集包与中间训练产物放在私有目录（如 `artifacts/studio/private_runs/paper_scans/`，不提交 git）；仅在完成逐帧隐私核查后决定公开脱敏评测集。
4. **证据诚实性**：继续遵守 [README.md](README.md) 与 [experiments.md](experiments.md) 约定——严格隔离留出视角（0 泄漏）、禁用生成式补字、报告跨 3 种子中位数与范围、明确区分代码完成 / 编译通过 / 真机通过 / 画质达标。

---

## 3. 无隐私公开评测集拍摄方案（4 组场景）

利用手边容易布置的**书架、桌面、茶几**构建 4 组完全无隐私且覆盖全论文卖点的场景：

| 编号 | 场景代号 | 道具与布景要求（100% 公开物品） | 重点考察指标 | 建议采集规模 |
|---|---|---|---|---|
| **S1** | `bookshelf` | 2–3 层公开出版书籍（含中英文书脊、小号出版社文字），前后错落 `2–3 cm` 制造深度遮挡台阶 | 多尺度印刷文字 OCR、深度断边去漂浮、边缘宽度 | 60–90 s<br>80–150 帧 + 12–25 张 4K |
| **S2** | `desk_manual` | ① 印刷清晰的**小字说明书/药盒**（中英文）；② 一包/一盒**半透明塑料膜/塑料袋包装物品**；③ 一把平放的**毫米刻度直尺/卷尺** | **主打对比图**：非生成式小字 OCR、半透明 LiDAR 偏置 vs 光电融合、独立物理尺度误差（mm） | 60–90 s<br>80–150 帧 + 12–25 张 4K |
| **S3** | `table_objects` | 干净茶几表面放 3–4 个日常容器（饮料瓶/茶罐/药瓶，带曲面小字成分表），保留一部分反光/玻璃/烤漆桌面 | 曲面小字 OCR、反光高光（`SH3` vs `SH0` 稳定性）、桌面平面度残差（mm） | 60–90 s<br>80–150 帧 + 12–25 张 4K |
| **S4** | `corner_loop` | 书架 + 旁边大块纯色白墙/茶几连贯角落（宽约 `2–3 m`），来回走**两整圈**并在结尾回到起点重叠 `3–5 s` | 纯色白墙去漂浮（对比 Brush）、多圈 ARKit 漂移闭环 BA 收敛误差 | 120–180 s<br>180–300 帧 + 25–40 张 4K |

### 拍摄自检清单
- [ ] **清场隐私**：移走快递单、发票、个人相框、带姓名笔记本、工牌；电脑/手机息屏；反光面不映出人脸或隐私背景。
- [ ] **模式与光线**：开启 App **高清模式（HD）**，室内均匀照明，避开强逆光。
- [ ] **视差与 4K 静帧**：先在 `0.8–1.5 m` 横向迈步扫整体（原地旋转不增视差）；再凑近重点文字区 `0.4–0.8 m`，每横移 `25–30 cm` **彻底停稳 2 秒**触发 4K 静帧，覆盖正面、左右 25° 与微俯仰共 `8–12` 个机位。
- [ ] **拍完验包**：导出 `.iroomscan` 至 `artifacts/studio/private_runs/paper_scans/`，运行 `python -m tools.studio.check_capture <scan>` 核查帧数、4K 静帧数与 IMU 采样率（目标 `80–120 Hz`、完整窗口 `≥ 95%`）。

---

## 4. 论文评测矩阵与补齐指标

### 对比方案（全部 3 种子：`42, 43, 44`，同划分、零测试泄漏）
1. **外部开源基线**：
   - `Brush 0.3.0`（缓存于本地 `artifacts/studio/cache/brush-0.3.0/brush_app.exe`）
   - `gsplat`（官方标准 3DGS / 2DGS 模式，作为社区主流开源强基线）
2. **内部核心消融**（沿用 E06/E07 协议）：
   - `plain_jba_eq`（同底座普通高斯 + 4K 静帧，无面片纹理）
   - `tex16_stills_raw`（未做联合 BA，直接用原始 ARKit 位姿加 4K 纹理）
   - `tex16_rgbd_jba`（联合 BA + 纹理面片，仅用 1920 RGB-D，不用 4K 静帧）
   - `e07_no_lidar`（去掉 E03 LiDAR 深度/去漂浮/法向约束）
   - `e07_compact_sh0`（仅 SH0 + `16×16` 纹理）
   - **`Ours (IRGS v3 SH3)`**（完整方案：闭环 Joint-BA + 光电融合 + E03 几何底座 + 4K 静帧 + `16×16 int8` 纹理 + Sparse Tex Adam）

### 论文指标表（每场景报告 3 种子中位数 `[min, max]`）
- **视觉保真**：留出视角 `PSNR`、`SSIM`、**`LPIPS`**（同时报告**原始留出位姿**与**冻结场景测试期位姿对齐后**的结果，消除 ARKit 测试帧刚体漂移导致的 PSNR 偏差）。
- **非生成式细节可读性**：ROI 原尺寸裁图 **非生成式 OCR 字符准确率**（Windows 侧 `RapidOCR` + Mac 侧关闭语言纠错的 Apple Vision OCR）与 `10%–90%` 边缘宽度（px）。
- **几何与物理精度**：空域漂浮率（%）、高置信深度中位误差（mm）、局部平面垂直残差（mm）、S2 场景**直尺物理刻度测距误差（mm）**。
- **效率与跨平台一致性**：训练耗时、RTX 3070 Ti 峰值显存（GiB）、MacBook M3 Pro 峰值内存、模型单文件体积（MiB）、28/28 FP32 核对误差、iPhone 真机原生帧率（P50/P95 FPS）与真机回读 MAE。

---

## 5. 4 个周末推进节奏与当前状态

| 阶段 | 目标与交付物 | 当前状态 |
|---|---|---|
| **周末 1** | 学术账号初始化 + Windows RTX 3070 Ti 评测环境就绪 + 4 组无隐私公开场景拍摄与 `check_capture` 验包 | **进行中**：ORCID ✅、Overleaf ✅、Zenodo ✅、arXiv 待 12/28 假期恢复后补注 ⏳；Windows 主评测环境（`LPIPS` / `RapidOCR` / `matplotlib` / `scipy` / `Brush 0.3.0` / `NVRTC CUDA`）已就绪并通过冒烟 ✅；4 组场景拍摄待执行 |
| **周末 2** | 编写统一论文评测批跑脚本（含 LPIPS、冻结场景测试位姿对齐、非生成式 OCR、S2 直尺物理误差、Brush & gsplat 基线及 iPhone 真机基准自动化），跑完 4 场景 × 3 种子全部实验 | **Mac / iOS 脚本已就绪**：[paper_eval_mac.py](../../tools/experiments/paper_eval_mac.py) 与 [run_iphone_bench.py](../../tools/experiments/run_iphone_bench.py) 已完成并通过单测（Windows 侧 `RapidOCR` / `LPIPS` / `gsplat` 批跑与 4 组实拍数据待跑） |
| **周末 3** | 搭建标准双栏英文 LaTeX 工程（Overleaf 兼容），脚本自动生成高清对比图（Teaser、ROI 放大格、漂浮热图、LiDAR 偏置图）与 LaTeX 表格，完成全文初稿 | 待开始 |
| **周末 4** | 全文通读润色、逐图隐私复核、整理公开精简代码包 → 发布 **Zenodo（拿正式 DOI）** + 提交 **arXiv（`cs.GR` / `cs.CV`）** 并完成 Endorsement | 待开始 |

---

## 6. Windows RTX 3070 Ti 评测环境记录（2026-12-26 实测）

- **硬件与主环境（`.venv`，零 MSVC / 零 CUDA Toolkit）**：
  - GPU：`NVIDIA GeForce RTX 3070 Ti`（8 GiB VRAM，SM 8.6）
  - Python：`3.10.6`、`torch 2.6.0+cu124`（`cuda=True`）、`torchvision 0.21.0`、`pycolmap 3.13.0`
  - 自研训练器：`tools.experiments.cuda_e07_backend`（NVRTC 运行时编译通过）
  - 评测与绘图依赖：`lpips 0.1.4`（RTX 3070 Ti GPU 前向通过；首次正式评测自动缓存 AlexNet/VGG 权重）、`rapidocr-onnxruntime 1.4.4`（合成英文文本实测识别通过，置信度 `0.965`）、`matplotlib 3.10.9`、`scipy 1.15.3`
  - 本地基线二进制：`brush-cli 0.3.0`（`artifacts/studio/cache/brush-0.3.0/brush_app.exe`）
  - 私有原始采集暂存目录（已 `.gitignore` 忽略，不入库）：`artifacts/studio/private_runs/paper_scans/`
- **`gsplat` 外部基线说明**：
  - 官方 Windows 预编译轮子目前提供 `gsplat 1.5.3+pt24cu124`（对应 PyTorch 2.4 ABI，暂无 `pt26cu124` 预编译轮子，且本机无 MSVC/nvcc 无法源码 JIT 编译）。
  - 为避免降级 `.venv` 中的 `torch 2.6.0+cu124` 影响主程序与 67 项集成测试，主环境保持干净；周末 2 如需补充 `gsplat`（3DGS / 2DGS）官方对比基线，将在独立隔离虚拟环境（如 `.venv-gsplat`，Python 3.10 + `torch 2.4.1+cu124` + 预编译 `gsplat 1.5.3+pt24cu124`）中运行，零编译器依赖且与主环境完全隔离。

---

## 7. Mac M3 Pro 与 iPhone 端评测入口（2026-12-27 已实现）

- **Mac 统一论文评测与 LaTeX 导出**（[paper_eval_mac.py](../../tools/experiments/paper_eval_mac.py)）：
  ```sh
  PYTHONPATH=. python -m tools.experiments.paper_eval_mac "$PAPER_OUT" \
    --scene "S1_bookshelf:$SCAN_S1:$SPEC_S1" \
    --scene "S2_desk_manual:$SCAN_S2:$SPEC_S2" \
    --scene "S3_table_objects:$SCAN_S3:$SPEC_S3" \
    --scene "S4_corner_loop:$SCAN_S4:$SPEC_S4" \
    --steps 1500 --seeds 42,43,44 --include-brush
  ```
  - 自动按 0 泄漏规则生成 `split.json` 与仅训练帧 `conf==2` LiDAR 初始点云；支持 `scene_spec.json` 指定 `roi`、`gt_text`、`rotate_ccw` 及 `S2` 直尺物理测距端点 `rulers`（`[{"frame_index": 0, "p1": [u1, v1], "p2": [u2, v2], "true_mm": 100.0}]`）。
  - 同时评估原始留出位姿与冻结场景 SIFT+PnP 对齐后位姿，输出 `paper_results.json`、Overleaf 兼容 `tables.tex` 与 `compare.html`。
- **iPhone 真机原生帧率与逐像素零差核对**（[run_iphone_bench.py](../../tools/experiments/run_iphone_bench.py)）：
  ```sh
  PYTHONPATH=. python -m tools.experiments.run_iphone_bench "$IPHONE_BENCH_OUT" \
    --model "S2_ours:$PAPER_OUT/S2_desk_manual/tex16_stills_jba_42/model_single.splat:$PAPER_OUT/S2_desk_manual/reference_1920/transforms.json"
  ```
  - 通过 `xcrun devicectl` 驱动 Debug 版 `DeviceIRGSBenchView`（`IROOM_BENCH_DIR`），自动拉取原生 `1320×2868` GPU/CPU/内存/热状态与 `1920×1440` 留出图，与 Mac `BenchRoaming.swift` 做逐像素 MAE 核对并自动清理手机临时目录。
