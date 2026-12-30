# 外部竞品评测清单与 Windows RTX 3070 Ti（8 GiB）复现指南

> **核心原则**：不要一开始就铺开跑 6–8 个仓库、3–10 个场景。采用 **“照镜子”快速证伪策略**：先只用 **3 个 Tier-1 竞品** 跑 **`S1_bookshelf` 单场景**，亲眼核查两个决定生死的问题后，再决定是否扩展到 Tier-2 或新采 6–10 个独立文字场景。

---

## 1. Stage-1 快速证伪目标（只跑 `S1_bookshelf`）

用原作者官方代码在同一份 `S1_bookshelf` 零泄漏输入上跑完 Tier-1 竞品，与 GT 原图及我们的修正版 **`E_v2_compact_fix`（26.5 MiB）** / **`F_v2_highcap_fix`（43.1 MiB）** 同机位并排对比，直接回答：

1. **朦胧感是不是行业共性？** 2025–2026 的顶会纹理高斯 / 文字增强 SOTA 在手持混合 RGB-D + 4K 书脊上，渲染出的 `1920×1440` 留出视角是**接近照片级清透**，还是同样存在半透明重叠朦胧感（FFT 中高频/高频能量损失、`p5/p95` 对比度压缩）？
2. **同等字节预算下谁更强？** 在相同零泄漏输入、相近磁盘体积（`~26.5 MiB` 与 `~40 MiB`）下，竞品能否在 `S1_bookshelf` 的 `shSSIM`、`roiPSNR`、`OCR%`、`CER vs GT`、`EdgeW` 上直接击败我们，还是在混合焦距 / 稀疏 4K / 8 GiB 显存下明显退化或 OOM？

---

## 2. 竞品分层清单（已按 2025–2026 文献与开源状态核查）

### Tier 1（P0 · 必跑，Stage-1 优先在 `S1_bookshelf` 上跑通）

|#|方法与发表|官方仓库|技术栈与部署方式|为什么必须测|RTX 3070 Ti (8 GiB) 显存与踩坑提示|
|---|---|---|---|---|---|
|1|**Textured Gaussians**<br>Chao et al., **CVPR 2025**|https://github.com/bchao1/textured-gaussians|PyTorch + `gsplat==1.4.0` + 2DGS + 3DGS-MCMC（WSL2 Ubuntu 22.04, Python 3.12, CUDA 12.x）|**性价比最高：装一次同时拿到 3 个官方基线**（标准 `3DGS`、标准 `2DGS`、均匀 RGBA `Textured Gaussians`），且可用 MCMC 直接控制面片总数以对齐磁盘字节数|8 GiB 上最容易跑通；先用 Track A 裁图，按目标体积控制 MCMC `cap_max`（如 ~40–50K 或等效字节数）|
|2|**A²TG** (*Adaptive Anisotropic Textured Gaussians*)<br>**ICLR 2026**|https://github.com/Rickyeeeeee/A2TG|Python 3.12 + CUDA 12.x (`conda env create -f environment.yml && python -m pip install --no-build-isolation -e .`)|**当前最直接的顶会自适应纹理高斯竞品**（梯度引导自适应纹理分辨率与宽高比），直接检验 `AdaptiveRD + MAP-GN*` 相对最新 SOTA 是否存在真实优势|单独建 Conda 环境（切勿与 `gsplat` 混装）；先用 Track A 跑默认配置与字节对齐配置，记录实际峰值显存与耗时|
|3|**STRinGS** (*Selective Text Refinement in Gaussian Splatting*)<br>Raundhal et al., **WACV 2026** (`arXiv:2512.07230`)|https://github.com/STRinGS-official/STRinGS|3DGS CUDA 子模块（`conda env create --file environment.yml && pip install submodules/*`）+ **Hi-SAM** 2D 文字掩膜预处理|**唯一直接以 3DGS 文字清晰度与 OCR/CER 为核心目标的顶会竞品**，直接检验“文字区选择性普通高斯增密”能否在同等字节预算下打赢“逐面片纹理”，以及它是否有朦胧感|**重大显存坑**：Hi-SAM 对 4K 原图推理峰值可能达 **10–16 GiB**；请先离线用 CPU 或缩至 `1920px` 生成文字掩膜（`bash text_segmentation.sh <dataset_path> <dilation_factor>`，作者推荐 dilation 约图宽 20%），释放后再单独启动 3DGS 训练即可稳住 8 GiB|

### Tier 2（P1 · 仅当 Stage-1 确认存在真实研究缺口后再跑）

|#|方法与发表|官方仓库|技术栈与部署方式|定位与价值|RTX 3070 Ti (8 GiB) 提示|
|---|---|---|---|---|---|
|4|**Content-Aware Texturing** (`gs-texturing`)<br>Papantonakis et al., **EGSR 2025**|https://github.com/graphdeco-inria/gs-texturing|`git clone --recursive`、Python 3.12、`python install.py`|与自适应纹理分配高度相关（受图像采样频率约束的尺度无关逐图元纹理）|INRIA 默认配置面向 **24 GiB VRAM**；8 GiB 上需在 Track A 上限制图像分辨率或面片上限，若仍 OOM 如实记录为显存限制或改用云端 24G 单卡补测|
|5|**BBSplat** (*BillBoard Splatting*)<br>Svitov et al., **ICCV 2025**|https://github.com/david-svitov/BBSplat|提供 Docker（`BBSplat/docker/build.sh` + `run.sh` + `bbsplat_install.sh`，含 `diff-bbsplat-rasterization` 与 `simple-knn`）|极强存储压缩能力的可学习 RGB + Alpha 纹理图元（宣称最高 ~17× 压缩），**重点检验逐图元 Alpha 贴图能否消除半透明重叠朦胧感**|优先使用作者提供的 Docker 环境（WSL2 Docker + NVIDIA Container Toolkit）避免编译冲突|
|6|**纯几何基线（终稿制表按需）**<br>`2DGS` (**SIGGRAPH 2024**) / `DN-Splatter` (**WACV 2025**)|https://github.com/hbb1/2d-gaussian-splatting<br>https://github.com/maturk/dn-splatter|标准 2DGS / DN-Splatter CUDA 扩展|仅当需要独立官方 `2DGS` 深度/网格对照或 LiDAR 先验官方对照时补跑|`2DGS` 已包含在 #1 `Textured Gaussians` 的 `gsplat` 管线中，通常无需重复安装|

### 明确排除的候选（不要浪费时间跑，仅在 Related Work 引用）

|方法|仓库 / 发表|排除原因|
|---|---|---|
|**TextureSplat**|`maeyounes/TextureSplat` (**3DV 2026**)|主打高反光 / PBR 逆渲染（metallic / roughness / tangent normal 贴图），非商用研究许可，研究目标与室内文字可读性不重合|
|**LiteTex-GS**|`insightlab-CG-3DV/LiteTex-GS` (**Pacific Graphics 2026**)|仓库缺少明确开源许可证，且核心思路与 `Textured Gaussians` / `gs-texturing` 高度重叠|
|**3DGS-LM**|`lukashoel/3DGS-LM` (**ICCV 2025**)|无纹理普通 3DGS 的 Levenberg–Marquardt 优化器（JVP 显存开销高），作为二阶优化先例引用即可|
|**Texture-GS**|`slothfulxtx/Texture-GS`|面向物体级 UV-MLP 外观编辑/换贴图，不适合多物体室内密集文字重建|
|**Gaussian Splatting on the Move** / **BAD-Gaussians** / **MoBGS**|SpectacularAI (ECCV) / ECCV 2024 / AAAI 2026|针对剧烈运动模糊/卷帘快门视频去模糊；我们的 4K 静帧为停稳触发采集，属于不同输入假设|
|**Hybrid Mesh-Gaussian** / **3D Gaussian Flats**|IJCAI 2025 / NeurIPS 2025|若后续决定转向“平面图块/网格 + 高斯混合”新路线时再拉取对照，当前文字对比阶段无需先跑|

---

## 3. Windows RTX 3070 Ti（8 GiB）运行环境建议

1. **强烈建议使用 WSL2（Ubuntu 22.04）+ NVIDIA CUDA 12.x + Conda**：
   - 以上 5 个仓库绝大多数只在 Linux 上测试编译（包含自定义 C++/CUDA 子模块与 Bash 脚本）。原生 Windows MSVC 编译极易卡在头文件、Ninja 或 PyTorch/CUDA ABI 不匹配上。
   - 确认 WSL2 内 `nvidia-smi` 和 `python -c "import torch; print(torch.cuda.is_available())"` 均正常。
2. **一仓一环境，严禁混装**：每个仓库独立 `conda env`，防止 `gsplat`、`diff-gaussian-rasterization`、`simple-knn` 版本冲突。
3. **隐私保护**：所有导出的 `.iroomscan` 解包、COLMAP 数据集、训练权重和渲染结果**仅留在本地私有目录**，禁止提交 Git 或上传第三方云端。

---

## 4. 严格公平对比协议（Apples-to-Apples）

### 4.1 统一零泄漏输入（双轨道）

> 说明：避免旧 `ds_jba_stills_1920` 4K 裁图因非中心主点（`cx=1068, cy=-294`）破坏 INRIA 中心视锥 CUDA 光栅化器，Windows 基准包由 [export_colmap_win_bench.py](../../tools/experiments/export_colmap_win_bench.py) 直接导出中心主点多相机标准 COLMAP 格式，每个场景 zip 包含三部分：

- **轨道 A（`colmap_vram8g/` · 8 GiB VRAM 友好主力对照）**：
  - `1920×1440` 训练 RGB-D + 半分辨率**中心主点** `2016×1512` 4K 静帧 + 仅训练帧融合 `points3D.bin` / `points3D.ply` + 精确 BA 位姿（`sparse/0/`）。
  - **严格排除** 3 张留出评测帧、前后保护帧与 `<3 cm && <3°` 近重复帧（零泄漏已通过 `pycolmap` 回读校验）。
- **轨道 B（`colmap_full4k/` · 原生混合分辨率压力测试）**：
  - `1920×1440` 训练 RGB-D + 未裁剪原生 `4032×3024` 4K 静帧（中心主点多相机 `cameras.bin`），用于测试竞品在异构焦距/原生分辨率下能否正常收敛或是否 OOM。如出现 OOM 或崩溃，**不擅自魔改竞品逻辑**，如实记录现象即可。
- **留出评测包（`eval_heldout/`）**：
  - 每场景严格隔离的 3 个留出评测视角：原始 ARKit 与共享冻结对齐位姿（`eval_poses.json`）、GT 原图/ROI/深度、`split.json`、`spec.json` 与 Step 1 基线对照指标，供 Windows 渲染 `1920×1440` PNG 后回传 Mac 同口径打分。

#### 4.1.1 Windows 数据包下载与校验

已上传并逐字节核验至私有 GitHub Release：
<https://github.com/chen3286822/iRoom-data/releases/tag/v2-paper-win-bench-20261228>（仓库 `chen3286822/iRoom-data`）

|资产文件名|大小|SHA-256 前缀|用途|
|---|---:|---|---|
|`S1_bookshelf_colmap_win.zip`|237.20 MiB|`060ba31e`|`S1_bookshelf`（56 RGB-D + 28 4K，`30,707` 点）|
|`S2_tea_table_colmap_win.zip`|235.01 MiB|`a30b5571`|`S2_tea_table`（56 RGB-D + 27 4K，`25,778` 点）|
|`S3_sideboard_colmap_win.zip`|186.87 MiB|`3820f618`|`S3_sideboard`（44 RGB-D + 23 4K，`21,389` 点）|
|`S1_bookshelf.iroomscan`|327.59 MiB|`5eb0f8e0`|`S1` 原始 `IRSCAN v2` 归档（留存/重导出用）|
|`S2_tea_table.iroomscan`|292.98 MiB|`a216f689`|`S2` 原始 `IRSCAN v2` 归档（留存/重导出用）|
|`S3_sideboard.iroomscan`|255.78 MiB|`16ab7dd3`|`S3` 原始 `IRSCAN v2` 归档（留存/重导出用）|
|`paper_scans_specs.zip`|1,951 B|`adbe9a25`|三场景 `spec.json` 汇总|
|`SHA256SUMS.txt`|637 B|—|上述 7 个二进制资产完整 SHA-256 校验清单|
|`release_manifest.json`|1,460 B|—|Release 元数据、字节数与完整 SHA-256|

WSL2 校验与解压提示（**务必放在 Git 仓库目录之外的本地私有目录**）：

```bash
mkdir -p ~/iroom_win_bench && cd ~/iroom_win_bench
# 使用 gh release download（需登录有权访问私有仓库 chen3286822/iRoom-data 的账号）或浏览器下载上述文件到本目录
sha256sum -c SHA256SUMS.txt
unzip S1_bookshelf_colmap_win.zip -d S1_bookshelf
```

### 4.2 双预算档位与必记元数据

每个支持容量控制的竞品尽量记录两个工作点：
1. **默认配置**（原作者论文推荐参数）；
2. **等存储字节配置**：分别对齐我们的 **`~26.5 MiB`（Compact）** 与 **`~40–43 MiB`（High-Cap）**（以实际落盘模型文件 MiB 为准，并写明格式/量化方式）。

同时统一记录：
- 实际磁盘模型体积（MiB，注明是否压缩/量化）；
- 训练峰值显存（`nvidia-smi` / `torch.cuda.max_memory_allocated()`, MiB）；
- 墙钟训练总时长（秒）及步数；
- 若出现 OOM、失败或无法支持混合焦距，保留日志并如实标注。

### 4.3 统一回读评测（回传 Mac 同口径打分）

- 使用每个竞品在 **3 个完全相同的留出评测机位**（`paper_v2_step1_diag/S1_bookshelf/shared_eval_poses.json` 中的共享冻结对齐位姿，以及原始 ARKit 位姿）渲染 `1920×1440` PNG；
- 将这 3 张 PNG（无需回传大模型）拷回 Mac，用本仓库**同一套评测脚本**计算：
  - `sh_full_psnr` / `sh_full_ssim` / `sh_roi_psnr` / `sh_roi_ssim`
  - Apple Vision OCR：`sh_ocr_sub`（子串参考）+ **`sh_cer_vs_gt_photo`**（相对 GT 原图 OCR 的全串编辑距离）
  - 10%–90% 边宽 `sh_edge_w` 与 Sobel 锐度 `sh_sharp`
  - **朦胧感量化指标**：ROI 的 `p5/p95` 强度动态范围、对比度比值（Pred std / GT std），以及 FFT 中高频（0.15–0.35）/ 高频（0.35–0.70）能量比（Pred / GT）。

---

## 5. Stage-1 决策矩阵（跑完 Tier-1 三个竞品后怎么选路）

|Stage-1 实测观察（`S1_bookshelf`）|结论判断|下一步行动|
|---|---|---|
|竞品**清晰无朦胧**，且同等字节下 OCR / SSIM 全面压过我们|说明当前朦胧感和文字瓶颈主要是我们的工程/几何表征差距，**不是未解决的学术空白**|停止硬凑新论文，吸收成熟思路强化 **iRoom 产品线**（保留已验证的 `--tex-freeze-opac` + `MAP-GN*` 收益）|
|竞品**同样存在明显朦胧感**，或在新异构混合分辨率下显存/精度/OCR **集体崩盘**|说明你真的抓到了 **2025–2026 顶会 SOTA 都未解决的真实物理痛点**|值得继续投入！围绕**竞品共同失效的精确截面**开展单点改进（或立项 **真实手机异步 4K + RGB-D 文字/计量基准 + SOTA 失效剖析** 论文），并启动 Tier-2 与 6–10 个新场景补采|
|我们仅在**小字节（`26.5 MiB`）**或**瘦身版 `MAP-GN* + AdaptiveRD`** 上显著优于竞品，而高容量持平|存在真实的 **存储预算–文字可读性–跨平台实时** 细分优势|收缩论文为 *Improving Text Legibility in Mixed-Resolution RGB-D Reconstruction under a Storage Budget*，去掉所有过强理论包装，补采 6–10 个独立场景并瞄准 **WACV / 3DV / CGF**|

---

## 6. `S1_bookshelf` RTX 3070 Ti（8 GiB · WSL2）一键运行与回传指南

使用本仓库自带的 [s1_competitors_win.py](../../tools/experiments/s1_competitors_win.py) 直接驱动官方 `Textured Gaussians`（`b7ed080`）和 `A²TG`（`90108a6`），只打包回传 6 张留出视角 PNG + `scores.json`/`stats.json`/`cfg.yml`/日志（**自动排除 `.pt`/`.ply` 权重**，整包仅约 20–40 MiB）。

> 注：RTX 3070 Ti 为 Ampere 架构（`sm_86`），**不同于 5080（`sm_120`）**，CUDA 12.1 / 12.4 / 12.8 均可直接编译；若安装源码子模块，仍建议显式设置 `export TORCH_CUDA_ARCH_LIST="8.6"` 并使用 `--no-build-isolation`。四组 1,500 步预设实测峰值显存仅约 **1.5–1.7 GiB**，8 GiB 显存余量非常充裕。

### 6.1 准备输入与代码（WSL2 Ubuntu 22.04，仓库外私有目录）

```bash
# 1. 拉取最新 iRoom（仅用于读取 tools/experiments/s1_competitors_win.py）
git clone https://github.com/chen3286822/iRoom.git ~/iRoom_code
cd ~/iRoom_code && git pull --ff-only origin main

# 2. 创建仓库外私有实验目录并下载 S1 基准包（需已登录有权访问私有仓库的 gh CLI 或浏览器下载）
mkdir -p ~/iroom_s1_3070 && cd ~/iroom_s1_3070
gh release download v2-paper-win-bench-20261228 \
  --repo chen3286822/iRoom-data \
  --pattern "S1_bookshelf_colmap_win.zip" --pattern "SHA256SUMS.txt"
grep S1_bookshelf_colmap_win.zip SHA256SUMS.txt | sha256sum -c -
unzip -o S1_bookshelf_colmap_win.zip -d S1
```

### 6.2 各自独立 Conda 环境拉取锁定版本仓库

```bash
# Textured Gaussians (CVPR 2025, commit b7ed080)
conda create -n tg python=3.10 -y && conda activate tg
git clone https://github.com/bchao1/textured-gaussians.git ~/repos/textured-gaussians
cd ~/repos/textured-gaussians && git checkout b7ed080
# 按仓库说明安装 CUDA 12.x PyTorch 与依赖（Ampere sm_86 可设 TORCH_CUDA_ARCH_LIST="8.6"）
conda deactivate

# A²TG (ICLR 2026, commit 90108a6)
conda create -n a2tg python=3.10 -y && conda activate a2tg
git clone https://github.com/Rickyeeeeee/A2TG.git ~/repos/A2TG
cd ~/repos/A2TG && git checkout 90108a6
# 按仓库 environment.yml / README 安装（切勿与 tg 共用环境）
conda deactivate
```

### 6.3 一键跑通 4 组核心预算预设（`~26.5` 与 `~43 MiB`）

默认 `--test-every 999999` 使用 **83/84 张训练图**（保留索引 0 以确保上游 `valset` 非空）；早期 5080 的私有脚本在初始化后将训练索引设为全部 84 张，直接传 `--test-every 8` 会留下 73 张，不能复现该划分。

```bash
RUNNER=~/iRoom_code/tools/experiments/s1_competitors_win.py
DATA=~/iroom_s1_3070/S1/S1_bookshelf/colmap_vram8g
EVAL=~/iroom_s1_3070/S1/S1_bookshelf/eval_heldout
WORK=~/iroom_s1_3070/runs_3070

# --- Textured Gaussians（第二组自动复用 Stage-1 2DGS 断点）---
conda activate tg
python "$RUNNER" run --preset tg_compact_1500 \
  --repo-dir ~/repos/textured-gaussians --data-dir "$DATA" --eval-dir "$EVAL" --work-dir "$WORK"
python "$RUNNER" run --preset tg_high_1500 \
  --repo-dir ~/repos/textured-gaussians --data-dir "$DATA" --eval-dir "$EVAL" --work-dir "$WORK"
conda deactivate

# --- A²TG（第二组自动复用 Stage-1 2DGS 断点）---
conda activate a2tg
python "$RUNNER" run --preset a2tg_compact_1500 \
  --repo-dir ~/repos/A2TG --data-dir "$DATA" --eval-dir "$EVAL" --work-dir "$WORK"
python "$RUNNER" run --preset a2tg_high_1500 \
  --repo-dir ~/repos/A2TG --data-dir "$DATA" --eval-dir "$EVAL" --work-dir "$WORK"
conda deactivate
```

> 可选收敛对照：如需检查更长步数是否消除朦胧感，将预设名改为 `tg_compact_7000` / `tg_high_7000` / `a2tg_compact_7000` / `a2tg_high_7000`（同样字节预算，7,000+7,000 步）。

### 6.4 打包（仅图/表/日志，不含权重）并回传 `iRoom-data`

```bash
python "$RUNNER" package --work-dir "$WORK" --out ~/iroom_s1_3070/S1_renders_3070.zip

gh release create s1-3070-renders-20261229 \
  ~/iroom_s1_3070/S1_renders_3070.zip \
  ~/iroom_s1_3070/SHA256SUMS.txt \
  --repo chen3286822/iRoom-data \
  --title "S1_bookshelf RTX 3070 Ti renders (TG + A2TG)" \
  --notes "Held-out 1920x1440 renders, scores.json, stats.json, cfg.yml, and logs only (no .pt/.ply weights)."
```

上传后在 Mac 上即可直接用同一套 Apple Vision OCR/CER 管线完成 `S1_bookshelf` 的 `TG` / `A²TG` vs `iRoom E/F` 最终裁决与肉眼并排对比图。

### 6.5 关键归因加测（给竞品拉满条件：7,000+7,000 步 & 原生 4K 轨道 B）

> 截至 2026-12-29，Mac 同口径复核已证实：在 `S1_bookshelf` `colmap_vram8g`（`2016×1512` 半分辨率静帧、`1.5k+1.5k` 步、旧基线手动使用 84/84 张）下，`iRoom E/F` OCR 为 **`65.6% / 75.4%`**（`CER vs GT图 87.4% / 83.8%`），而 `TG 5×5/7×7`、`A²TG compact/high` 和 `STRinGS (116.8 MiB)` 全部停在 **`26.2%–29.5%`**（`CER vs GT图 93.1%–95.8%`）。
>
> 用下面的对照检查步数和静帧分辨率的影响（RTX 3070 Ti `sm_86` 与 RTX 5080 `sm_120` 均可；此前 `colmap_full4k` 100 步压测峰值显存约 **`5.6 GiB`**，8 GiB 卡同样有机会跑通；5080 建环境请改用 `CUDA 12.8` + `PyTorch ≥ 2.7 cu128` + `TORCH_CUDA_ARCH_LIST="12.0"`）。

本次 5080 实测用 83/84 张。A²TG 7k 需显式传 `--upscale-stop-iter 1002`，与 1.5k 同样只在第 500、1,000 步上采样，沿用上游 `examples/fixed_mem_full_eval.py` 的节奏。仍用本项目 high 初始 6×6，并非作者完整 30k+30k 复现。上游 90108a6 的 `strategy/texture.py` 在翻倍时没有按 `max_tex_res` 截断。原 5002 截止的试跑在第六次上采样期间触发本机显存保护，不能当作 CUDA OOM 或已完成的对照。2DGS 预训练没有纹理梯度，脚本将其纹理统计起点移到阶段末尾。

对于步数，优先比较轨道 B 的 1.5k 与 7k。对于分辨率，优先比较 7k 的轨道 A 与 B。与旧轨道 A 1.5k 的比较还涉及训练图数量差异，A²TG 旧基线的细长面片阈值也不同（4.0/0.01，新批次为 6.0/0.05）。只从本机可信训练目录回读上游 YAML 和权重，下载包中的 YAML 仅供文本核对。

```bash
RUNNER=~/iRoom_code/tools/experiments/s1_competitors_win.py
DATA_A=~/iroom_s1_3070/S1/S1_bookshelf/colmap_vram8g   # 轨道 A：2016x1512 静帧
DATA_B=~/iroom_s1_3070/S1/S1_bookshelf/colmap_full4k   # 轨道 B：原生 4032x3024 4K 静帧
EVAL=~/iroom_s1_3070/S1/S1_bookshelf/eval_heldout

# 对照 1（只加步数 + 83/84 张）：colmap_vram8g 上跑 7k+7k
WORK_7K=~/iroom_s1_3070/runs_vram8g_7k
conda activate tg
python "$RUNNER" run --preset tg_high_7000 --test-every 999999 \
  --repo-dir ~/repos/textured-gaussians --data-dir "$DATA_A" --eval-dir "$EVAL" --work-dir "$WORK_7K"
conda deactivate

conda activate a2tg
python "$RUNNER" run --preset a2tg_high_7000 --test-every 999999 --upscale-stop-iter 1002 \
  --repo-dir ~/repos/A2TG --data-dir "$DATA_A" --eval-dir "$EVAL" --work-dir "$WORK_7K"
conda deactivate

# 对照 2A（只拉满原生 4K 分辨率）：colmap_full4k 上先跑 1.5k+1.5k（与既有 5080 / iRoom 同预算）
WORK_4K_1500=~/iroom_s1_3070/runs_full4k_1500
conda activate tg
python "$RUNNER" run --preset tg_high_1500 --test-every 999999 \
  --repo-dir ~/repos/textured-gaussians --data-dir "$DATA_B" --eval-dir "$EVAL" --work-dir "$WORK_4K_1500"
conda deactivate

conda activate a2tg
python "$RUNNER" run --preset a2tg_high_1500 --test-every 999999 \
  --repo-dir ~/repos/A2TG --data-dir "$DATA_B" --eval-dir "$EVAL" --work-dir "$WORK_4K_1500"
conda deactivate

# 对照 2B（原生 4K + 7k+7k 终极拉满；若显存足够再跑）
WORK_4K_7K=~/iroom_s1_3070/runs_full4k_7k
conda activate tg
python "$RUNNER" run --preset tg_high_7000 --test-every 999999 \
  --repo-dir ~/repos/textured-gaussians --data-dir "$DATA_B" --eval-dir "$EVAL" --work-dir "$WORK_4K_7K"
conda deactivate

conda activate a2tg
python "$RUNNER" run --preset a2tg_high_7000 --test-every 999999 --upscale-stop-iter 1002 \
  --repo-dir ~/repos/A2TG --data-dir "$DATA_B" --eval-dir "$EVAL" --work-dir "$WORK_4K_7K"
conda deactivate

# 分目录打包并回传（仅留出图 / 指标 / 日志，自动排除 .pt/.ply 权重）
python "$RUNNER" package --work-dir "$WORK_7K"      --out ~/iroom_s1_3070/S1_vram8g_7k_renders.zip
python "$RUNNER" package --work-dir "$WORK_4K_1500" --out ~/iroom_s1_3070/S1_full4k_1500_renders.zip
python "$RUNNER" package --work-dir "$WORK_4K_7K"   --out ~/iroom_s1_3070/S1_full4k_7k_renders.zip

gh release create s1-controls-20261229 \
  ~/iroom_s1_3070/S1_vram8g_7k_renders.zip \
  ~/iroom_s1_3070/S1_full4k_1500_renders.zip \
  ~/iroom_s1_3070/S1_full4k_7k_renders.zip \
  --repo chen3286822/iRoom-data \
  --title "S1_bookshelf controlled full-condition renders (7k & native 4K)" \
  --notes "Held-out renders, scores, stats, cfg, and logs only (no weights). For Mac Vision OCR/CER causal attribution."
```

> 说明：`package` 默认把校验清单写到同目录的 `SHA256SUMS.txt`；打包多个 zip 时若要保留全部校验行，可分别传 `--sums ~/iroom_s1_3070/SHA256SUMS_<tag>.txt`。如在 8 GiB 卡上跑 `colmap_full4k` 遇到 OOM，不要改竞品逻辑，如实保留日志并改在 5080 上跑即可。

> **2026-12-30 Windows P1 公平性对照完成（0 次 153 事件）**：已完成 `T1/T3/A1/A3` `int8` 量化审计（实际仅 `2.13–2.39M` 纹素 ≈ `11.0–11.6 MiB` RGB `int8`）、等纹素 **`TG 16×16` (`11.14M` 纹素)**、`TG 7×7 30k+30k` 收敛曲线及 **`iRoom V1 CUDA` 有/无 LiDAR 消融**（详见 [交接记录](../reconstruction/README.md)）。核心结论：**`TG 16×16`（无 LiDAR）已反超 `iRoom V1 CUDA`（有 LiDAR，`1.5k` 步）**，而 `LiDAR` 对 V1 贡献巨大（`+1.07 dB / +4.9 pp`）。

> **2026-12-30 Windows P0-1 / P0-2 公平性收口与 `iRoom-data` Git 直传迁移完成（0 次 153 事件）**：
> - 全部历史 7 个 GitHub Releases 及 P0-1 / P0-2 产物均已迁回私有仓库 `chen3286822/iRoom-data` `main`（Git 直传 + 45 MiB 无损分片，停用 GitHub Releases），Mac 端直接拉取 `win/S1_bookshelf/` 即可。
> - **`A²TG 近等纹素 7k`**（`colmap_vram8g`，`11.468M` 纹素、`+2.98%` vs `11.14M`，真实落盘 `.iq8` `IRGS2+i8` `49.56 MiB` / `FP32geom+i8` `54.04 MiB`，FP32 `185.28 MiB`）：`PSNR 21.859`、`SSIM 0.7452`、`EW 2.97 px`、`RapidOCR 37.7%` (FP32) / `32.8%` (落盘 `int8`)、`Zh 13.2%`、`CER/GT 84.7%`。
> - **`TG 16×16 原生 4K 7k`**（`colmap_full4k`，`11.136M` 纹素、`0.00%`，真实落盘 `IRGS2+i8` `47.79 MiB`）：`PSNR 21.775`、`SSIM 0.7446`、`rPSNR 18.935`、`rSSIM 0.6793`、`EW 2.57 px`、`fft_high 0.1875`、`Zh 18.4% (+5.26 pp vs 半)`、`RapidOCR 36.1%`、`CER/GT 82.8%`；满容量下原生 4K 未产生向 GT（`86.9% / Zh 100%`）的质变。
> - **S1 竞品矩阵在 Windows 端冻结**，下一步回 Mac 完成 **P0-3 双 OCR（Apple Vision + RapidOCR）与 `iRoom V2 E/F/F_chroma` 正面对决**。
