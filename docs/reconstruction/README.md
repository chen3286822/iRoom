# iRoom 室内重建方案与交接

目标是让用户在 iPhone 上看见哪些表面需要补拍，回到家在 MacBook 36 GB 或桌面 RTX 3070 上一键完成本地重建，最后在手机漫游中辨认真实面板、字样和接缝。禁用生成式补字作为验收证据。公司 5080 不参与最低配置定义。已确认本机为 M3 Pro、36 GiB 统一内存。完整训练可用预算仍需实测。

跨会话先检查 git 状态和本表。每次实验复制 [报告模板](report.md) 到独立目录，入库前去掉家庭数据。

## 2026-12-31 · N1–N8 三种子基线完成，N4 屏幕测试板与扫码正控复核

- 17:33 队列正常结束，含预处理与守护共 2,419.36 s，996 次采样最高 50.29°C，新增驱动事件 0。Windows 独立复核协议、8 份划分、种子与步数，24/24 个 IRGS v3 SH3 模型结构和 SHA-256 均通过，体积 29.64–42.72 MiB。N1–N7 联合配准通过，均使用 4K 裁块；N8 返回 `mapping_empty`，三次均仅用 23 帧 RGB-D，第二阶段静帧步数为 0。只作负例，不能计作混合训练成功。
- N4 的 100 帧 RGB-D 和 16 张 4K 全部注册，平均重投影误差 1.107 px。训练使用 56 帧、48 个原生静帧裁块和 31,576 个融合初始点。三个种子训练耗时中位 42.37 s（41.57–42.92，不含预处理），模型中位 39.53 MiB（39.48–39.69），峰值分配最高 1,032.46 MiB。未验证重建扫码或人眼可读性。
- 用户确认不再补拍，保留 N1、N8 的路径并披露间隔，不把两者当成匀速实拍已验收。N8 仅作弱纹理负例，12 个固定机位中 4 个中央半宽半高区域满足此前的低边缘、有限亮度跨度、低过曝筛查；不假设整图无字，不与文字场景合算召回率。
- 私有 `iRoom-data@a6c280e` 本地留档 `datasets/N4_serial_label/reference/`，原始 PNG 为 3456×2234，另存 JPEG 预览。`board_original.json` 记录原图字节哈希、14 个 QR、12 个 Code 128 的坐标和码值哈希。只用于评价，禁止进入训练、配准或选图。原图 QR 码值全部在实拍中复现。ZXing 3.1.1 逐帧至少匹配一个板上码：4K 28/28、RGB-D 58/169、固定留出 8/12；同一留出 OpenCV 2/12、ZBar 8/12 为非空解码，口径不同。4K 多出的 1 种未匹配值不作正解。中央裁图 RapidOCR 重现字符数中位 236.5、至少三个视角重复的混合串 39 条。以上均是原图，不是重建成绩。
- 16:53 Windows RTX 5080 / 621.47、WSL2、PyCOLMAP 3.13.0、PyTorch 2.8.0+cu128，启动 [CUDA E07 混合基线](../../AITest/IndependentScenes/train_baseline.py)。`artifacts/studio/private_runs/n_scans_20261231/e07_mixed/` 下 `protocol.json`（SHA-256 `9dee88f8…`）锁定 8 份 `split.json`、预处理和超参。N4 先行，串行三种子 42/43/44，每次 1,500 步。只复制训练白名单到临时目录，按 Studio 联合 BA 预处理（最多 56 个注册视频视角；非历史 W4 外部 COLMAP 输入），配准未通过的 RGB-D 回退单列。`watch/` 保存守护和进度日志；仅各种子 `verified.json` 表示单文件结构及散列回读通过。
- **仅训练，不作正式评分**：用户确认先开训，人工 ROI、完整行真值及独立复核尚未完成，偏离原定全部标注先冻结的顺序。保持机位不变，标注者不看模型输出，冻结标注后再开留出评测。只用 S1–S3 改方法；强网格、同字节图集、扫码、负例、手机和物理 3070 等证据待补。未决定正式内核，未改产品或发布房间。

### 初始预检

- 私有 `iRoom-data@238d195`，原包 `5266413`、`b837ad5`。在 Windows 逐包核对 54 个分片和 8 个整包（2,345,469,841 B），Studio v2 导入全部通过。1,432 帧 RGB-D 仅 N2 首帧缺完整 IMU 窗口，已排除；235 张 4K 静帧全部同步。未使用 S1–S3 做独立测试。
- [预检脚本](../../AITest/IndependentScenes/)只按元数据提名：在同步的连续 30 帧移动窗口中优先最小化最大时间间隔，同值再按速度变异与绕行程度排序。去掉路径及两端邻帧，将剩余同步序列等分 12 段，按采集清晰度依次选非相邻机位，与路径和已选机位至少相隔 3 cm。留出及路径的关联静帧一并隔离；候选训练帧和静帧按各自时间、位姿排除最近帧落在留出或相邻保护区、距离 <3 cm 且转角 <3° 的近重复，任一不合格整对剔除。
- 96 张候选原图逐字节核对，8 段路径，剩余 890 帧 RGB-D 和 157 张 4K 候选。独立复核通过不代表已经去除全部视觉近重复、人工确认清晰或验证匀速。N1、N8 段内最大间隔分别为 1.184、1.183 s；N8 原始 89 帧和 13 张静帧，划分后剩 23 帧和 5 张。
- 私有证据 `artifacts/studio/private_runs/n_scans_20261231/`：`report.md`、`n4_qr.json`、`review/audit.json` 及各场景 `draft.json`、`annotations.json`。脚本编译通过，预检与相关回归 9 通过、2 项 macOS 专属跳过。未测 Xcode、iPhone LiDAR、漫游、Metal、物理 3070，未验收画质。

复跑（仓库根目录，PowerShell，`$run` 须为不存在的私有目录；各命令成功后再运行下一条）：

```powershell
$run = 'artifacts/studio/private_runs/n_scans_recheck'
python -m AITest.IndependentScenes.check_scans D:\GitProjects\iRoom-data $run
python -m AITest.IndependentScenes.draft_views $run "$run/review"
python -m AITest.IndependentScenes.verify_views $run "$run/review"
python -m unittest AITest.IndependentScenes.test_views AITest.Integration.test_scan_motion AITest.Integration.test_paper_eval_mac.PaperEvalMacAndSwiftTests.test_leak_free_split_and_training_only_cloud AITest.Integration.test_capture_io AITest.Integration.test_coverage
```

## 2026-12-31 · W3b 结束，TALA 完整行与字节对照已复现

- **论文产物**：`f48612c` [三页英文附录](../paper/tala_evidence.pdf)、[方法、反例与复现命令](../paper/TALA_BOX_20261231.md)。私有 `iRoom-data`：`4e3d854` 完整行和同网格四组对照（322 项）、`6d6db94` OpenMVS 重编码（40 项）、`1f70b38` 1 MiB 大网格（14 项）。六张表可从私有逐行记录重算，PDF 编译与 26 项回归通过，原稿未变。
- **可支持的结论**：S2 同大网格、同覆盖时，改为逐纹素选图使相对原图 OCR 的编辑数 461→357，但框内 RGB PSNR 13.94→13.74 dB。1 MiB 只按实际字节选质，大网格 Q81 使 S2 编辑数 529→389，整包 2,326,278→2,303,860 B，完全一致仅 2/52 行。四个包独立重建字节相同。S1 收益不稳定；相同纹理预算下 S1 的 OpenMVS Q35/65 在 2 MiB 为 48 次编辑，优于多视角的 127。原生静帧贴图两场景都更准。不能声称全面领先或人眼可读。
- **W3b，S1 书架**：私有 `iRoom-data@3bb2725`，`win/S1_bookshelf/a2tg_e1_7k/tg16_full4k_7k_optical_init/`。RTX 5080 / 621.47 / WSL2，TG `b7ed080`，seed 42。84 张训练池图及相机顺序不变，32,550 个 SIFT 三角化点（轨迹中位 4，重投影中位 1.1501 px）。2DGS 7k + TG16 7k 分别 598.81 / 1,867.04 s，峰值分配 5,713.1 / 6,647.7 MiB。最终 43,500 点、11,136,000 纹素。四段守护最高 59.27°C、最低剩余 5,067 MiB，新增驱动事件 0。
- **同预算历史对照**：对齐三视角 FP32 中位数（历史 TG16 4K 7k → 光学初始化）：PSNR 21.7751→21.7801 dB、SSIM 0.7446→0.7486、ROI 18.9353→19.0056 dB；RapidOCR 目标子串 36.07%→50.82%、中文召回 18.42%→39.47%。实际回读 52.27 MiB 的 FP32 几何 + int8 纹理，对齐 / 原始位姿 PSNR 变化 +0.0022 / 0.0000 dB，对齐子串 49.18%、中文 36.84%。`tala_box_eval.recognize` 使用同一组 29 行、280 字符在对齐 int8 PNG 上交叉核对：历史→光学 194→152 次编辑，整行一致 1→5；中心、左、右、上、下少 42/44/22/43/31 次。12 张 PNG 复算、两个量化文件 SHA、私有归档 54 项及暂存对象已核验，原 W3a 明细不变。
- **边界与下一步**：W3b 只改变初始点来源的流程，不是独立的无 LiDAR 相机管线；点集、点数与主轴归一化同时变化，单种子不足以解释因果。冻结当前配置，优先按[新场景清单](../paper/CAPTURE_CHECKLIST_8SCENES.md)做独立场景和盲标，保留强网格基线及失败档；在 Mac 回补 Apple Vision、QR 原图正控与 Metal。物理 3070、Xcode、iPhone LiDAR 与真机漫游未验证，不指定正式内核。

## 2026-12-31 · Windows W3a 第二组完成，回读与点云口径修正

- `S2_tea_table`，`745821a`，RTX 5080 / 621.47 / WSL2，`A²TG 90108a6` seed 42。复用 W1 的 2DGS 7k 检查点（`3df307e8…`），保持原相机归一化，第二阶段只用 27 张 4K 静帧，7k 步、43,500 点、7,370,640 纹素。训练 4,600.5 s，峰值分配 6,559.8 MiB，守护器最高 58.79°C、剩余显存最低 4,592 MiB，训练及回读无新增驱动事件。
- 冻结对齐三视角中位数：FP32 `21.674 dB / SSIM 0.8258 / ROI 21.041 dB / EW 5.08 px`；实读 int8 `21.673 dB / SSIM 0.8258`。对齐与原始位姿量化差分别为 `−0.0009 / −0.0004 dB`，两套位姿两种精度的 RapidOCR 1.4.4 目标子串恢复率均为 `11.9%`，中文召回 `26.3%`，英数 `0%`。同检查点的 W1 TG16 E1 对齐 FP32 亦为 `11.9%`，不能据此宣称 A²TG 改善了可读性。
- **更正历史口径**：[量化器](../../tools/experiments/p0_int8_codec.py) 释放 FP32 检查点后实际读取 `fp32geom_file`（本组 `38.41 MiB`，原检查点 `122.76 MiB`）；`irgs2_file`（`33.93 MiB`）只用于计量，截断了高阶 SH，不能给它标注前者的回读画质。此前 W3a S1 实读亦为 `38.30 MiB`，不是 `33.82 MiB`。[导出器](../../tools/experiments/export_colmap_win_bench.py) 给每个 PLY 点写空轨迹，不能从 `track_len=0` 推断 100% 来自深度。W3b 的“光学”只指重新三角化初始点，仍共享基准相机；TG 的主轴归一化也随点云改变。
- 证据：私有 `iRoom-data@f524d78`，`win/S2_tea_table/a2tg_e1_7k/`，12 张留出渲染复算通过、24 项 SHA-256 与 Git 对象一致；竞品、量化、OCR 和评测回归 12 项通过。下一步 W3b S1 两阶段对照。仅开发集单种子，未验证独立场景、Apple Vision、QR、物理 3070、Xcode 或 iPhone 真机。

## 2026-12-31 · Windows 并行任务 W1 / W2 / W4 与 W3 首批完成（RTX 5080，0 次驱动异常）

- **主机与约束说明**：本机为 Windows + WSL2（`NVIDIA GeForce RTX 5080`, 16 GiB），所有 GPU 任务经 `p1_guard_host.py` 串行守护，全程 **`0` 次 `nvlddmkm` 13/14/153/4101 事件**。所有 Windows 产物仅写入 `iRoom-data/win/`，未修改 `iRoom-data/mac/`，未提交 `.pt/.iq8/.ply/.obj/.mtl/.mvs/.db` 大文件或权重。
- **已完成并归档至 `iRoom-data/win/` 的任务**：
  1. **W1 · `S2_tea_table` 满容量 `TG16 7k+7k` 与 `E1` 纯 4K 静帧对照**（`iRoom-data/win/S2_tea_table/tg16_7k/`，上游 `bchao1/textured-gaussians @ b7ed080` 零改动，同源共享融合点云 `colmap_full4k`，Stage-1 7k ckpt `3df307e8...`，`IRGS2+i8` `47.79 MiB` / FP32 `179.72 MiB`，`RapidOCR 1.4.4`, `rotate_ccw=270`）：
     - `S2_tg16_full4k_7k`（混训）：`shared_aligned` FP32 `PSNR 21.522 / SSIM 0.8366 / rPSNR 20.967 / EW 5.83 / OCR 0.0% / Zh 0.0% / En 0.0%`（`.iq8` `ΔPSNR -0.0021 dB`）；`raw_arkit` `.iq8` `OCR 2.4% / En 4.3%`。
     - `S2_tg16_e1_stills_7k`（纯 4K 静帧 `E1`）：`shared_aligned` FP32 `PSNR 21.425 / SSIM 0.8201 / EW 4.48 / Sharp 0.262 / OCR 11.9% / Zh 26.3% / En 0.0%`（`.iq8` `21.426`, `ΔPSNR +0.0005 dB`, `OCR 7.1% / Zh 15.8%`）；`raw_arkit` `.iq8` `OCR 11.9% / Zh 26.3%`（`ΔPSNR -0.0006 dB`）。
  2. **W2 · 官方传统 MVS 纹理映射 & 2DGS+OpenMVS 混合基线**（`iRoom-data/win/{S1_bookshelf,S2_tea_table}/competitors_mesh_hybrid/`，官方 `OpenMVS v2.3.0 @ ce03889e`；注：截至 `2026-12-31`，`Hybrid Mesh-Gaussian` IJCAI 2025 / arXiv:2506.06988 无公开官方仓库；`mvs-texturing @ f3374298` 已编译但在 Ubuntu 22.04 `oneTBB` 下 `mapmap_cpu` 死锁，故全部使用官方 `OpenMVS v2.3.0`）：
     - **`S1_bookshelf`**（`GT 86.9% / 100.0% / 91.3%`，对比 `.ihyb 3.315 MiB`）：`openmvs_textured`（84 帧）`107.18 MiB` `534.4s` `PSNR 13.316 / OCR 75.4% / Zh 81.6%`；`openmvs_stills_only`（28 静帧）`118.17 MiB` `15.8s` `PSNR 12.986 / OCR 86.9% / Zh 100.0%`；`2dgs_tsdf_openmvs_mesh` `193.58 MiB` `31.8s` `PSNR 16.105 / OCR 85.2%`；`2dgs_plus_openmvs_hybrid` `198.89 MiB`（`JPG95 213.31`，约 `.ihyb` 的 `60.0×`）`PSNR 16.342 / SSIM 0.4404 / OCR 86.9% / Zh 100.0%`。
     - **`S2_tea_table`**（`GT 100.0% / 100.0% / 100.0%`，对比 `.ihyb 4.733 MiB`）：`openmvs_textured`（83 帧）`127.48 MiB` `688.6s` `PSNR 10.469 / OCR 19.0% / Zh 10.5%`；`openmvs_stills_only`（27 静帧）`151.11 MiB` `28.3s` `PSNR 10.236 / OCR 76.2% / Zh 68.4%`；`2dgs_tsdf_openmvs_mesh` `171.96 MiB` `34.1s` `PSNR 18.169 / OCR 28.6%`；`2dgs_plus_openmvs_hybrid` `177.27 MiB`（`JPG95 185.81`，约 `.ihyb` 的 `37.5×`）`PSNR 18.317 / SSIM 0.5897 / OCR 31.0% / Zh 42.1%`。
  3. **W4 · `.ihyb` 跨平台字节校验与 CUDA E07 `--stage2-stills-only` `< 8 GiB` 基准**（`iRoom-data/win/rtx3070_baseline_20261230/`，代码提交 `617c0c8`，单测 `4/4` 通过）：
     - Mac `.ihyb` v1 跨平台 SHA-256 与 5× 冷加载全部通过：`S1 3.315 MiB`（`62.06 ms`）、`S2 4.733 MiB`（`93.62 ms`）、`S3 3.113 MiB`（`74.06 ms`）。
     - CUDA E07（1,500 steps, seed 42, `IRGS v3 SH3`, 峰值显存 `1,294.9–1,322.6 MiB << 8 GiB`, `0` OOM）：`S1` `mixed 34.4% / Zh 0.0%` → `stills 47.5% / Zh 26.3%`；`S2` `mixed 4.8% → stills 0.0%`（无 MAP-GN* 下 Sparse-Tex-Adam 下降）；`S3` 双 `0.0%`。**明确标记 `physical_rtx3070_verified: false`（实测于 RTX 5080）**。
  4. **W3 首批 · `S1_a2tg_e1_7k` + W3b 代码与点云审计**（`iRoom-data/win/S1_bookshelf/a2tg_e1_7k/`，`23` 文件 `SHA256SUMS` 全通过）：
     - `S1_a2tg_e1_7k`（`A2TG @ 90108a6` 零改动，纯 4K 静帧 28 图，7k 步，`43,500` pts，`tex 12→48`，`7,343,712` texels，`3,457.7 s`，峰值 `6,501 MiB`，`IRGS2+i8 33.82 MiB` / FP32 `122.35 MiB`，`reloaded_from_disk=true`，`reload_sha256_verified=true`）：`shared_aligned` FP32 `PSNR 21.220 / SSIM 0.7211 / rPSNR 18.455 / EW 2.29 / Sharp 0.486 / OCR 32.8% / Zh 5.3% / En 82.6% / CER/GT 83.3%`（`.iq8` `21.219`, `ΔPSNR -0.0008 dB`）；`raw_arkit` `.iq8` `PSNR 14.413 / OCR 36.1% / Zh 13.2% / En 82.6%`（`ΔPSNR -0.0001 dB`）。
     - **W3b 代码与点云审计**：`TG16`（`simple_trainer_textured_gaussians.py:236-238`）与 `A2TG`（`trainer.py:254-256`）在 `init_type=="sfm"` 时直接读取 `colmap_full4k/sparse/0/points3D.bin`；实查 `S1`（`30,707` 点）与 `S2`（`25,778` 点）的 **`track_len > 0` 均为 `0`**（100% 融合点）。纯光学 `S1_colmap_full4k_optical` 已在 WSL2 构建完成（`84` 张训练图，0 留出 / 0 LiDAR，CPU SIFT 三角化 **`32,550`** 点，全部 `track>=2`，中位 track `4.0`，中位重投影误差 `1.1501 px`）。
- **验证状态边界**：
  - **已验证**：Windows RTX 5080 + WSL2（`iRoom5080`）、`RapidOCR 1.4.4`、`.ihyb` 跨平台 SHA-256 与冷加载、`.iq8` 落盘回读一致性、单测 `4/4`、`0` 次 `nvlddmkm` 13/14/153/4101 事件。
  - **未验证**：macOS `Apple Vision OCR` 与 `S2` QR 解码（待 Mac 回补）、物理 `RTX 3070 (8 GiB)` 真机、Xcode 编译与 iPhone LiDAR 采集/真机漫游。
- **下一批待办（Windows 续跑 + Mac 回补）**：
  1. **W3a 第二组**：`S2_a2tg_e1_7k`（7k + `.iq8` 回读，specs 已就绪：`artifacts/studio/private_runs/w3_a2tg_optical_20261231/specs/w3a_S2_a2tg_e1_7k{,_int8}.json`），产出回传 `iRoom-data/win/S2_tea_table/a2tg_e1_7k/`。
  2. **W3b 纯光学 GPU 对照**：基于已建好的 `/opt/w3_work/S1_colmap_full4k_optical`（`32,550` 纯光学稀疏点）补跑 `Stage-1 2DGS 7k` + `Stage-2 TG16 4K 7k` + 渲染与 `.iq8` 回读（specs 已就绪：`w3b_S1_optical_{stage1_2dgs,tg16_4k_7k,tg16_4k_7k_eval,tg16_4k_7k_int8}.json`），产出补入 `iRoom-data/win/S1_bookshelf/a2tg_e1_7k/tg16_full4k_7k_optical_init/`。
  3. **Mac 回补 & 3070 真机**：Mac 端对全部 `iRoom-data/win/` 新留出 PNG 补测 `Apple Vision OCR` 与 `S2` QR 解码；在物理 `RTX 3070 8 GiB` 真机上复核 W4 基准。

## 2026-12-30 · [TALA v2.1 与 Metal 实测](../paper/TALA21_20261230.md)

Mac 已编译实跑 12 组，32 项测试通过。私有 mac/tala21_20261230 含 24 个回读校验包、求解与双 OCR 结果。S2 对原档 FixedRes 在 1 MiB 打平、2 MiB 领先，但严格近等字节下 Metal Vision 未胜。共同区域优势收窄。下一步冻结方案测新场景与完整词框，移动端和 Windows 未验证。

## 2026-12-30 · TALA v2 空间分块等预算分配、S3 重力轴圆柱修正、Metal 混合渲染原型与审计口径修正（Mac M3 Pro）

- **代码与测试状态（10 个测试套件共 `25/25` 通过，`1.313 s`，零警告）**：
  - [stage_b_adaptive_budget.py](../../tools/experiments/stage_b_adaptive_budget.py)：新增零泄漏空间分块可读性预测与分层互斥子图集分配器 **`TALA v2`**（`10 cm` 物理分块 Sobel p90/对比度/尖锐度/`best_gsd` 评分 → 贪心背包 → 每平面 `fine/mid/coarse` 严格互斥无重叠子图集 + 1 步 `q=95` 预算回填精修）。[test_stage_b_adaptive_budget.py](../../AITest/Integration/test_stage_b_adaptive_budget.py) **2/2** 通过。
  - [cylindrical_chart.py](../../tools/experiments/cylindrical_chart.py)：新增高度分带紧凑圆柱 RANSAC（`max_height_band_m`）与 `S3` ARKit 世界重力轴 `+Y = [0, 1, 0]` 对齐。[test_cylindrical_chart.py](../../AITest/Integration/test_cylindrical_chart.py) **2/2** 通过（已消除旧 `inf` 射线警告）。
  - [RenderHybridMetal.swift](../../tools/experiments/RenderHybridMetal.swift) + [metal_hybrid_bench.py](../../tools/experiments/metal_hybrid_bench.py)：**代码完成 + 编译通过 + 合成 `.ihyb` 像素对齐单测通过**（[test_metal_hybrid_bench.py](../../AITest/Integration/test_metal_hybrid_bench.py) **1/1**，`MAE < 5.0/255`，64-splat 合成帧 `Apple M3 Pro` 热加载 `1,900.9 FPS` wall / `0.11 ms` GPU；端到端单文件 `.ihyb` 直读、单遍 MRT `IRGS v3` 背景 + 24 图集射线求交 + `jointZ-v2` 形态学开运算 + 掩膜 Trilinear Mipmap）。**真实场景 `S1/S2` `metal_hybrid_bench.py` 基准尚未运行**。
- **独立审阅关键修正（全部纳入正式口径）**：
  1. **`S2` `chart 0` vs `chart 1` 根因修正（推翻旧表述）**：此前误称 `chart 1` 为主药盒面、`chart 0` 为空白桌面；实际留出 ROI 几何重投影证实 **`chart 0` 覆盖 `82.0%` 文字 ROI（`v1` 预测得分仅 `0.051`）**，而 **`chart 1` 仅覆盖 `0.3%`（得分 `1.161`）**。独立审阅单面替换实验确证：固定 2 MiB 自适应图集，仅替换 `chart 0` 即令 Vision **`26.2% → 64.3% (+38.1 pp)`**、RapidOCR **`71.4% → 81.0% (+9.6 pp)`**（估算约 `1.76 MiB`）；仅替换 `chart 1` 三个视角成绩完全不变（`0 pp`）。**结论**：`v1` 失败根源是整面统计稀释了局部文字信号，而非“大平面保底不足”。
  2. **等预算口径修正（预算上限 vs 实际落盘字节，主对手定为 `FixedRes Top1`）**：`S1 B=1 MiB` 下 `v1` 对 `UniformPhys` 为 `+14.7 pp`，但对更强的 `FixedRes Top1`（`0.88M: 75.4%/73.8%`）仅 RapidOCR `+3.2 pp`、Vision `-1.6 pp`。正式论文按**实际字节数**绘制质量–存储曲线。
  3. **LiDAR 2×2 消融表述收紧**：`ON/OFF` 为几何先验组合（surfel + 深度 + 自由空间 + 法线 + 扁平化），与初始点云存在交互；不可笼统称“文字恢复完全由训练期 LiDAR 监督决定”——`S3` 纯光学 `OFF → ON` PSNR 暴涨 `+9.56 dB`（`8.95 → 18.51`）但 OCR 仍双 `0%`。
  4. **Stage A 静态重复与 Mipmap 补充说明**：Stage A `ihyb_strict_eval.py` 静态重复误差 `0.00000` 实际在 Mipmap 关闭条件下测得 `4` 组独立配置（复用至开关两行）；`S2 GradGC` 开启 Mipmap 后 PathOCR 由 `52.4%` 降至 `48.8%`（短语命中 `13.3% → 6.7%`）。`Per-Plane Best-Still` 在 `S2` 尚存覆盖率与体积差异，待补共同覆盖区与等字节版本。
- **TALA v2 空间分块等预算曲线实测结果（`iRoom-data/mac/stage_b_v2_20261230/`，全部 `q=95`，零测试集泄漏）**：
  - 零泄漏分块排名彻底纠正了旧平面误判：`S1` top-10 分块全部命中 `chart 0`（书脊）；`S2` top-10 分块命中 `[0, 2, 4, 4, 2, 2, 4, 1, 4, 0]`（把 `ch0/ch4/ch2` 药盒局部显著抬高、剔除 `ch3` 干扰）。
  - **`S1_bookshelf`**（实际图集 MiB，`Vis / Rap / 词%`）：
    - `B=1 MiB`：`TALA v2 Top1`（`0.82M`）`73.8% / 77.0% (62.5%)`、`TALA v2 GradGC`（`0.82M`）`75.4% / 73.8%` vs `FixedRes Top1`（`0.88M`）`75.4% / 73.8% (50.0%)`、`UniformPhys`（`0.83M`）`62.3% / 62.3%`。
    - **`B=2 MiB`：`TALA v2 Top1/GradGC`（`1.48M`）`77.0% / 75.4%` — 较 `FixedRes Top1`（`1.81M`: `75.4% / 73.8%`）省 `18%` 字节且双引擎均反超 `+1.6 pp`。**
    - `B=4 MiB`：`TALA v2 Top1`（`2.15M`）`77.0% / 77.0% (62.5%/75.0%)` 与 `FixedRes Top1`（`2.66M`）持平（省 `19%` 字节）。
  - **`S2_tea_table`**（相对 `v1` 全面跃升，全部保持 `q=95`）：
    - `B=1 MiB`：`v1` `0.0% / 0.0%` → **`TALA v2 Top1`（`0.83M`）`38.1% / 76.2% (Zh 63.2%, 20%词)`**（vs `FixedRes Top1` `0.96M`: `54.8% / 78.6%`；RapidOCR 仅差 `2.4 pp` 且省 `14%` 字节）。
    - `B=2 MiB`：`v1` `26.2% / 71.4%` → **`TALA v2 Top1`（`1.74M`）`47.6% / 76.2% (Zh 73.7%, 20%词)`**、`GradGC`（`1.71M`）`52.4% / 61.9%`（仍低于 `FixedRes Top1` `1.45M`: `64.3% / 83.3%`）。
    - `B=4 MiB`：`v1` `33.3% / 69.0%` → **`TALA v2 Top1`（`3.32M`）`69.0% / 90.5%`**、`GradGC`（`3.18M`）**`71.4% (40%词) / 83.3% (60%词)`**（vs `FixedRes Top1` `3.17M`: `66.7% / 95.2%`）。
    - **`B=8 MiB`：`v1` `59.5% / 81.0%` → `TALA v2 Top1`（`5.61M`）`73.8% (40%词) / 95.2% (Zh 94.7%, 60%词)`；`TALA v2 GradGC`（`5.35M`）`81.0% / 85.7%`（`S2` 历史最高 Vision OCR）。**
  - **`S3_sideboard`**：全部平面臂仍 `0.0% / 0.0%`；修正 `up_axis=[0.0381, 0.99837, 0.04251]` 后，高度分带圆柱 RANSAC 提取 6 根紧凑圆柱（`r=19.7–80.0 mm`, `0.587 MiB`），但 **`cyl_roi_cov=0.0`（诚实负结果）**——稀疏/反光瓶罐 ROI 点云不足以自动命中目标圆柱。
- **剩余工作清单（下次会话直接接续）**：
  - **Mac 优先**：① **`TALA v2.1`**（按审阅建议改为 **4K 源图尺度分块高频评分 + 多视角可见性加权**，消除 `1.2 mm` 探测模糊与 `S2 1–2 MiB` 差距，并把胜出配置重打包 `.ihyb` 独立回读评价；顺带补 6 面 DP/枚举最优解对比贪心求解器）；② 运行真实场景 **`metal_hybrid_bench.py`**（`S1/S2` `960×720` 30 帧 FPS、`gpu_vs_cpu_mae`、双 OCR、开/关 Mipmap 各自独立的静态重复 MAE 与闪烁 MAE）；③ 补 `Per-Plane Best-Still` 共同覆盖区与等字节版本；④ 视觉复查 `fig_isobudget_{1M,2M}_{S1,S2}.png` 与 `fig_s3_cylindrical.png`；⑤ 后续研究：联合决策「每平面单视角 vs 多视角 + 纹理分辨率」。
  - **Windows（并行）**：W1 `S2` `TG16 4K 7k+7k` + `E1 7k`；W2 官方传统 MVS 纹理重建（OpenMVS / `mvs-texturing`）与官方 `Hybrid Mesh-Gaussian` 复现；W3 `A²TG + E1` 与纯光学 `TG16`；W4 RTX 3070（8 GiB）最低配置基准与 `.ihyb` 跨平台加载校验。
  - **采集 / 人工 / 真机**：冻结后采集 **6–8 个独立新场景**（≥ 12 清晰留出机位 + 漫游路径 + 公开基准 ScanNet++/STRinGS）；多参与者平衡随机盲测抄录与逐行全标注 CER；`S2` QR 解码专项（当前 `0/3` vs `GT 1/3`）；Xcode / iPhone 真机实时帧率、峰值内存与持续运行验收（均**未验证**）。

## 2026-12-30 · 阶段 A（证据闭环与口径修正）与阶段 B（等预算曲线、Mipmap 抗混叠与圆柱图集初试）完成（Mac M3 Pro）

- **代码与工程卫生修正（全部单测通过，零产品默认路径改动）**：
  - [RenderV2Views.swift](../../tools/experiments/RenderV2Views.swift) 原生支持 `IRGS v3`（SH0 `32 B/splat` 与 SH3 `128 B/splat` 自动识别及可选内嵌纹理），新建严格只读单文件评测器 [ihyb_strict_eval.py](../../tools/experiments/ihyb_strict_eval.py)（仅接收 `scene.ihyb` 与相机位姿，禁止读取 `.ply`/检查点/独立图集）。
  - [e3_multichart_atlas.py](../../tools/experiments/e3_multichart_atlas.py) 新增掩膜保护 4 级 trilinear **Mipmap 抗混叠**（`use_mipmap`）并消除 `RuntimeWarning`；[p3_eval_protocol.py](../../tools/experiments/p3_eval_protocol.py) 与 [run_p1_p2_matrix.py](../../tools/experiments/run_p1_p2_matrix.py) 消除 `range(3)` 硬编码并改用 `extra_char_ratio_vs_targets_pct`（仅全行真值才记 `hallucination_rate_pct`）；[p4_roaming_and_perf.py](../../tools/experiments/p4_roaming_and_perf.py) 移除测试集挑法函数，改为冻结 `--atlas-mode`。
  - 新增 Stage A 闭环脚本 [stage_a_closure.py](../../tools/experiments/stage_a_closure.py)、圆柱展开图集 [cylindrical_chart.py](../../tools/experiments/cylindrical_chart.py) 与 Stage B 等预算自适应分配脚本 [stage_b_adaptive_budget.py](../../tools/experiments/stage_b_adaptive_budget.py)。
- **审计口径修正**：① `.ihyb` 相对 P0 `IRGS2` 估算的**整体缩小倍数为 `1.8–2.3×`**（`~4×` 仅指背景从 `128 B` 降至 `32 B/splat`）；② `OccBg%` 统一更名为 **图集拒绝占比（`Rej%`）**（非真值遮挡误差率）；③ 此前 `LTBC` / `Hybrid-MG 1024` 严格表述为**受控风格基线**（非官方原版复现）；④ 前一轮 `V2 No-LiDAR` 实际复用融合点云，本轮已补齐真正 **2×2 LiDAR 对称消融**。
- **核心定量结果（私有归档 `iRoom-data/mac/stage_ab_20261230/`，仅 `25 MiB` 含 6 份严格 `.ihyb` 单文件，`908` 条 `SHA256SUMS` 全通过）**：
  1. **2×2 LiDAR 对称消融（`seed 42`，纯光学点云 = `S1 15,655 / S2 17,770 / S3 7,245`）**：
     - **`S1`**：纯光学+OFF（`31.60 MiB`）PSNR `15.31` / Vis `32.8%` / Rap `29.5% (Zh 10.5%)` → **纯光学+ON `20.24 (+4.93 dB)` / Vis `68.9% (+36.1 pp)` / Rap `63.9% (Zh 60.5%, +50.0 pp)`**；融合+OFF `19.16` / `41.0% / 39.3%`；融合+ON `20.65` / SSIM `0.6850` / `75.4% / 52.5%`。
     - **`S2`**：纯光学+OFF（`33.42 MiB`）`0.0% / 0.0%` → **纯光学+ON Vis `14.3%` / Rap `26.2% (Zh 15.8%)`（优于融合+ON `11.9% / 19.0% / Zh 0.0%`）**；融合+ON 整图 SSIM 最高 `0.7973`。
     - **`S3`**：纯光学+OFF（`7,245` 点）崩溃至 PSNR **`8.95`** / SSIM `0.4725` → **纯光学+ON `18.51 (+9.56 dB)`** / SSIM `0.6804`；融合+ON `20.36` / SSIM `0.7826` / Vis `16.7%`。
     - **定论**：**训练期 LiDAR 几何监督是文字恢复主因**（纯光学点云下仍提 `+36–50 pp` OCR/中文）；融合背景点主要提高全场景 SSIM 与覆盖。
  2. **严格 `.ihyb`-Only 全链路闭环 + 30 帧原生 SH0 漫游 + Mipmap 抗混叠**：
     - `S1` `mc_top1`（**`3.31 MiB`**, 冷加载 `35.4 ms`, SH0 BG `19.72 dB`）：**Vis `77.0% (3/5)` / Rap `75.4% (Zh 76.3%, 2/5)`**；`S2` `mc_top1`（**`4.73 MiB`**, `68.6 ms`, BG `18.95 dB`）：**Vis `66.7% (0/4)` / Rap `92.9% (Zh 94.7%, 2/4)`**；`S2` `mc_grad_graphcut`（**`4.55 MiB`**, `74.7 ms`）：**Vis `71.4% (40% 整词, 1/4 整句)` / Rap `85.7% (2/4)`**；`S3` `mc_top1`（**`3.11 MiB`**）：`0.0% / 0.0%`。
     - 全部 8 组**静态重复误差 `0.00000`**，可见切换率 **`0.06%–0.12%`**；**Mipmap 显著消除高频重投影混叠闪烁**：`S1` `mc_top1` `0.01003 → 0.00462 (-54%)`（内部 `0.03262 → 0.01199`, `-63%`），沿路径 30 帧 PathOCR **`60.7% → 62.3%`**（`≥60%` 帧占比 `53% → 60%`，短语命中 `97–100%`）；`S2` `mc_top1` `0.00587 → 0.00368 (-37%)`，PathOCR **`48.8% → 53.6%`**（`≥60%` 帧 `17% → 27%`）；`S2` `mc_grad_graphcut` 短语命中帧 **`13%`**（vs `mc_top1` `0%`）。
  3. **Per-Plane Best-Still 强简单基线 & `jointZ-v2` 因子拆解**：
     - `S1`（近正视平面）：`Per-Plane Best-Still`（`1.27 MiB`）与 `MC Top1`（`1.92 MiB`）打平（`77.0% / 75.4%`），且 PSNR `+0.69 dB`。
     - **`S2`（遮挡/多角度药盒）**：`Per-Plane Best-Still` 暴跌至 **`26.2% / 33.3% (ROICov 0.772)`**，而 `MC Top1` 达 **`69.0% (+42.8 pp) / 92.9% (+59.6 pp) (ROICov 0.983)`**——确证逐纹素多视角选择的净价值。
     - `jointZ-v2` 拆解：`S1` `raw_15mm` `Rej 13.97%` → `margin_only` `10.66%` / `coherence_only` `12.41%` → `coherent_full` **`9.49%`**（双因子独立贡献）；`S2` 四组均稳在 `20.79–20.85% / 69.0% / 92.9%`。
  4. **Stage B · `1 / 2 / 4 / 8 MiB` 等预算对照曲线（零泄漏训练集可读性预测 + 贪心背包）**：
     - 零泄漏预测器自动把 `S2` 药盒（`score 1.161`）与空白桌面（`0.051`）拉开 **`22.7×`** 差距。
     - **`S1`（胜出）**：`B=1 MiB` 下 `Adaptive-Legib Top1`（`0.91M`, 舍弃 3 张空白面）达 Rap **`77.0%`**（vs `FixedRes Top1` `73.8%`、`UniformPhys` `62.3%`, **`+14.7 pp`**）；`B=2 MiB` 下 `Adaptive-Legib`（`1.58–1.59M`）达 Vis **`77.0% (62.5%词)`**（vs `FixedRes` `1.80M` `75.4% (50.0%词)`）。
     - **`S2`（诚实暴露贪心分配器 v1 缺陷）**：`FixedRes Top1` 在 `B=1 MiB`（`0.96M`）即达 `54.8% / 78.6%`（vs `UniformPhys` `11.9% / 42.9%`），`B=4 MiB`（`3.17M`）达 Rap **`95.2% (Zh 94.7%)`**；而当前 `Adaptive-Legib v1`（`B=2M` 选 `[1.0, 1.0, 0.45, 0.45, 0.45, 0.65] mm`）因 `du/db` 未对面积归一、过度倾斜给小碎片面片（`charts 2–4`）而饿死大药盒主面（`chart 1` 仅 `1.0 mm`），导致 `S2` 落后于 `FixedRes Top1`（`B=2M` `26.2%/71.4%` vs `64.3%/83.3%`）。**这是极其清晰的算法改进点**：改为面积/信息量加权效益与主面最低分辨率保障后再跨新场景复验。
  5. **Stage B · `S3` 圆柱展开图集初试（诚实负结果/根因定位）**：提取 4 个圆柱（`0.22 MiB`, `cyl_roi_cov=0.0275`, OCR `0.0%`）；目视 `fig_s3_cylindrical.png` 无隐私泄漏，定位根因为 `up_axis` 误选了水平方向（圆柱薄片贴在桌面边缘），待改为 ARKit 重力垂直轴 + 实例分割后重测。

## 2026-12-30 · P1 强竞品与 LiDAR 对称消融、P2 消缝/配准矩阵、P3 协议统一与 P4 单文件 `.ihyb` + 30 帧漫游完成（Mac M3 Pro）

- **P1/P2/P3/P4 新增工具与单测（全部通过，纯 Python/NumPy/PIL，无额外重依赖）**：
  - P4：[e3_multichart_atlas.py](../../tools/experiments/e3_multichart_atlas.py) 新增 `jointZ-v2`（`joint_z_mode="coherent"`：3×3 中值尖峰剔除、`alpha >= 0.75`、距离自适应阈值 `max(20 mm, 2.5% z)`、1 px 形态学开运算）；新增单文件原子混合容器 `.ihyb` v1 [hybrid_container.py](../../tools/experiments/hybrid_container.py)（96B 32B 对齐头 + `IRGS v3` 背景 + JSON 元数据 + 图集二进制块 + 全载荷 SHA-256）与 30 帧连续漫游/性能脚本 [p4_roaming_and_perf.py](../../tools/experiments/p4_roaming_and_perf.py)。
  - P1/P2：新增 [p1_p2_competitors_and_seam.py](../../tools/experiments/p1_p2_competitors_and_seam.py)（精确 Dinic s-t 最小割 + 零辅助节点次模 alpha-expansion MRF、梯度感知/笔画保护 graph-cut、逐平面 `dz` + 亚像素 UV 配准、Red-Black SOR Poisson 融合、`LTBC Mesh+Tex` ECCV 2014 风格、`Hybrid-MG 1024 Avg/LTBC` IJCAI 2025 风格）与运行器 [run_p1_p2_matrix.py](../../tools/experiments/run_p1_p2_matrix.py)。
  - P3：统一 [CAPTURE_CHECKLIST_8SCENES.md](../paper/CAPTURE_CHECKLIST_8SCENES.md) 与 [experiments.md](experiments.md)（`S1–S3` 正式冻结为 Dev Set，新场景要求 ≥ 12 清晰留出机位 + 漫游路径 + 3 种子 + 场景级 Bootstrap CI）；新增 [p3_eval_protocol.py](../../tools/experiments/p3_eval_protocol.py)（整短语/整词率、幻觉率、Bootstrap CI、`S1` 3-Seed 双引擎复核、54 项匿名盲测人类抄录包与评分 CLI）。
- **核心定量结果（私有归档 `iRoom-data/mac/{p1_p2_20261230,p3_protocol_20261230,p4_hybrid_system_20261230}/`，共 `78 MiB`，`882` 条 `SHA256SUMS` 全通过）**：
  1. **P1 `V2` 对称 LiDAR 消融（`seed 42, gn_chroma=0`，重大诚实结论）**：
     - `S1`：`V2 F` 去 LiDAR 后 Vis `75.4% → 41.0% (-34.4 pp)`、Rap `52.5% → 39.3%`、SSIM `0.6850 → 0.5658`、EW `4.44 → 6.42 px`；`V2 F+E1` 去 LiDAR 后 Vis `82.0% → 36.1% (-45.9 pp)`、Rap `82.0% → 27.9% (-54.1 pp)`。
     - `S2`：`V2 F` Vis `11.9% → 0.0%`、Rap `19.0% → 2.4%`；`V2 F+E1` Vis `16.7% → 0.0%`、Rap `31.0% → 0.0%`（SSIM `0.7717 → 0.6539`）。
     - `S3`：`V2 F` Vis `16.7% → 0.0%`（PSNR `-2.46 dB`）；`V2 F+E1` Rap `16.7% → 0.0%`（PSNR `-2.15 dB`）。
     - **定论**：纯高斯文字恢复优势高度依赖 **LiDAR 深度/法线/surfel 几何锚定**；无 LiDAR 时 `V2 F`（`41.0%/39.3%`）与 `TG16 4K 7k`（`54.1%/36.1%`）同量级，不可将其全部归因于渲染或优化器。
  2. **P1 强竞品 vs `E3-MultiChart`（统一 `cheap_3dgs` + `jointZ-v2`）**：
     - `S1`：`LTBC Mesh+Tex (ECCV14, 0.98 MiB)` Vis `34.4% / Rap 29.5% (Zh 0%)`（2.5D 撕裂）；`Hybrid-MG 1024 Avg (5.98 MiB)` `47.5% / 54.1%`；`Hybrid-MG 1024 LTBC (6.11 MiB)` `70.5% (50.0%词, 2/5) / 77.0% (Zh 73.7%, 3/5)`；`MC Top1 (7.50 MiB 估算)` `77.0% (62.5%词, 3/5) / 75.4% (Zh 76.3%, 2/5)`。
     - `S2`：`LTBC Mesh+Tex (2.22 MiB)` `31.0% / 45.2% (Zh 21.1%, 0/4)`（药盒边缘严重撕裂）；`Hybrid-MG 1024 Avg (5.54 MiB)` **`0.0% / 0.0%`**；`Hybrid-MG 1024 LTBC (5.78 MiB)` `45.2% / 54.8% (Zh 36.8%, 0/4)`；`MC Top1 (8.46 MiB 估算)` **`69.0% / 92.9% (Zh 89.5%, 2/4)`**；`S3` 全平面/Hybrid-MGArms `ROICov=0`（`0%/0%`），`LTBC Mesh+Tex` 严重撕裂曲面瓶罐（`0%/0%`）。
  3. **P2 消缝/配准与 `jointZ-v2` 消融**：
     - **`jointZ-v2`**：`S1` 过遮挡 `OccBg` 从 `13.97%` 降至 **`9.49%`**、`ROICov` `0.554 → 0.595`、`ChartP 14.14 → 14.25`、OCR 零掉点（`77.0%/75.4%`）；`S2` 完整保留前景 3D 物体（`OccBg 20.79%`, PSNR `16.56`, SSIM `0.6890`, OCR `69.0%/92.9%`）。
     - **`S2` 接缝肉眼质变 + 整词翻倍**：`MC Top1` 左下角与二维码旁存在明显斜向黑蓝接缝；**`MC Grad-GC` / `MC LocReg+Grad-GC` / `MC LocReg+Poisson` 彻底消除该接缝**——`MC LocReg+Poisson` 将 `S2` Vision OCR 从 `69.0%` 升至 **`73.8%`**、整词 **`20.0% → 40.0%`**、整短语 **`0/4 → 1/4`**（RapidOCR `85.7% / Zh 84.2% / 2/4`，`Top4` 仅 `40.5% / 61.9%`）。**`S2` 二维码真实解码仍为 `0/3`（`GT 1/3`）**。
  4. **P3 `S1` 3-Seed（`42/43/44`）双引擎稳定性 + 匿名盲测包**：
     - `V2_E_compact`：Vision `65.6% [65.6–70.5]`、RapidOCR `55.7% [47.5–57.4]`、RapZh `42.1% [28.9–52.6]`、整词 `25.0% / 37.5%`。
     - `V2_F_highcap`：Vision `75.4% [75.4–83.6]`、RapidOCR `55.7% [52.5–57.4]`、RapZh `44.7% [36.8–52.6]`、整词 `37.5% / 62.5%`（最差种子仍稳胜 `TG16 4K 7k` `54.1%/36.1%/18.4%`）。
     - 已生成 `54` 项匿名盲测人类抄录包（`p3_protocol_20261230/blind_human_kit/`），待人工填写评分。
  5. **P4 真实单文件 `.ihyb` v1 封装与 30 帧连续漫游（Mac M3 Pro, `960×720`）**：
     - 因 SH0 `IRGS v3` 仅占 `32 B/splat`（非 `IRGS2` 的 `128 B/splat`），**真实落盘单文件 `.ihyb` 体积较 P0 估算再小 ~4×**：`S1` **`3.31 MiB`**（BG `1.40` + Atlas `1.92` + `3,319 B`, 冷加载 **`36.9 ms`**, 掩膜一致 `✅`, `reload_mae 0.056`）、`S2` **`4.73 MiB`**（BG `1.24` + Atlas `3.48` + `3,351 B`, 冷加载 **`66.6 ms`**）、`S3` **`3.11 MiB`**（BG `1.11` + Atlas `2.00` + `3,344 B`, 冷加载 **`49.7 ms`**）。相对 `TG16 4K 7k`（`47.79 MiB`）实现 **`10–14.4×` 真实单文件压缩**！
     - 30 帧连续漫游：`Metal BG` **`13.57–13.92 ms/f`（~72 fps）**，纯 NumPy CPU 版 `MC+jointZ-v2` 为 `264.75–328.92 ms/f`（待移植 Metal/CUDA 着色器以达成实时）；重投影亮度闪烁 MAE：`S1` BG `0.00211` → Hybrid `0.01005`（内部 `0.03262` / 边界 `0.01737`）、`S2` BG `0.00173` → Hybrid `0.00588`（内部 `0.00794` / 边界 `0.01298`），峰值 RSS `1,490–1,862 MiB`。
- **尚未完成 & 需在 Windows（RTX 5080 / 3070）执行的工作**：
  - **Windows**：`S2` `TG16 4K 7k+7k` 强基线补跑；`TG16/A²TG` 静态帧 `--stage2-stills-only` CUDA 版复验；RTX 3070（8 GiB）最低配置耗时/显存与 `.ihyb` 跨平台加载复现。
  - **Mac / iPhone / 人工**：`S2` QR 真实解码突破（`0/3 → >= 1/3`）；6–8 个独立新场景采集（含 ≥ 12 留出机位 + 漫游路径）与公开数据集（ScanNet++/STRinGS）外部验证；完成 `54` 项盲测人类抄录评分与逐行人工 CER；`MC+jointZ-v2` Metal/CUDA 着色器移植与 iPhone 17 Pro Max 真机实时帧率/峰值内存验收；`S3` 曲面标签/非平面文字专项方案。

## 2026-12-30 · P0 统一背景与全成本混合消融矩阵完成（Mac M3 Pro · Apple Vision + RapidOCR 1.4.4）

- **实验设计与代码/单测状态**：
  - 统一 `gn_chroma=0` 三组背景（`cheap_3dgs` 0-tex LiDAR surfel 1k、`v2_F`、`v2_F+E1` `--stage2-stills-only 1`）与冻结 `E3-MultiChart v2 Top1` 超参，新增 **高斯–图集联合深度 Z-buffer**（[e3_multichart_atlas.py](../../tools/experiments/e3_multichart_atlas.py)，`margin=15 mm`）、depth/alpha 导出（[mac_p0_dual_ocr.py](../../tools/experiments/mac_p0_dual_ocr.py)）、Apple Vision 条码/二维码解码器（[VisionBarcode.swift](../../tools/experiments/VisionBarcode.swift)）与全成本混合消融/误差分解/传统基线矩阵脚本（[p0_hybrid_ablation.py](../../tools/experiments/p0_hybrid_ablation.py)）。
  - 私有完整报告、CSV/JSON、图集与无隐私 ROI 对比图已归档至 `iRoom-data/mac/p0_hybrid_matrix_20261230/`（`265 MiB` / `163` 文件，不含 `models/` 与 `bg_exports/`；`chunks.py` `check-sizes --max-mb 48` 通过，`verify mac` 通过 **632** 条 `SHA256SUMS`）。公开文档不含任何家庭图像或模型权重。
  - 严格区分 **Atlas 增量体积/耗时** 与 **叠加背景后的估算总体积/总耗时**（尚未完成统一单文件混合序列化）；`OCR%` 仍为人工目标短语子串加权恢复率，同步报告整短语命中数、`S2` QR 真实解码率与 `PSNR` 误差分解。
- **三场景核心定量摘要（`shared_aligned` 三视角中位数）**：
  - **`S1_bookshelf`**（`rotate_ccw=0°`）：`GT` Vis `96.7% (4/5)` / Rap `86.9% (Zh 100.0%, 4/5)`；`cheap_3dgs`（`5.58 MiB / 117.7 s`）Vis/Rap `0.0%`；`v2_F`（`43.10 MiB / 241.9 s`）PSNR `20.65`、Vis `75.4% (1/5)` / Rap `52.5% (Zh 36.8%, 1/5)`；**`v2_F+E1`（`43.11 MiB / 127.2 s`）PSNR `19.21`、Vis `82.0% (1/5)` / Rap `82.0% (Zh 89.5%, 3/5)`**；`MC-only`（`1.92 MiB / 6.0 s`）Vis `88.5% (3/5)` / Rap `77.0% (Zh 84.2%, 3/5)`；`cheap_3dgs+MC (chartZ)`（`7.50 MiB / 123.7 s`）PSNR `17.77`、Vis `88.5% (3/5)` / Rap `75.4% (Zh 81.6%, 2/5)`；`cheap_3dgs+MC (jointZ)`（`7.50 MiB / 123.7 s`）PSNR `18.03`、`OccBg 13.97%`、Vis `77.0% (3/5)` / Rap `75.4% (Zh 76.3%, 2/5)`；**`v2_F+MC (jointZ)`（`45.02 MiB / 248.0 s`）PSNR `17.96`、`OccBg 14.18%`、Vis `86.9% (3/5)` / Rap `78.7% (Zh 78.9%, 2/5)`**；`v2_F+E1+MC (jointZ)`（`45.02 MiB / 133.2 s`）PSNR `17.28`、`OccBg 15.58%`、Vis `83.6% (2/5)` / Rap `77.0% (Zh 84.2%, 2/5)`；`Mesh+Texture 2.5D`（`1.68 MiB / 11.6 s`）PSNR `14.94`、Vis `32.8% (1/5)` / Rap `29.5% (Zh 0.0%, 1/5)`；`Best-Still Homography`（`4.42 MiB / 3.2 s`）PSNR `13.45`、ROICov `1.000`、Vis `98.4% (4/5)` / Rap `85.2% (Zh 97.4%, 3/5)`。
  - **`S2_tea_table`**（`rotate_ccw=270°`）：`GT` Vis `92.9% (2/4)` / Rap `100.0% (4/4)` / **QR `1/3`**（`v1`，`http://tide.315mao.com/index/index/index?id=2025-004`）；`cheap_3dgs`（`4.98 MiB / 161.2 s`）PSNR `19.82` / `0.0%`；`v2_F`（`40.32 MiB / 286.0 s`）PSNR `19.12`、Vis `11.9%` / Rap `19.0% (Zh 0.0%)`；`v2_F+E1`（`40.32 MiB / 179.5 s`）PSNR `18.67`、Vis `16.7%` / Rap `31.0% (Zh 15.8%)`；`MC-only`（`3.48 MiB / 17.6 s`）Vis `69.0% (0/4)` / Rap `92.9% (Zh 89.5%, 1/4)`；`cheap_3dgs+MC (chartZ)`（`8.46 MiB / 178.8 s`）PSNR `15.31` / SSIM `0.5768`、Vis `69.0% (0/4)` / Rap `92.9% (2/4)`；**`cheap_3dgs+MC (jointZ)`（`8.46 MiB / 178.8 s`）PSNR `16.57 (+1.26 dB)` / SSIM `0.6897 (+0.1129)`、`OccBg 20.85%`、Vis `69.0% (0/4)` / Rap `92.9% (Zh 89.5%, 2/4)`**；`v2_F+MC (jointZ)`（`43.80 MiB / 303.6 s`）PSNR `16.21` / SSIM `0.6803`、Vis `69.0%` / Rap `92.9% (2/4)`；`v2_F+E1+MC (jointZ)`（`43.80 MiB / 197.1 s`）PSNR `16.04` / SSIM `0.6745`、Vis `69.0%` / Rap `92.9% (2/4)`；`Mesh+Texture 2.5D`（`2.36 MiB / 11.7 s`）PSNR `15.33`、Vis `19.0%` / Rap `38.1% (Zh 15.8%)`；`Best-Still Homography`（`8.77 MiB / 2.2 s`）ROICov `0.000`（主平面误选地面）、Vis/Rap `0.0%`；**全部 10 组重建方法 `QR = 0/3`**。
  - **`S3_sideboard`**（`rotate_ccw=270°`，曲面负结果/边界）：`GT` Vis `80.0% (3/5)` / Rap `80.0% (Zh 61.5%, 3/5)`；`cheap_3dgs`（`4.44 MiB`）`0.0%`；`v2_F`（`36.52 MiB / 239.9 s`）PSNR `20.36`、Vis `16.7%` / Rap `0.0%`；`v2_F+E1`（`36.52 MiB / 145.4 s`）PSNR `19.54`、Vis `0.0%` / Rap `16.7%`；`MC-only` / `cheap_3dgs+MC (chartZ/jointZ)` 均 `ROICov 0.000`、Vis/Rap `0.0%`；`v2_F+MC (jointZ)`（`38.51 MiB`）Vis `16.7%` / Rap `0.0%`；`v2_F+E1+MC (jointZ)`（`38.51 MiB`）Vis `0.0%` / Rap `20.0%`；`Mesh+Texture 2.5D`（`1.81 MiB`）PSNR `12.33`、Vis/Rap `0.0%`；`Best-Still Homography`（`7.72 MiB`）ROICov `0.690`、Vis `0.0%` / Rap `26.7% (1/5)`。
- **六项决定性结论（直接回答独立审计追问）**：
  1. **`cheap_3dgs+MC (jointZ)` vs `V2+MC`**：`S2` 上 `8.46 MiB` 廉价背景 + 图集即可达到与 `V2+MC`（`43.80 MiB`）**完全一致的 OCR（`69.0% / 92.9%`）**，且 PSNR 更高（`16.57` vs `16.21/16.04 dB`）、总体积小 **`5.2×`**；`S1` 上因 `jointZ` 噪点轻微过遮挡（`OccBg 14.0–14.2%`），`v2_F+MC` 保留 Vis `86.9%` vs `cheap_3dgs+MC` `77.0%`（`+9.9 pp`），因暴露区域 `V2` 仍可读而 `cheap_3dgs` 为 `0%`。
  2. **`V2+E1` 的独立不可替代价值**：在统一 `gn_chroma=0` + `--stage2-stills-only 1` 下，纯高斯 `S1` 从 `v2_F`（`52.5% / Zh 36.8% / 1/5 / 241.9 s`）跃升至 **`v2_F+E1`（`82.0% / Zh 89.5% / 3/5 / 127.2 s`）**（RapidOCR 反超 `MC-only` `77.0%`）；`S2` RapidOCR `19.0%→31.0% (Zh 0%→15.8%)`；曲面 `S3` 上平面 `MC` `ROICov=0`（`cheap+MC 0%`），而 `v2_F` / `v2_F+E1+MC` 仍可恢复 `16.7%` Vis / `20.0%` Rap 局部字样。
  3. **`jointZ` vs `chartZ` 联合深度遮挡**：`S2` 启用高斯深度 Z-buffer（`margin=15 mm`）后保留塑料袋/毛绒等前景 3D 物体（`OccBg 20.85%`），**PSNR `+1.26 dB`（`15.31→16.57`）、SSIM `+0.1129`（`0.5768→0.6897`）且 OCR 零损失**；`S1` 暴露噪点深度轻微过遮挡问题（`OccBg 13.97%`，`cheap+MC` Vis `88.5%→77.0%`），提示 P4 需引入置信度/边缘感知深度阈值。
  4. **PSNR 误差分解证伪“纯 1–2 px 平移偏移”**：ROI 内 `±4 px` 穷举整数对齐 `ShiftGain` 仅 **`+0.17..+0.22 dB`（`S1`）与 `+0.19..+0.25 dB`（`S2`）**，而图集内部 `ChartP`（`14.13–15.68 dB`，内部 `14.10–15.66 dB`）远低于 `BgP`（`18.50–22.40 dB`）——证明低 PSNR 主要来自图集内部非平移光度、视角切换与几何拟合残差。
  5. **传统基线边界**：`Mesh+Texture 2.5D`（`1.68–2.36 MiB`）在阶梯/凸起场景严重退化（`S1 32.8%/29.5%`、`S2 19.0%/38.1%`、`S3 0%/0%`）；无泄漏 `Best-Still Homography` 仅在近正视平面 `S1` 夺魁（`98.4%/85.2%`, `ROICov 1.000`），但在 `S2` 灾难性崩溃（误选地面，`ROICov 0.000`, `0%/0%`），在 `S3` 严重裁切（`ROICov 0.690`, `0%/26.7%`）。
  6. **`S2` 二维码真实解码率**：`GT 原图` 可解 **`1/3`**（`v1`, `rotate_ccw=270°`, `conf=1.0`），**全部 10 组重建方法均为 `0/3`**——为后续 P2 局部配准 + 消缝优化提供清晰量化验收目标。
- **验证状态边界**：代码完成、单测通过、Mac M3 Pro（Metal + Apple Vision + RapidOCR `1.4.4` + VisionBarcode）已实测；**未验证**：Windows CUDA / RTX 3070 同矩阵复现、P1 强竞品（`Let There Be Color!` 全局选图、`Hybrid Mesh-Gaussian`、`S2 TG16 4K 7k+7k`、`V2` 无 LiDAR 对称消融）、P2 MRF/graph-cut 消缝与 QR 恢复、P3 6–8 个独立新场景与 3 种子/人工逐行 CER、统一单文件混合序列化、Xcode / iPhone LiDAR 真机采集与漫游端到端性能。

## 2026-12-30 · Mac 端 P0-3 双引擎 OCR 正面对决、`V2 + E1` 与 `E3-MultiChart v2` 实测（经独立审计口径收紧）

- **环境与平台验证（Apple M3 Pro · 36 GiB Metal）**：
  - 隔离安装 `rapidocr-onnxruntime==1.4.4`（清华镜像，arm64 与 Windows x64 同版本，校验 `HELLO 123` `0.996`）；全部 14 份 Mac V1/V2/chroma/prod 导出与历史缓存误差 **`0.0000 dB / 0.0000 SSIM`**。
  - 新增并单测通过：[mac_p0_dual_ocr.py](../../tools/experiments/mac_p0_dual_ocr.py)（[test_mac_p0_dual_ocr.py](../../AITest/Integration/test_mac_p0_dual_ocr.py) **2/2**）、[e3_multichart_atlas.py](../../tools/experiments/e3_multichart_atlas.py)（[test_e3_multichart_atlas.py](../../AITest/Integration/test_e3_multichart_atlas.py) **1/1**）；[MetalV2Trainer.swift](../../tools/experiments/MetalV2Trainer.swift) 新增向后兼容开关 `--stage2-stills-only <0|1>`，重编译后 `IROOM_RUN_GPU_TESTS=1 test_paper_eval_mac` **8/8 通过（含 `108/108` FP32 梯度核对）**。
- **统计口径声明（独立审计修正）**：
  - **拆分增量与总成本**：`E3-MultiChart v2` 三个场景均启用了 `bg_composited=true`，且**尚未统一背景**（`S1/S3` 用 `V2 F_chroma`，`S2` 用 Windows `2DGS 7k`）；`render_multichart_view` 当前仅做 **chart-vs-chart** Z-buffer 遮挡（未读取高斯背景深度做联合可见性判定）。下方显式区分 **Atlas 增量体积/耗时** 与 **叠加背景后的估算总体积/总耗时**（尚未经过统一混合单文件序列化）。
  - **`OCR%` 定义与规模**：当前 `OCR%` 为人工目标短语子串加权恢复率（共 **14 条短语 / 133 字 / 9 视角**：`S1` 5/61、`S2` 4/42、`S3` 5/30），**不能**等价于整张药盒逐字准确率或二维码解码率；其中 `S2 E3 Top1` 整短语完全命中率为 Vision **`0/4`**、RapidOCR **`1–2/4`**（`v0=2/4, v1=1/4, v2=2/4`）。
  - **跨场景相关性口径**：仅可主张 **“传统全图保真度指标（PSNR/SSIM）无法可靠预测细粒度文字可读性”**（`S2` 强负相关 `-0.853`，去 `E3` 后 `-0.639`；`S1` 弱 `-0.213`，去 `E3` 后 **`+0.006`**；`S3` 正相关 `+0.274`）。`S2 E3 Top1` 的 `PSNR 15.30 dB` 下降尚待几何拟合/遮挡/曝光/视角跳变误差分解。
- **核心定量结果（`shared_aligned` 三视角中位数，零锐化/零放大/零后处理，Apple Vision + RapidOCR `1.4.4` 同源裁图）**：
  - **`S1_bookshelf`（`rotate_ccw=0°`，Vision vs Rapid `ρ = 0.903 / Zh 0.872`，`PSNR vs Vision OCR ρ = -0.213`；43 项配置含同方法不同步数/量化版本）**：
    - `GT 原图`：Vision `96.7% / Zh 94.7%`，Rapid `86.9% / Zh 100.0%`，`EW 1.25 px`。
    - **`E3-MultiChart v2 Top1`**（**Atlas 增量 `1.92 MiB / 12.0 s`** + 背景 `V2 F_chroma` `43.10 MiB / 211.2 s` → **估算总计 `~45.02 MiB / ~223.2 s`**，全图图集覆盖 `29.70%`）：Vision **`96.7%` (`v0=96.7%, v1=100.0%, v2=88.5%`) / Zh `94.7%` / En `100.0%`**，Rapid **`78.7% / Zh 86.8%` / `CER_G 53.7%`**，`EW 1.44 px`，`fft_high 0.857`（`PSNR 17.61 dB`）。
    - **`E3-MultiChart v2 Top4`**（增量 `1.87 MiB / 13.1 s`，总计估算 `~44.97 MiB`）：Vision `78.7% / Zh 65.8%`，Rapid **`80.3% / Zh 68.4%`**。
    - **`iRoom V2 F_chroma`**（`43.10 MiB`, `211.2 s`）：Vision **`77.0% / Zh 68.4%`**，Rapid **`60.7% / Zh 55.3%`**（**三视角均稳胜 `TG16 4K`**，`v0/v1/v2` Vision `77.1/78.7/72.1%` vs `54.1/63.9/47.5%`，Rapid `49.2/60.7/60.7%` vs `41.0/36.1/34.4%`）；`V2 F_chroma+E1`（`131.0 s`, 快 `38%`）：`fft_high 0.084→0.101`、`Rap CER_G 80.5%→75.9%`，但缺 RGB-D 覆盖导致 `PSNR 20.58→19.36` / Vision `72.1%` / Rapid `59.0% (Zh 39.5%)`。
    - Windows 等纹素竞品（同表同口径；注 `1,719.4 s` 为 TG16 Stage-2 耗时，非端到端统一计时，且 LiDAR 先验/硬件不完全对称）：`TG 16×16 半 7k (disk i8, 47.79 MiB)` Vision `55.7% / Zh 36.8%`、Rapid `37.7% / Zh 13.2%`；`TG 16×16 4K 7k (47.79 MiB)` Vision `54.1% / Zh 39.5%`、Rapid `36.1% / Zh 18.4%`；`E1 纯4K静帧 TG16` Rapid **`52.46%`**（与 `V2 F_chroma` 差距收窄至 `8.20 pp`）；`A²TG 等纹素 7k (49.56 MiB)` Vision `44.3% / Zh 28.9%`、Rapid `32.8% / Zh 13.2%`；`TG 7×7 30k+30k (13.44 MiB)` Vision `39.3% / Zh 15.8%`、Rapid `34.4% / Zh 7.9%`；`STRinGS 3k` `29.5% / 0.0%`；`iRoom V1 CUDA LiDAR` Vision `59.0% / Zh 42.1%`、Rapid `36.1% / Zh 5.3%`（vs `no LiDAR` `36.1% / 5.3%` & `29.5% / 0.0%`）。
    - **跨平台 RapidOCR 核验（Mac arm64 vs Windows x64）**：`TG 16×16 半/4K`、`A²TG iso`、`TG 7×7 30k`、`V1 nolidar`、`GT` 均为 `ΔPSNR = 0.0000`、`ΔOCR = 0.00 pp`（**`win_v1_cuda_lidar` 存在 `+1.64 pp` 临界串差异**）。
  - **`S2_tea_table`（`rotate_ccw=270°`，Vision vs Rapid `ρ = 0.945`，`PSNR vs Vision OCR ρ = -0.853`）**：
    - `GT 原图`：Vision `92.9% / Zh 84.2%`，Rapid `100.0% / Zh 100.0%`。
    - **`E3-MultiChart v2 Top1`**（**Atlas 增量 `3.48 MiB / 25.0 s`** + 背景 Win `2DGS 7k` `9.79 MiB / 663.0 s` → **估算总计 `~13.27 MiB`**，全图图集覆盖 `84.10%`）：Vision **`69.0%` (`v0=61.9%, v1=69.0%, v2=73.8%`, 整短语 `0/4`) / Zh `63.2%` / `CER_G 36.7%`**，Rapid **`92.9%` (整短语 `1–2/4`) / Zh `89.5%` / `CER_G 37.8%`**，`EW 2.02 px`（`PSNR 15.30 dB`；药盒 6 pt 说明书、日文地址、二维码/条码定性可辨，待补逐行人工 CER 与扫码解码率）。`Top4`（增量 `3.31 MiB / 31.9 s`）：Vision `40.5%` / Rapid `59.5%`。
    - **`iRoom V2 F+E1`（`--stage2-stills-only 1`, `40.32 MiB`, `179.5 s`, 快 `37%`）**：较 `V2 F`（`11.9% / 19.1%`）升至 Vision `16.7%` / Rapid `30.9%` (`Zh 15.8%`, `fft_high 0.008→0.018`, `EW 6.64→5.83 px`)。
    - 竞品：`STRinGS 30k`、`2DGS 7k`、`TG16 混合 3k`、`iRoom V1`、`iRoom V2 E` 双引擎全 **`0.0%`**（注：`S2` 上 `TG16` 尚缺 `4K 7k+7k` 强基线）；`E1 纯4K TG16 3k` Vision `0.0%` / Rapid `4.8% (Zh 10.5%)`；`E3v2 h128 Top4` Vision `16.7%` / Rapid `16.7% (Zh 10.5%)`。
  - **`S3_sideboard`（`rotate_ccw=270°`，曲面瓶罐负结果/边界证据）**：
    - `E3-MultiChart v2 Top1`（增量 `2.00 MiB / 15.7 s` + `V2 F_chroma` `36.52 MiB` → 估算总计 `~38.52 MiB`）：曲面瓶罐导致 `mean_roi_coverage = 0.002`，全图 `PSNR` 降约 `0.5 dB`（`20.31→19.80`），OCR 与背景完全相同（`0.0% / 3.3%`）。
    - **`iRoom V2 F_chroma+E1`**（`36.52 MiB`, `147.3 s`, 快 `37%`）：`PSNR 20.31→20.56 dB`、`fft_high 0.017→0.041 (2.41×)`、`EW 6.36→5.54 px`、Vision `0.0%→6.7%`，**但 RapidOCR `3.3%→0.0%` 且普通 `V2 F` Vision 更高（`16.7%`）**；`STRinGS 30k` 双引擎 `0.0%`。**不可包装为曲面已解决，属有价值的边界证据。**
- **私有归档与验证边界**：
  - 全部 Mac 渲染、真实磁盘 `E3-MultiChart` 图集、双引擎 OCR 主表、无镜框隐私裁图 `fig_p03_overview.png` / `fig_p03_details_3x.png` 与离线 HTML 已归档至 `iRoom-data/mac/{S1_bookshelf,S2_tea_table,S3_sideboard}/`（`mac/` `SHA256SUMS.txt` 与 `48 MiB` 门禁通过；`win/` 文本项因 CRLF/LF 行尾在 macOS 校验提示差异，二进制/分片全部通过）。
  - **已验证**：Mac M3 Pro Metal 编译/`108/108` 梯度检验、Apple Vision OCR、RapidOCR `1.4.4`、单测全部通过。**未验证/残余问题**：见下方审计对齐的 **P0–P4 行动计划**（`S1–S3` 全归为开发集，暂不定死最终论文标题）。
- **审计对齐下一步计划（P0 → P4）**：
  - **P0（最优先）**：在 `S1/S2/S3` 跑通**统一背景与全成本的混合消融矩阵**（`V2 F`、`V2 F+E1`、`2DGS+MC`、`V2 F+MC`、`V2 F+E1+MC`、`MC-only`、传统 Mesh+Texture、最佳训练照片重投影），拆分 Atlas 增量 vs 总体积/总耗时并量化 `V2` 背景相对廉价 `2DGS` 的独立贡献。
  - **P1**：补齐强竞品与对称消融（全局视角选择 Mesh 纹理映射 `Let There Be Color!`、同类 `Hybrid Mesh-Gaussian`、`S2` `TG16 4K 7k+7k`、`V2` 有无 LiDAR 消融）。
  - **P2**：`MultiChart` 消缝矩阵消融（`Top1`、`Top4`、Potts MRF、梯度感知 graph-cut、局部几何配准+graph-cut、Poisson）。
  - **P3**：统一 [CAPTURE_CHECKLIST_8SCENES.md](../paper/CAPTURE_CHECKLIST_8SCENES.md) 与 [experiments.md](experiments.md)（12+ 清晰留出机位 + 漫游路径），`S1–S3` 设为开发集，冻结后采集 6–8 个独立新场景 + 3 种子 + 公开基准 + 人工逐行 CER/整词率/扫码解码率/盲测抄录。
  - **P4**：真正的高斯+图集联合深度 Z-buffer 混合渲染器、统一序列化单文件格式与 Mac/iPhone/RTX 3070 端到端性能评测。

## 2026-12-30 · 突破性研究方向探索完成（`E1–E5` + `S2` 冻结验证，0 次 153 事件）

- **公开总报告**：[突破性论文方向探索与实验论证](../../docs/paper/RESEARCH_DIRECTIONS_20261230.md)（无私有图像/权重）；私有完整归档与 `3×` 放大对比图位于 `iRoom-data/win/{S1_bookshelf,S2_tea_table}/reports/research_explore_20261230/`。
- **核心发现（Windows RTX 5080，统一 `RapidOCR PP-OCRv4`）**：
  - **物理瓶颈四重取证（`S1/S2/S3`）**：RGB-D 视频较 4K 静帧模糊 `2.30–2.58×`、4K 位姿 Sampson 仅 `0.79–1.35 px`、`TG16_4K_7k` 在训练 4K 图上仅拟合 `12.8%` 锐度、ROI 纹素占比仅 `5.0%–8.7%`，且 **`TG16` 预期深度（`ED=0.9815 m`）较 LiDAR 真值（`0.708 m`）与 `2DGS`（`0.709 m`）漂移 `+27.3 cm`**。
  - **突破 A（`E1` 纯 4K 静帧 Stage-2 `TG16`）**：`S1` 中文召回 **`18.4% → 39.5%`（`2.15×`，子串 `54.1%`）**；`S2`（冻结超参）上 `STRinGS 30k / 2DGS / TG16 混合` 全为 `0.0%`，而 `E1` 率先突破至 **`OCR 4.8% / 中文 10.5%`、`fft_high 13.7×` 且几何无撕裂**。
  - **突破 B（`E3` 非重叠表面对齐高清图集）**：`S1` 平滑高度场 `E3v2 h128 Top4`（`1.68 MiB` JPG-95 / `2.15 s`）达 **`OCR 57.4% / 中文 55.3%`（`3.00×` `TG16 4K 7k`）**；`S2` 达 **`OCR 16.7% / 中文 10.5%`**（`1.79 MiB` / `7.30 s`），同时明确了单平面在非共面 3 cm 抬高药盒上的视差撕裂边界 → 下一步升级为**逐平面多图集（multi-chart）**。
  - **纯数学诚实排雷（`E5` $E_8$ 格量化 + $R_2$ 采样）**：5 次随机相位平均证实 $E_8$ 同阶真实增益 **`+0.66..+0.90 dB`**（吻合理论 `0.653 dB`），但独立 coset 比特开销（`+0.125 bpd`）导致等熵率反亏，必须改用 **joint shell / Voronoi 联合熵编码**；`S1` 上 `E8(s24)` `OCR 42.6%` 零掉点，`S2` 超小字掉至 `0–2.4%`。
  - **验证边界**：Windows RTX 5080 已验证；macOS Apple Vision OCR、`iRoom V2` 正面对决、Xcode 与 LiDAR 真机采集仍待回 Mac/真机验证。

## 2026-12-30 · 论文分支 `paper/publication`、`iRoom-data` Git 直传迁移与 S1 P0-1 / P0-2 完成（RTX 5080，0 次 153 事件）

- **分支与私有数据仓库（已完成并校验）**：
  - 已在 `iRoom` 基于 `main`（`7eff16d`）创建论文发表专用分支 **`paper/publication`**（`main` 未改动）。
  - 私有仓库 [`chen3286822/iRoom-data`](https://github.com/chen3286822/iRoom-data)（本地 `D:\GitProjects\iRoom-data`）已切换为 **Git 直传模式（停用 GitHub Releases）**，按 `datasets/`、`win/`、`mac/` 与场景/算法分层，新增纯标准库分片/还原/校验工具 `scripts/chunks.py`（单文件 > `45 MiB` 无损分片，提交门禁 `48 MiB`）。
  - 全部 **7 个历史 GitHub Releases** 及 **P0-1 / P0-2** 产物已逐字节 SHA-256 校验迁回 `iRoom-data` `main`（1,523 个文件、`4,155.65 MiB`、`9` 个分片清单与 `1,134` 条 `SHA256SUMS.txt` 全通过）；双方 `README.md` 均已相互标注关联关系。
- **P0-1 回传完成（无需重训）**：`TG 16×16 7k`（FP32/int8）、`TG 7×7 30k+30k`（7k/15k/30k FP32/int8）、`iRoom V1 CUDA`（LiDAR/无 LiDAR，含 `model_single.splat`）、`T1/T3/A1/A3` int8 审计与 P1 报告全部已提交至 `iRoom-data/win/S1_bookshelf/`。
- **P0-2 最强竞品公平对照与真实落盘 `int8` 回读完成（RTX 5080，驱动 `621.47`，全程 10 项任务 `nvlddmkm` 13/14/153/4101 新增 `0` 次，最高温度 `57.98°C`，最低剩余显存 `4,828 MiB`）**：
  - 新增真实落盘 `int8` 序列化/回读评测器 [p0_int8_codec.py](../../tools/experiments/p0_int8_codec.py)（`IRQC01` `.iq8`，区分 FP32 `.pt`、实际落盘 `FP32geom+i8` / `IRGS2+i8` 与理论估算 `RGB+i8`），单测 [test_p0_int8_codec.py](../../AITest/Integration/test_p0_int8_codec.py) **3/3 通过**；私有报告：`artifacts/studio/private_runs/s1_p0_fairness_20261230/P0_FAIRNESS_REPORT.md`（同步存至 `iRoom-data/win/S1_bookshelf/reports/s1_p0_fairness_20261230/`）。
  - **关键定量结果（`shared_aligned` 三视角中位数，统一 `RapidOCR PP-OCRv4`）**：
    - **`A²TG 近等纹素 7k`**（`colmap_vram8g`，上游 `90108a6` 零改动，`--texture-resolution 12 --max-tex-res 48 --upscale-grad2d 2e-05`）：实测 `N=43,500`、**`11,468,160` 纹素（相对 `11.14M` 仅 `+2.98%`）**，FP32 `185.28 MiB` / 落盘 `IRGS2+i8` **`49.56 MiB`**（`FP32geom+i8` `54.04 MiB`，估算 `RGB+i8` `38.62 MiB`），Stage-2 耗时 `1,100.7 s`；`PSNR 21.859`、`SSIM 0.7452`、`EW 2.97 px`、`Sharp 0.457`、**`RapidOCR 37.7%` (FP32) / `32.8%` (落盘 `int8`, `v2` 临界畸变串翻转)**、**`中文召回 13.2%`**、`CER/GT 84.7%`、`字数 39`（相对 `A1` `2.39M` 纹素跃升 `+0.254 dB / +13.2 pp Zh`）。
    - **`TG 16×16 原生 4K 7k`**（`colmap_full4k`，上游 `b7ed080` 零改动，复用 `pre_tg_43500_7000`）：`11,136,000` 纹素（`0.00%`），FP32 `179.72 MiB` / 落盘 `IRGS2+i8` **`47.79 MiB`**（`FP32geom+i8` `52.27 MiB`，估算 `RGB+i8` `37.17 MiB`），Stage-2 耗时 `1,719.4 s`；`PSNR 21.775 (-0.107 vs 半)`、`SSIM 0.7446`、`rPSNR 18.935 (+0.029)`、`rSSIM 0.6793 (+0.0064)`、`EW 2.57 px (-0.10)`、`fft_high 0.1875 (+0.0081)`、**`中文召回 18.4% (+5.26 pp)`**、`RapidOCR 36.1% (-1.63 pp)`、`CER/GT 82.8%`（落盘 `int8`）。**结论：满容量下原生 4K 仅带来小幅中文锐度提升，未出现向 GT（`86.9% / Zh 100%`）的质变**，副标题、木纹与合页仍大面积抹平。
    - **真实落盘 `.iq8` 回读一致性（4/4 通过 SHA-256 核验）**：`TG 16×16 半 7k` (`47.79 MiB`, `ΔPSNR +0.0003 dB`)、`TG 16×16 4K 7k` (`47.79 MiB`, `ΔPSNR -0.0002 dB`)、`TG 7×7 30k+30k` (`13.44 MiB`, `ΔPSNR -0.0058 dB`)、`A²TG 近等纹素 7k` (`49.56 MiB`, `ΔPSNR -0.0012 dB`)。
- **状态边界与未验证项**：代码完成、单测通过、Windows RTX 5080 训练/落盘回读/RapidOCR 完成；**Mac 端 Apple Vision OCR、`iRoom V2 E/F/F_chroma` 同引擎正面对决（P0-3）、V2 消融（P1）、V2 LiDAR 消融（P2）、Xcode 构建与 LiDAR 真机采集均未在 Windows 上验证**。
- **下一步（唯一 P0-3 阻塞项 · Mac 端执行）**：从 `iRoom-data` `main` 直接拉取 `win/S1_bookshelf/` 全部留出 PNG，在同一套 **Apple Vision OCR + RapidOCR** 上完成包含 `V2 E/F/F_chroma`、`TG 16×16 半/4K 7k`、`A²TG 近等纹素 7k`、`TG 7×7 30k` 与 `STRinGS` 的主对照表，并将产物提交至 `iRoom-data/mac/S1_bookshelf/`，随后冻结 S1 竞品矩阵进入 V2 自身消融（P1）与 LiDAR 先验消融（P2）。

## 2026-12-30 · S1 P1 公平性对照完成（RTX 5080，全程 0 次 153 错误）

- **驱动稳定性与范围**：16 项 GPU 任务全程由 `p1_guard_host.py` 双端心跳监控（`nvlddmkm` 13/14/153/4101 新增 **`0` 次**，全局最高温度 **`56.57°C`**，最低剩余显存 **`9,887 MiB`**）。私有产物：`artifacts/studio/private_runs/s1_p1_fairness_20261230/`（`P1_FAIRNESS_REPORT.md`、`fig_p1_*.png`、`compare_p1_interactive.html`、`p1_summary.csv`）。
- **三项关键定量反转（同机、同 `30,707` 点云、同 `RapidOCR PP-OCRv4`、`shared_aligned` 三视角中位数）**：
  1. **P1-A 量化与等纹素公平性（重大发现）**：此前 `T1/T3`（`TG 7×7`, FP32 `42.32 MiB`）实际仅含 **`2.13M` 纹素**，对称 `int8` 量化后仅 **`11.41 MiB`（RGB+IRGS2）/ `13.44 MiB`（RGBA）**，`A1/A3` 仅 **`2.19–2.39M` 纹素（`11.02–11.60 MiB`）**，量化损失 `< 0.003 dB`（`ΔOCR = 0.0 pp`）。将**无 LiDAR** 的 `TG` 拉平至等纹素 **`16×16`（`11.14M` 纹素，等效 `int8` RGB `37.17 MiB` / RGBA `47.79 MiB`，FP32 `179.72 MiB`）** 跑 `7k` Stage-2 后，**全面反超 `iRoom V1 CUDA`（`1.5k` / `11.70M` 纹素 / `39.05 MiB`）**：`PSNR 21.88 vs 19.75 dB`、`SSIM 0.7444 vs 0.6907`、`EW 2.65 vs 4.81 px`、**`RapidOCR 37.7% vs 34.4%`、`中文召回 13.2% vs 0.0%`、`CER/GT 82.9% vs 87.2%`**（但耗时约 `16.7×`、显存 `4.5×`，且仍远低于 GT `86.9% / 中文 100%`）。
  2. **P1-C `iRoom V1 CUDA` LiDAR 消融**：与 Mac `V1_3s` 对齐至 `0.09 dB / 0.003 SSIM / 0.05 px`（证实 CUDA E07 移植一致）。去掉 LiDAR 深度/法线/surfel-init 后暴跌 **`PSNR -1.07 dB` (`19.75→18.68`)、`SSIM -0.045` (`0.691→0.646`)、`EW 4.81→6.52 px`、`RapidOCR 34.4%→29.5%`、`CER/GT 87.2%→95.6%`（`39→10` 字）**，左墙出现明显崩坏伪影。
  3. **P1-B `TG 7×7` 作者完整预算 `30k+30k`（`colmap_vram8g`，总 `6,098 s`）**：`RapidOCR` 随步数升至 `29.5% (7k) → 31.1% (15k) → 34.4% (30k)`、`Zh 0.0% → 7.9%`、`Sharp 0.420 → 0.499`、`EW 2.83 → 2.70 px`，但 **`PSNR` 在 `7k`（`21.805`）达峰后于 `30k` 回落至 `21.128 (-0.68 dB)`**，受限于 `7×7` 容量，`WOW!` 与木纹/合页仍破损模糊。
- **Go / No-Go 更新与下一步**：**暂停“同字节碾压 TG”叙事**。在扩大 6–8 个场景采集前，唯一决定性动作是回 Mac 后将 **`iRoom V2 (MAP-GN* + AdaptiveRD)`**（Mac Vision `75.4%–77.0%`）与 **`TG 16×16 (7k int8)`** 及 **`TG 7×7 (30k+30k int8)`** 在**双 OCR（Apple Vision + RapidOCR）**上直接正面对决，验证 V2 相对等纹素 TG 是否仍保持 ≥ 15 pp 领先及 10× 收敛优势。

## 2026-12-30 · S1 六项归因对照 Windows 全量复核、RapidOCR 统一评测与论文归因定论

- **范围与平台边界**：因 MacBook 位于家中，本轮在 Windows RTX 5080 上同步 `iRoom-data` 至 `62d963b`，核验 [s1-controls-20261229](https://github.com/chen3286822/iRoom-data/releases/tag/s1-controls-20261229) 三份正式 ZIP 的 SHA-256 并分目录解压（排除重复的 `4of6` 阶段包），完成 36/36 张 `1920×1440` RGB PNG、日志与 `cfg.yml` 完整性审计。用 `eval_competitor_renders_mac.py` 核心复算 PSNR/SSIM 最大绝对偏差 **`3.553e-15`**（`< 1e-12`）。**未伪造平台能力**：Apple Vision OCR 仅在 macOS 可用（`A1 / A3` 仍待回 Mac 补测）；`iRoom E / F / F_chroma` 渲染 PNG 仅存于家用 MacBook（对比图与 HTML 如实以指标卡标注）。
- **新增工具与测试（代码完成 / 单测通过）**：新增 [s1_attribution_eval.py](../../tools/experiments/s1_attribution_eval.py)（双轨分离 Mac Apple Vision 与 Windows `rapidocr-onnxruntime 1.4.4` PP-OCRv4、中文/英数召回率、完整短语命中数、人工 CER 与 GT 图 CER、Spearman 相关、图 1–5/8 并排对比与 `1:1 / 3×` 细节图及离线交互式 HTML）与单测 [test_s1_attribution_eval.py](../../AITest/Integration/test_s1_attribution_eval.py)。私有产物与归档包仅留本机 `artifacts/studio/private_runs/s1_win_attribution_20261230/`（不含任何公开仓库提交）。
- **Windows RapidOCR 全量同口径核心发现（`shared_aligned` 三视角中位数，`83/84` 划分，`test_every=999999`）**：
  - **GT 原图上限**：`v0`（存在运动模糊）`55.7%`；`v1 / v2` 为 **`86.9% / 88.5%`**（中文目标字召回 **`100.0%`**）。
  - **步数效应（4K `1.5k → 7k`）**：`T2 → T3` `PSNR +0.482 dB`、`SSIM +0.0216`、`EW -0.753 px`、`CER vs GT图 93.6% → 88.2% (-5.42 pp)`、`字数 19 → 32`；`A2 → A3` `PSNR +0.603 dB`、`SSIM +0.0244`、`EW -0.614 px`、`CER/GT 93.6% → 89.2% (-4.43 pp)`、`字数 18 → 30`。
  - **分辨率效应（7k 半分辨率 `2016×1512` → 原生 4K `4032×3024`）**：**未能改善清晰度反而微降且代价暴涨**——`T1 → T3` `PSNR -0.076 dB`、`SSIM -0.0021`、`CER/GT +1.97 pp`（耗时 `2.0×`、显存 `6.6×`）；`A1 → A3` `PSNR -0.253 dB`、`SSIM -0.0014`、`CER/GT +0.49 pp`（显存 `2.6×`，且 4K 上 `A²TG` 触发上采样点数由 `5,419` 降至 `4,385`，体积由 `44.96` 降至 `41.83 MiB`）。
  - **文字可读性与肉眼结论**：全部 6 组正式对照（`40.9–45.0 MiB`）与 5 组历史基线在 RapidOCR 下中文目标字召回均为 **`0.0%`**（仅粗体英文 `Photoshop` 可读，地板 `29.5%`）；`3×` 最近邻放大确认中文笔画粘连断裂、`WOW!` 严重糊化、木纹与金属合页糊平，`A3` 合页出现斜向黑线伪影，而高对比书脊边框依然锐利（解释跨族指标倒挂）。
- **审稿边界与未验证项**：① `A1 / A3` 的 Apple Vision OCR 与含真实 `iRoom E/F/F_chroma` PNG 的同引擎对比待回 Mac 补齐；② 须明确区分 FP32 checkpoint 与量化 `IRGS` 的等纹素预算差异、LiDAR 先验不对称、竞品未达作者 `30k+30k` 及 A²TG 上游 `max_tex_res` 截断限制；③ `S1` 仍为单场景，`F_chroma` 在 `S3` 仍存在淡色文字退化风险，**不足以宣称全面 SOTA**。下一步优先级：回 Mac 补测 A1/A3 + 上传 18 张 iRoom PNG → 在 `S1` 补跑“竞品量化/等纹素 + TG 30k + iRoom w/o LiDAR” → 若优势稳固再采集 6–8 个独立文字场景。

## 2026-12-29 · S1 六项归因加测完成

[私有 Release](https://github.com/chen3286822/iRoom-data/releases/tag/s1-controls-20261229) 三份正式 `*_renders.zip` 分目录解压，排除重复的 4of6 阶段包。六项均在 RTX 5080 训练并回读，83/84 张，未新增 153。36 张留出 PNG 经 Mac 评测脚本的 Python 部分复算，整图与区域 PSNR、SSIM 最大绝对偏差低于 1e-12。未在 Windows 运行 Apple Vision。

|静帧|两阶段步数|模型|MiB|PSNR|SSIM|区域 PSNR|区域 SSIM|边宽 px|锐度比|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|2016×1512|7k+7k|TG|42.32|21.805|0.7446|18.851|0.6685|2.76|0.449|
|2016×1512|7k+7k|A²TG|44.96|21.605|0.7390|18.944|0.6679|3.12|0.425|
|4032×3024|1.5k+1.5k|TG|42.32|21.246|0.7209|18.756|0.6240|3.62|0.353|
|4032×3024|1.5k+1.5k|A²TG|40.93|20.749|0.7131|18.279|0.6124|4.00|0.333|
|4032×3024|7k+7k|TG|42.32|21.728|0.7425|18.828|0.6718|2.86|0.442|
|4032×3024|7k+7k|A²TG|41.83|21.352|0.7376|18.892|0.6641|3.39|0.420|

表中为冻结对齐三视角中位数。A²TG 的 5002 截止试跑因显存保护停止，正式结果按[协议 §6.5](../paper/COMPETITORS.md)固定为两次上采样。旧短训练为 84/84 张。轨道 A TG 最终视频导出失败后从权重重做留出评测，显存和时间来自上游训练器，其他项为设备采样与进程时间，不宜直接比较。下一步在 Mac 对两项新增 A²TG 7k 结果补 OCR/CER。未验证 8 GiB 或作者完整预算。

## 2026-12-29 · Mac 端补测 S1/S2/S3 全部竞品 Apple Vision OCR 与 S1 归因加测指南

- **Mac 同口径复核 `S1_bookshelf`（`S1-heldout-RTX5080.zip`，SHA-256 `2ad49788...`，私有产出：`artifacts/studio/private_runs/rtx5080_review_20261229/{mac_ocr_s1_report.json,s1_compact_compare.png,s1_high_compare.png}`）**：
  - **12/12 交叉核验全为 `0.0000`**：`iRoom E/F`（`seed 42`, `psf_eval=1`）复渲与缓存 `eval_shared_psf1.json` 误差 `+0.0000 dB / +0.00 pp`；5 组 RTX 5080 竞品 × 两套位姿（共 30 张 PNG）与 `runs.csv` 误差全部 **`+0.0000 dB / +0.0000`**。
  - **Apple Vision OCR / CER（`shared_aligned` 三视角中位数）**：
    - `iRoom E`（`26.5 MiB`, 1.5k）：`OCR%(子串) 65.6%`、`CER vs GT图 87.4%`、`shPSNR 20.30`、`shSSIM 0.6867`、`roiPSNR 18.44`、`EW 4.30 px`、`sharp 0.307`。
    - `iRoom F`（`43.1 MiB`, 1.5k）：`OCR%(子串) 75.4%`、`CER vs GT图 83.8%`、`shPSNR 20.65`、`shSSIM 0.6850`、`roiPSNR 18.83`、`EW 4.44 px`、`sharp 0.329`。
    - 全部 5 组 RTX 5080 竞品：`TG 5×5`（`26.4 MiB`, `29.5%`, `CER vs GT图 95.5%`）、`TG 7×7`（`42.3 MiB`, `29.5%`, `95.5%`）、`A²TG compact`（`26.9 MiB`, `29.5%`, `95.8%`）、`A²TG high`（`43.6 MiB`, `26.2%`, `95.2%`）、`STRinGS`（`116.8 MiB`, `29.5%`, `93.1%`）；`raw_arkit` 下 5 组均停在 `29.5%`。
  - **肉眼核查（`s1_compact_compare.png` / `s1_high_compare.png`）**：`iRoom E/F` 可辨认绝大多数中文书脊、木纹与左下角金属合页；`TG`、`A²TG` 即使体积升至 `42–44 MiB`，仍仅能稳定识别粗体英文 `Photoshop`，全部中文书脊与木纹明显糊平（其更高 `shSSIM 0.717–0.723` / `EW 3.58–3.82 px` 主要来自平滑背景更顺滑与粗大英文边对比度高）；`STRinGS` 达 `116.8 MiB` 仍糊且带重影。注：`iRoom E/F` 相对 5 条短语（61 字）的 `full_cer_pct` 为 `106.6% / 113.1%`，系额外读出未标注真实书脊中文所致（`ins=47–54`），公平全串指标以 `CER vs GT图`（对比 GT 原图 OCR 77/271/333 字）为准。
  - **待隔离的 3 项混杂因素与下一步**：当前竞品运行于轨道 A（`2016×1512` 半分辨率静帧）、`1.5k+1.5k` 步 / `test_every=8` 且无 LiDAR 深度先验。下一步在 Windows WSL2（RTX 3070 Ti 或 5080，见 [COMPETITORS.md §6.5](../paper/COMPETITORS.md)）仅需补跑 **2 组“拉满条件”归因对照**（`colmap_vram8g` 上 `7k+7k` 步与 `colmap_full4k` 原生 4K 上 `1.5k+1.5k` / `7k+7k` 步，统一 `--test-every 999999`）即可定论；产品线内核暂不变。
- **`S1_bookshelf` 拉满条件归因对照定论（`s1-controls-20261229` · `S1_controls_progress_4of6.zip`，SHA-256 `e7d0b193...`，私有产出：`artifacts/studio/private_runs/rtx5080_review_20261229/s1_controls/eval_progress_4of6/`，已去重）**：
  - 统一使用 `83/84` 训练图（`--test-every 999999`），在 RTX 5080 上首批跑完 4/6 组（`TG 7×7` 三组新增条件 + `A²TG high` 原生 4K `1.5k+1.5k`），经 [eval_competitor_renders_mac.py](../../tools/experiments/eval_competitor_renders_mac.py) 同口径评测（`shared_aligned` 三视角中位数）：
    - `TG 7×7`（轨道 B 原生 4K, `1.5k+1.5k`, `42.3 MiB`, `492 s`, 峰值显存 `10.3 GiB`）：`PSNR 21.25`、`SSIM 0.7209`、`EW 3.62 px`、**`OCR 29.5%` / `CER vs GT图 95.2%`**（相对轨道 A `29.5% / 95.5%` 几乎零提升）。
    - `A²TG high`（轨道 B 原生 4K, `1.5k+1.5k`, `40.9 MiB`, `564 s`, 峰值显存 `10.4 GiB`）：`PSNR 20.75`、`SSIM 0.7131`、`EW 4.00 px`、**`OCR 29.5%` / `CER vs GT图 95.9%`**。
    - `TG 7×7`（轨道 A `2016×1512`, **`7k+7k`**, `42.3 MiB`, `1,173 s`, 峰值显存 `1.7 GiB`）：`PSNR 21.80`、`SSIM 0.7446`、`EW 2.76 px`、`Sharp 0.449`、**`OCR 36.1%` / `CER vs GT图 90.4%`**（`raw_arkit 36.1% / 92.3%`）。
    - `TG 7×7`（轨道 B **原生 4K, `7k+7k`**, `42.3 MiB`, **`2,388 s`**, 峰值显存 **`11.1 GiB`**）：`PSNR 21.73`、`SSIM 0.7425`、`EW 2.86 px`、`Sharp 0.442`、`FFT 0.569 / 0.128`、**`OCR 37.7%` / `CER vs GT图 92.6%`**（`raw_arkit 41.0% / 91.1%`）。
  - **关键定论（`compare_progress_4of6_p1.png` / `p2.png`）**：① 已排除“半分辨率静帧”“`test_every=8`”与“1.5k 未收敛”三项主混杂——即使拉满原生 4K、`7k+7k`（11.3× 训练耗时、11.1 GiB 显存），`TG 7×7` 的中文书脊 OCR 仍落后 `iRoom F_chroma`（`43.1 MiB`, `211 s`, **`77.0%` / `CER vs GT图 78.1%`**）近 **`40 pp`**（且 `WOW! Photoshop` 断字、中文笔画崩溃、木纹发糊）；② **反直觉度量发现**：`TG 7×7 (7k+7k)` 在 `PSNR/SSIM/EdgeW/Sharp/FFT` 等全部传统指标上大幅领先，但密集文字可读性不足我们一半，证实传统指标对文字重建严重失真。
  - **尚待核验**：两组 `A²TG high 7k+7k` 的 Mac OCR/CER；LiDAR 先验差异需在后续论文中诚实说明或做对照；跨场景泛化须按 [CAPTURE_CHECKLIST_8SCENES.md](../paper/CAPTURE_CHECKLIST_8SCENES.md) 补采 6–8 个独立文字场景验证。
- **Mac 端并行完成的三项任务（代码完成 / 单测与 `108/108` 梯度检验通过 / 真实扫描 `seed 42` 验证，未改动产品默认路径、未自动推送）**：
  1. **一键竞品回读脚本 + 8 场景采集清单**：新增 [eval_competitor_renders_mac.py](../../tools/experiments/eval_competitor_renders_mac.py)（单测 [test_eval_competitor_renders_mac.py](../../AITest/Integration/test_eval_competitor_renders_mac.py) **2/2 通过**，`0.026 s`）与 [CAPTURE_CHECKLIST_8SCENES.md](../paper/CAPTURE_CHECKLIST_8SCENES.md)。
  2. **平滑墙面彩色斑点根因定位与零均值色度正则修复（私有产出：`artifacts/studio/private_runs/paper_v2_chroma_diag/`）**：
     - 零训练对照（`s3_speckle_diag.png`）证实 **`SH1–SH3` 无关**（清零后 `SSIM 0.7823`, `wall_chroma_err 9.01` vs 原图 `0.7826 / 9.04`），根因是 **`.itex` 独立 RGB 残差高频噪声**（仅清零 `.itex` 色度后 `wall_chroma_err 9.04 → 7.74`, `PSNR +0.21 dB`；去整张 `.itex` 后 `SSIM 0.7826 → 0.8185`）。
     - 在 [MetalV2Shaders.metal](../../tools/experiments/MetalV2Shaders.metal) / [MetalV2Trainer.swift](../../tools/experiments/MetalV2Trainer.swift) 新增可选零均值色度正则 `--gn-chroma-l2` / `--gn-chroma-tv`（默认 `0.0` 向后兼容）；`IROOM_RUN_GPU_TESTS=1` 运行 `test_paper_eval_mac` **8/8 通过（含 `108/108` FP32 梯度检验）**。
     - **受控实测（`seed 42`，`s3_chroma_compare.png` / `s1_chroma_and_prod_compare.png`）**：
       - `S1_bookshelf / F_chroma_c50_150`（`43.1 MiB`, `211.3 s`）：较旧 `F` 全指标同升——`shSSIM 0.6850 → 0.6924`（超 `V1 0.687`）、`roiPSNR 18.83 → 18.92`、`roiSSIM 0.6189 → 0.6280`、`OCR 75.4% → 77.0%`、**`CER vs GT图 83.8% → 78.1%`（`-5.7 pp`）**。
       - `S3_sideboard`（`36.5 MiB`）：墙面彩虹斑点肉眼基本消除——`F_chroma_c50_150` `shSSIM 0.7826 → 0.7924`、`wall_chroma_err 9.04 → 6.39`；`F_tv_chroma` **`shSSIM 0.8015`**（超 `STRinGS 30k 0.7953`）、`shPSNR 20.43`、`roiSSIM 0.7004`、`Fl 2.48%`（代价：淡蓝罐装字 `OCR` 在 `seed 42` 由 `16.7%` 降至 `0.0%`，后续可做多档折中与多种子复核）。
  3. **产品线 `IRGS v3` 统一 `16×16` 零格式改动评估（`prod_gn_u16`：`--tex-freeze-opac` + `MAP-GN*` + `--gn-chroma-l2 0.30 --gn-chroma-tv 0.90`）**：
     - 均通过 `pack_irgs_v3` 1:1 打包验证（无需改 iOS/Windows 文件格式）。
     - `S1_bookshelf`（`39.05 MiB`, `173.0 s`）vs 当前产品 `V1_3s`：`shPSNR 19.66 → 20.82 (+1.16 dB)`、`shSSIM 0.687 → 0.7018`、`roiPSNR 17.93 → 19.09 (+1.16 dB)`、`roiSSIM 0.598 → 0.6340`、`EW 4.76 → 4.16 px`、`OCR 55.7% → 57.4%`、`CER vs GT图 82.0%`。
     - `S2_tea_table`（`34.83 MiB`, `236.9 s`）vs `V1_3s`：`shPSNR 19.16 → 19.81 (+0.65 dB)`、`shSSIM 0.812 → 0.8077`、`roiPSNR 20.05 → 20.31`、`EW 7.76 → 7.00 px`、`Z_c2 15.0 → 14.5 mm`、`Fl 0.28% → 0.23%`。
     - 未验证：多种子统计、Windows CUDA 移植与 iPhone 漫游真机回读；是否合入正式 Studio 默认路径待用户确认。

- **Mac 同口径复核 `STRinGS 30k`（私有产出：`artifacts/studio/private_runs/rtx5080_review_20261229/`）**：
  - `S2-final.zip`（SHA-256 `962ccbc9...`）与 `S3-final.zip`（SHA-256 `39e68a10...`）已下载校验；Mac 复算 PSNR/SSIM 与 Windows `comparison.json` 及本地 `eval_shared_psf1.json` 误差均为 **`+0.0000 dB / +0.0000`**。
  - **Apple Vision OCR / CER（`rotate_ccw=270`，三视角中位数）**：
    - `S2_tea_table`：`STRinGS 30k`（`34.3 MiB`，`shared_aligned` / `raw_arkit`）**6 视角全部 `0.0%`**（`''`）；同机位 `iRoom F`（`seed 42`, 1.5k, `40.3 MiB`）为 **`11.9%`**（`roiPSNR 20.09` vs `19.43 dB`、锐度 `0.146` vs `0.133`）。
    - `S3_sideboard`：`STRinGS 30k`（`30.8 MiB`）与 `3k`（`57.0 MiB`）**12 视角全部 `0.0%`**（`''`）；同机位 `iRoom F`（`seed 42`, 1.5k, `36.5 MiB`）为 **`16.7%`**（`roiPSNR 21.66` vs `20.05 dB`、锐度 `0.248` vs `0.190`）。
  - **肉眼核查（`s2_roi_compare.png` / `s3_roi_compare.png`）**：`STRinGS 30k` 桌面与平滑墙面更干净（故整图 SSIM 更高），但药盒小字与瓶罐文字全部糊平（`S3` 边缘出现少量尖刺伪影，`FFT mid` 反升至 `0.217` 提示单看边宽/FFT 不能替代 OCR）；`iRoom F` 可辨认部分字形与条码，但仍存在塑料袋反光重影与 `S3` 浅色墙面彩色斑点噪声。注：两场景 `iRoom F` 为单种子 + 动态 4K 切窗，`STRinGS` 为轨道 A 半分辨率静帧 + LiDAR 近似可见轨迹。
- **S1 RTX 3070 Ti（8 GiB · WSL2）一键复现脚本已就绪（代码完成 / Mac 单测通过 / 3070 Ti CUDA 未实测）**：
  - 新增 [s1_competitors_win.py](../../tools/experiments/s1_competitors_win.py)（驱动官方 `Textured Gaussians b7ed080` 与 `A²TG 90108a6`，含 4 组 1.5k + 4 组 7k 预算预设、Stage-1 断点复用、`eval_poses.json` 精确机位渲染与仅图/表/日志打包排除 `.pt`/`.ply`），并在 [COMPETITORS.md](../paper/COMPETITORS.md) 新增 §6 复制即跑指南。Mac 端单测 [test_s1_competitors_win.py](../../AITest/Integration/test_s1_competitors_win.py) **3/3 通过**（`0.097 s`，覆盖 8 组命令构造、参考 PSNR/SSIM/边宽/锐度对齐及权重排除打包）；实际 Windows RTX 3070 Ti 训练/渲染与回传 `S1_bookshelf` 的 `TG`/`A²TG` Vision OCR 裁决待用户运行后补齐。

## 2026-12-29 · STRinGS S3 完成 30,000 步

边柜沿用 S2 的第二版光栅器、CPU 缓存、4,000 步增密截止和 500 步检查点。18:30:09 在全局第 7,773 步发生 nvlddmkm 153（29706），监控停止进程。暂停约 159 秒并核验后，从 7,500 步恢复，19:10:59 完成。余下 22,500 步及评测未新增驱动事件。[私有模型、断点、日志和交互对比](https://github.com/chen3286822/iRoom-data/releases/tag/strings-s3-1798539423250294200-final)已按 SHA-256 核验。

最终 FP32 PLY 为 130,306 个高斯、30.820 MiB。回读两组各三张留出图。冻结对齐三视角中位数相较独立 3,000 步短训练，边宽从 5.239 降至 4.872 px，锐度比从 0.149 升至 0.190，区域 PSNR 从 20.505 降至 20.053 dB，区域 SSIM 从 0.685 降至 0.667。原始 ARKit 区域 SSIM 从 0.675 降至 0.658。日程及点数不同，尚未验证 OCR/CER、手机画质或 153 根因。下一步在 Mac 核对文字可读性，在隔离环境复查驱动异常。

## 2026-12-29 · STRinGS S2 完成 30,000 步

17:35 从 21,000 步再次恢复，17:51 完成。最后 9,000 步及留出评测未新增 153。29,000、29,500、30,000 步检查点校验通过。[私有成品与评测](https://github.com/chen3286822/iRoom-data/releases/tag/strings-s2-1798534142700799600-final)含 145,000 个高斯的 FP32 PLY（34.296 MiB），由第二版光栅器回读并渲染两组各三个留出视角。冻结对齐中位数为 PSNR 19.793 dB、SSIM 0.8025、区域 PSNR 19.434 dB、区域 SSIM 0.6647、边宽 5.800 px、锐度比 0.133。原始 ARKit 区域 PSNR 18.539 dB、区域 SSIM 0.6364。较 21,000 步 CPU 评估，冻结对齐三视角边宽均减小，区域 PSNR 均下降。未确认 153 根因或稳定性，未测 OCR/CER 和手机画质。下一步在隔离环境排查 153，并在 Mac 复核文字可读性。

### 此前两次中断与阶段评测

RTX 5080 已加载编译通过的第二版光栅器。S2 从头训练，在第 500 步保存并正常退出，新进程从第 501 步继续，在第 1,000 步自动保存。两份快照的 SHA-256 均通过复核。私有证据见 `competitors_5080/ckpt_S2_1798534142700799600` 同名前缀的训练及监控日志。每 500 步保存，保留最近三份有效快照。

阶段交接通过。全局第 21,359 步出现 nvlddmkm 153（系统记录 29635）。从 21,000 步恢复，前 359 步相机顺序一致，原故障步通过。第 21,470 步再次出现 153（29636），已停止。两次分别靠近反向传播和渲染标记，无法定位根因。未生成 30,000 步 PLY。详见[私有快照、事件和评测](https://github.com/chen3286822/iRoom-data/releases/tag/strings-s2-1798534142700799600)。

独立 CPU 渲染对照短训练六张 GPU 图，平均绝对误差每张低于 0.0004（0–255）。冻结对齐三视角中位数从独立 3,000 步短训练到 21,000 步快照，区域 PSNR 从 19.37 到 19.58 dB，边宽从 6.87 到 5.92 px。原始 ARKit 区域 SSIM 从 0.648 降至 0.638。训练日程及点数不同，未验证快照 GPU 数值等价、OCR 或最终画质。下一步在隔离环境复查驱动与 Compute Sanitizer，再决定是否续训。

## 2026-12-29 · STRinGS 三场景补测与长训练中止

三个 IRSCAN v2 原包与私有 Release 哈希一致。沿用轨道 A 的训练图、位姿和点云，用训练帧高置信度 LiDAR 深度重建可见关系（至少两帧，残差不超过 2 cm + 深度的 1%），回读验证双向索引。这些关联近似可见性，未恢复原生 SfM 特征轨迹。官方训练代码未改动。三个场景均完成 1,000 + 2,000 步训练、PLY 回读和两组各三张留出图评测。冻结对齐三机位中位数如下。

|场景|FP32 PLY (MiB)|整图 SSIM|文字区 PSNR (dB)|
|---|---:|---:|---:|
|书架|116.79|0.611|15.35|
|茶几|54.00|0.805|19.37|
|边柜|57.05|0.808|20.50|

默认书架长训练期间系统蓝屏。更新至 621.47 后，边柜短训练通过。书架改用 CPU 缓存、提前停止增密并限制显存后，在累计约 23,260 步时再次记录 nvlddmkm 153，已停止所有长训练。事件未确认根因。私有证据见 `artifacts/studio/private_runs/competitors_5080/` 下的 `STRinGS_5080.md`、`STR_S1_guard.monitor.log` 和训练日志。下一步先排查驱动事件及转储，再决定是否恢复。未验证完整预算、等体积对照、Mac OCR/CER、Xcode、LiDAR 真机或产品画质。

## 2026-12-29 · RTX 5080 竞品短训练（S1 书架）

按 [竞品协议](../paper/COMPETITORS.md) 的轨道 A，在 WSL2、CUDA 12.8、PyTorch 2.8.0 上编译三个官方仓库。私有发布包 SHA-256 通过，84 张训练图、30,707 个初始点，三张留出照片不参与训练。竞品单次 1,500 步 2DGS 加 1,500 步纹理优化，按实际 FP32 检查点大小统计。下表为冻结对齐三视角中位数，iRoom 引用包内 S1 三种子汇总。模型格式、训练预算及输入分辨率存在差异。

|方法|MiB|整图 SSIM|文字区 PSNR (dB)|文字区 SSIM|边宽 (px)|
|---|---:|---:|---:|---:|---:|
|iRoom E|26.48|0.6907|18.77|0.6101|4.44|
|Textured Gaussians 5×5|26.39|0.7169|18.67|0.6256|3.74|
|A²TG 初始 4×4|26.88|0.7178|18.81|0.6216|3.74|
|iRoom F|43.10|0.6822|18.83|0.6189|4.44|
|Textured Gaussians 7×7|42.32|0.7228|18.71|0.6370|3.58|
|A²TG 初始 6×6|43.59|0.7186|18.60|0.6231|3.82|

两种纹理竞品的 SSIM 更高、边宽更小，文字区 PSNR 差距在 0.23 dB 以内。STRinGS 的 Hi-SAM 检出 76/84 张，两个轨道的 COLMAP 点观测轨迹均为空。轨道 A 首次剔除非文字点后空高斯反传失败，不纳入排名。证据保存在本机 `artifacts/studio/private_runs/competitors_5080/` 的 `RESULTS.md`、`compare.html`、`tracks.log` 和 `strA.log`。下一步用训练帧真实观测轨迹补测 STRinGS，在 Mac 上对同机位 PNG 补 Apple Vision OCR/CER，复跑作者完整预算及多种子。未验证 8 GiB 基准、Xcode、LiDAR 或手机画质，不改变内核选型。

## 已决策

1. 从新扫描开始。丢弃旧采集协议和历史厨房依赖，不迁移、不双读、不删除用户资产。
2. [采集协议与真机检查](capture.md) 是所有候选算法共用的输入。原始观测不可被训练或精修覆盖。NAS 是可选存储，离线文件应能完成重建。
3. 一套产品流程。CUDA 原版仅供内部对照。现有 Brush、标准高斯、纹理高斯、跨平台算子均是候选或基准。尚未决定是否 fork、如何实现 GPU 内核或最终模型格式。
4. [论文复现与选型](experiments.md) 必须先于正式内核决策。所有数字门槛均为首轮工程提案，先用独立开发集校准，锁定后再打开留出集。

## 数据流与职责

- iPhone 以 RoomPlan 维护连续房间坐标，ARKit 同帧采集 RGB-D。空间覆盖图只做采集指导，局部质量必须可解释。按房间独立保存原始观测、几何结构与可选初始点云。
- Studio 在私有临时目录校验文件与标定，再原子发布数据集。由适配器按需生成不同研究格式，记录坐标变换、训练划分与缩放。训练输入不得包含留出照片或由它生成的点云、深度融合、曝光拟合或纹理。
- 几何实验先验证尺度、视图重投影和遮挡，再试 CPU 束调整及置信度加权深度。只在独立验证有收益时加入法线、成像模型、运动积分和局部增密。对镜面、透明材质、深度断边单独分组。
- 同机位比较原始训练渲染、导出后桌面回读、手机实际渲染。单独记录裁点、球谐、纹理压缩、LOD 的损失。手机无法实时显示时先量化瓶颈，再定分块策略。
- 自动调度仅调缓存、分块和处理批次。两平台分别记录分辨率、耗时、峰值内存、交换量、异常终止和温度。不可静默降质，资源不足要保留已采集内容并说明原因。

## 开发顺序与状态

|里程碑|退出条件|当前状态|
|---|---|---|
|M0 协议与实验设计|格式、隔离原则、指标和变更记录入库|文档已建|
|M1 同帧采集与彩色引导|通过采集协议中的跨端测试及真机检查|**具备算法实验条件，产品验收待补**。Xcode 构建、iPhone 采集和原生 Mac 回读通过，白纸遮挡、旋转目测和取消清理通过。误绿率、像素偏移、连续两间、异常中断和十分钟未验收|
|M2 传感器与静态高清|实测高分辨率静态帧与 RoomPlan 并行、IMU 时钟校准、独立内参及运动读出参数|**具备算法实验条件，产品验收待补**。五包 1039 帧 RGB-D 和 103 张静态图的 IMU 窗口全部完整，硬件对时、静态内参精度、读出和持续稳定性未验收|
|M3 数据集与评测|全新采集、固定机位、留出集、连续路径、局部裁图与自动报告|五包开发划分、固定评测视角、局部裁图和自动报告已跑通。无独立留出集|
|M4 复现和可移植性|原版与基准消融、数值对齐、Mac 和 3070 实测|Mac 侧 E00/E01/E02/E03/E06/E07 及 **iPhone 17 Pro Max 真机 `IRGS v3` 实测**已完成；**Windows RTX 3070 Ti（8 GiB VRAM）NVRTC CUDA 内核已完成 28/28 FP32 核对、70/70 梯度检验、合成 3 种子/满载压测，并在同一份真实 600 帧 + 85 张 4K 静帧厨房扫描上跑通全流程闭环 BA + 4,800 步训练（导出 `IRGS v3 SH3` `82.66 MiB` / `96,735` 面片，与 Mac `96,733` 面片基本一致，8 视角导出回读 PSNR 均值 `27.87 dB`，峰值显存 `1.75 GiB`）**；独立留出房采集与 LPIPS/OCR 验收待补|
|M5 选型|提交决策记录，写明失败候选、证据、许可和代价|**已完成**。决策记录见 [decisions.md](decisions.md)：正式选定自研洁净室纹理面片内核（macOS Metal + Windows CUDA NVRTC 同口径实现）+ 单文件 `IRGS v3 SH3`|
|M6 产品集成|单流程、本地离线、导出和 iPhone 漫游回归全部通过|**macOS + iPhone 主路径及 Windows RTX 3070 CUDA 独立 `.exe` 便携包主路径均已跑通**（`Studio` / `core.py` / `protocol.py` / `windows/*` / `mac/*` 均已打通 `IRSCAN v2`、单文件 `IRGS v3 SH3`、mDNS 自动发现、多节点离线双向同步与 `sync-peer`；macOS `iRoom Studio.app` 重打包签名与 iOS 无签名 Release / 签名 Debug 编译均已通过；iPhone 真机跨 Mac/Windows Studio 现场切换与 4 组无隐私公开场景采集待真机实测）|

跨会话先检查 git 状态和本表，按未通过的最早里程碑推进。每次实验复制 [报告模板](report.md) 到独立目录，入库前去掉家庭数据。失败结果也保留。不能用合成样本或截图代替真机通过。

## V2 论文独立审阅（基于 08b432e · `main_v1` / `REVIEW_v1`）

[完整审阅与修订顺序](../paper/REVIEW_v1.md)（对应归档稿 [main_v1.tex](../paper/main_v1.tex) / [main_v1.pdf](../paper/main_v1.pdf)）。下方历史记录中的“学术突破”“零开销”及“画质达标”不能作为投稿验收结论。

### 2026-12-28 · Step 0 + Step 1 受控判别实验完成（已定位并修复 SSIM / 深度退化）

- **版本归档与 Step 0 图证修复**：
  - 冻结初稿归档为 `docs/paper/main_v1.tex` / `main_v1.pdf`（SHA-256 不变），审阅归档为 `docs/paper/REVIEW_v1.md`；[build_paper_pdf.py](../../tools/experiments/build_paper_pdf.py) 已支持 `--tex` 与自动选择最新 `main_v*.tex`。
  - 从 `v2_best_compact_42` 真实导出 `S3_sideboard` 的 `floater{0,1,2}.png`；[make_paper_v2_figures.py](../../tools/experiments/make_paper_v2_figures.py) 移除硬编码数值并改由 `scores.json` 动态生成 [fig_geometry_floaters.png](../../docs/paper/figures/fig_geometry_floaters.png)（未改动冻结的 `main_v1.pdf`）。
- **代码完成与编译验证**：
  - [MetalV2Shaders.metal](../../tools/experiments/MetalV2Shaders.metal) 与 [MetalV2Trainer.swift](../../tools/experiments/MetalV2Trainer.swift) 新增向后兼容开关 `--rgb-charb`、`--tex-freeze-opac`、`--gn-beta1` 及同纹素配对 4K/RGB-D 曲率诊断；新增受控评测脚本 [v2_step1_diag.py](../../tools/experiments/v2_step1_diag.py)（共享冻结对齐位姿 + 严格全串 CER / 相对 GT 原图 OCR 的 CER + 推理 `psf_eval=0/1` 解耦）。
  - `IROOM_RUN_GPU_TESTS=1` 运行 `AITest.Integration.test_paper_eval_mac` **8/8 通过**（含 `108/108` FP32 梯度抽查）。未改产品默认路径，未在 Windows / iOS 复测。
- **真实扫描受控实验关键结论（私有报告：`artifacts/studio/private_runs/paper_v2_step1_diag/step1_summary.md`）**：
  - **两项退化根因已定位并修复**：① `--tex-freeze-opac` 将 `S2_tea_table` 深度误差从 `21.0 mm` 降回 **`15.0 mm`**（持平 V1 `15.0 mm`），`S1` 从 `30.0 mm` 降至 **`27.3 mm`**；② 按实际曲率量级重新标定 `MAP-GN*`（`gn_beta1=0.80, lm=4.0, l2=0.08, tv=0.08, eta=0.50→0.15, maxStep=0.06`）后，三场景全图 `shSSIM` 较旧 V2 恢复 `+0.050–0.070`（`S1: E=0.691 / F=0.682` vs V1 `0.687`；`S2: F=0.797` vs `0.812`；`S3: F=0.783` vs `0.814`），`S2` / `S3` 首次在 seed 42 均得到非零 OCR（`11.9%` / `16.7%`）。
  - **严格解耦 3 种子 2×2 消融（`S1_bookshelf`，同 Charbonnier / Full-4K / 冻结不透明度）**：① `MAP-GN*` 相对 `Adam` 主效应显著（`shPSNR +0.89 dB`, `shSSIM +0.028`, `roiSSIM +0.075`, `OCR +16.4 pp`, `EW -1.18 px`）；② `EWA × GN*` 交互在 OCR 上为 `+9.8 pp (psf=0) / +6.6 pp (psf=1)`，但在 `shPSNR (-0.18 dB)`、`shSSIM (-0.006)`、`EW (+0.14 px)` 上为负/中性，不稳定。
  - **单开关隔离与同纹素配对诊断（`S1`, seed 42）**：① **`+AdaptiveRD` 是除 `MAP-GN*` 外的最大正向增量**（`D 60.7% → F_no_nyqsplit 77.0%`, `39.4M`, `CER vs GT 83.0% → 77.8%`），`E (26.5M)` 3 种子中位 `65.6%`、`F (43.1M)` **`75.4% [75.4, 83.6]`** 均稳超极简基线 `C (39.0M, 57.4%)`；② `+se(3)+Photo`（`-6.6 pp`）与 `+NyqSplit`（`-1.6 pp`）在当前冻结配置下无 OCR 正增益；③ **同纹素严格配对 `4K/RGB-D` 曲率比实测仅 `3.34× (C) → 3.79× (D) → 5.29× (F)`**（步长比 `1.36–1.53×`），原 `24–27×` 确系未配对统计虚高。
  - **书架朦胧感物理诊断**：实测 `S1` 书架 ROI `89%` 面片 `opac < 0.8`（中位 `0.567`），像素加权深度标准差中位 **`15.93 mm`**（P90 `56.31 mm`），FFT 中高频/高频能量仅剩 GT 的 `29.6%` / `8.8%`。
- **Go / No-Go 与下一步**：
  - **放弃**旧“三支柱耦合理论 / 27× 曲率 / 无幻觉 / Band-Limited”定位；
  - **保留**经受控实验验证的瘦身核心（`MAP-GN*` + `--tex-freeze-opac` + `AdaptiveRD`）。外部竞品复现清单、8 GiB 显存避坑与公平对比协议见 [COMPETITORS.md](../paper/COMPETITORS.md)。下一步先在 Windows RTX 3070 Ti（WSL2）用 Tier-1 竞品（`Textured Gaussians` / `A²TG` / `STRinGS`）跑同一份 `S1_bookshelf` 书架数据确认 SOTA 边界，再决定新论文切入点与 6–10 个独立文字场景补采。产品线 `IRGS v3` 暂维持不变。
  - **Windows/WSL2 基准数据集已打包发布**：由 [export_colmap_win_bench.py](../../tools/experiments/export_colmap_win_bench.py) 导出 `S1/S2/S3` 零泄漏标准 COLMAP 数据包（含 `colmap_vram8g/`、`colmap_full4k/`、`eval_heldout/`，通过 `pycolmap` 回读与 OpenGL↔OpenCV 往返重投影 `< 1e-6 px` / `< 2e-2 px` 校验）及原始 `.iroomscan` 归档，连同 `paper_scans_specs.zip`、`SHA256SUMS.txt`、`release_manifest.json` 共 9 项资产已上传并逐字节核验至私有 Release：<https://github.com/chen3286822/iRoom-data/releases/tag/v2-paper-win-bench-20261228>。

## 2026-12-27 · Band-Limited Adaptive Textured Surfels（V2 学术突破、3 种子验证与双栏论文定稿）

- **代码完成（三大耦合数学支柱 · 洁净室 Apple Silicon Metal 实现，保留 V1 基线 `MetalE03*` 冻结不动）**：
  - [MetalV2Shaders.metal](../../tools/experiments/MetalV2Shaders.metal)、[MetalV2Trainer.swift](../../tools/experiments/MetalV2Trainer.swift)、[RenderV2Views.swift](../../tools/experiments/RenderV2Views.swift)、[v2_ablation_mac.py](../../tools/experiments/v2_ablation_mac.py)：
    - **支柱 1（Projective Anisotropic EWA PSF 滤波）**：精确 12-FLOP 射线–平面雅可比 $\mathbf{J}_{g\leftarrow p}$、保特征方向谱截断（`maxVar=6.25`）、双线性二阶矩精确匹配（$\sigma_r^2=1/6$）、Nyquist 缩小阈值（`psfThresh=0.50`）与精确转置伴随反向传播；在论文中形式化证明并实证验证 **Proposition 1（Adam 坐标归一化抵消 EWA 低分辨率衰减）**。
    - **支柱 2（左乘 $\mathfrak{se}(3)$ 位姿反卷积 + 零均值仿射光度 + IRLS 对角 Gauss-Newton 稀疏纹理求解器）**：推导穿透 3DGS 投影与射线–平面纹理求交（$\mathbf{c}_k$ 交叉项恒等相消）的精确 $\mathfrak{se}(3)$ 梯度，配同张 4K 裁图刚体绑定、RGB-D 零均值规范投影与硬信任域（`15 mm / 0.86°`）；以 Charbonnier IRLS 物理像素数曲率实现稀疏精度 EMA + Levenberg–Marquardt 更新（每纹素 1 线程无竞争，`simd_sum` 归约），理论与实验证实 **Proposition 2（EWA–GN 耦合自动令清晰 4K 视图精度权重领先粗 RGB-D 视图 30–100×）**。
    - **支柱 3（Nyquist 匹配高频 AC 率失真自适应分辨率 + 共面 $2\times 2$ 分裂 + BA 门控全量 4K 采样）**：Stage-1 后 GPU 统计每面片高频残差梯度能量 $E_k^{\text{HF}}$ 与锁自由 IEEE-754 原子最大光学 Nyquist 跨度 $N_{\text{opt},k}$，对 $N_{\text{opt},k}>42$ 的高能量面片执行共面 $2\times 2$ 切面分裂，48 步拉格朗日对偶二分求解 $R_k\in\{0,4,8,16,32\}$ 并紧凑封装为 `IRGT v2`；Stage-2 启用 BA 注册一致性门控与 `50%` 均匀 + `50%` 梯度能量 CDF 动态全传感器 4K 切窗。
  - **论文源码与图表**：[main_v1.tex](../../docs/paper/main_v1.tex)（Feifei Chen，`Independent Researcher`，`chen3286822@gmail.com`，ORCID `0009-0001-3392-415X`，双栏学术排版）、[refs.bib](../../docs/paper/refs.bib)、[make_paper_v2_figures.py](../../tools/experiments/make_paper_v2_figures.py)、3 张出版级插图（`docs/paper/figures/{fig_teaser,fig_ablation_roi,fig_geometry_floaters}.png`）与本地零超宽告警编译成品 [main_v1.pdf](../../docs/paper/main_v1.pdf)（Overleaf 源码包存于私有 `artifacts/studio/private_runs/paper_v2_mac/overleaf_v2.zip`）。
- **编译与实测证据（代码完成 / 编译通过 / 梯度核对 / 3 种子 0 泄漏真机扫描画质）**：
  - **108/108 严格 FP32 中心差分梯度检验全部通过**（`v2_trainer --mode gradcheck`，`atol=1e-5, rtol=1e-4`，已接入 [test_paper_eval_mac.py](../../AITest/Integration/test_paper_eval_mac.py) 回归测试）：几何+SH3 `58/58`、双线性纹理 `12/12`、支柱 1 EWA `15/15`、支柱 2A $\mathfrak{se}(3)$ 位姿 `6/6`、支柱 2B 6-DOF 光度 `6/6`、支柱 2C GN Hessian `16/16` 非零、支柱 3 异构 `{0,4,8,16}`+EWA `11/11`。
  - **零渲染开销实测（Apple M3 Pro，端到端 `1920×1440`）**：V1 均匀 `16×16` 为 `63.3 ms/view`，V2 Compact `IRGT v2`（含投影 EWA）为 `62.5 ms/view`，V2 Iso 为 `62.7 ms/view`。
  - **三组无隐私真机扫描 0 泄漏 3 种子评测（`seeds 42/43/44`，1,500 步统一超参，私有数据留存 `artifacts/studio/private_runs/`）**：
    - `S1_bookshelf`（书架，多尺度中英文书脊）：Vision OCR 从 Brush/Plain 3DGS 的 `0.0%`、V1 均匀 `16×16`（`39.0 MiB`）的 `59.0%` 提升至 **V2 Iso（`43.1 MiB`）3 种子中位 `78.7% [73.8, 86.9]`（峰值 `80.3% [78.7, 88.5]`，对比原图上限 `96.7%`）**、ROI PSNR `19.11 [19.07, 19.52] dB`（`+1.26 dB`）、边宽 `3.29 [3.27, 3.73] px`（`-16.7%`）、漂浮率 `0.60%`；**V2 Compact（`26.5 MiB`，体积缩小 `32%`）** 实现 3 种子中位 OCR **`72.1% [62.3, 77.0]`**（`+13.1%`）与 ROI PSNR `18.60 dB`（`+0.75 dB`），严格 Pareto 占优。逐层消融完整复现 `59.0% → 54.1% (+P1/Adam) → 67.2% (+GN) → 72.1% (+se(3)+Photo) → 78.7% (+P3)`。
    - `S2_tea_table`（茶几，2 mm 药盒小字 + 塑料袋 + 100 mm 卷尺）：V2 Iso 3 种子中位边宽从 `7.87 px` 锐化至 **`5.91 [5.89, 6.11] px`（`-1.96 px`）**、锐度 `+86%`（`0.076 → 0.141`）、漂浮率 `0.27%`、卷尺物理测距误差 `2.58 [2.34, 4.51] mm`（2,500 步 `2.19 mm`）；未门控全量 4K 变体在塑料袋覆盖下达到 `7.1%`（峰值 `14.3%`）OCR，诚实记录半透明覆盖物理上限。
    - `S3_sideboard`（边柜，深色暗格 + 曲面瓶贴）：V2 Compact（`25.5 MiB`）3 种子中位 AlPSNR `20.35 dB`、边宽 `6.20 px`（2,500 步 `5.90 px`）、锐度 `+43–55%`，漂浮率从 Brush `47.00%` / 去 LiDAR `33.24%` 压低 `15×` 至 **`3.19% [3.00, 3.30]`**，深度误差 `14.4 mm`。
- **未验证项与下一步**：
  - **未验证 / 未移植项**：V2 算法与 `IRGT v2` 目前在 macOS Apple Silicon Metal 实验管线完成全部验证；**Windows RTX 3070 CUDA NVRTC 移植、iOS Metal `IRGT v2` 真机漫游器移植与真机帧率/显存实测、以及 `run_joint_training_ba` 内置 `c=2` LiDAR 尺度精修**尚未实施。
  - **下一步**：确认论文成稿与审稿意见后，按需将 V2 支柱 1–3 与 `IRGT v2` 回并至产品线 Studio（Mac Metal + Windows CUDA）及 iOS 漫游器，并在 `iPhone 17 Pro Max` 补齐 `IRGT v2` 真机帧率与逐像素 MAE 核对。

## 2026-12-27 · Studio 前处理实时进度、界面简化与三组论文场景重建

- **三组无隐私论文场景重建与发布完成（Mac M3 Pro · `IRGS v3 SH3`）**：
  - `书架`（223 帧 RGB-D + 31 张 4K 静帧）：自动 4,800 步、`99,021` 面片，耗时 `405.7 s`，已发布至本机 Studio 家庭（`media=cb593b37008a4b6a91b95046f12cad5b`）。
  - `茶几`（原 `茶几2`，含药盒中英文小字 + 黄色毫米卷尺 + 半透明塑料袋；179 帧 RGB-D + 29 张 4K 静帧，曝光锁死 `12.50 ms`）：自动 4,800 步、`96,041` 面片，耗时 `581.5 s`，已发布并重命名为 `茶几`（`media=7fdbe6c96fd44babb3adab647505ac76`）。
  - `边柜`（逐帧剔除含矿泉水箱快递贴纸的 7 帧及 2 张 4K 静帧后连续重编为 145 帧 RGB-D + 32 张 4K 静帧，`check_capture` 全量通过）：已重建并发布至本机 Studio 家庭（`media=730cc66c4377493cb165921a26a15a78`）。
- **代码完成（Studio 进度透明化、界面减负、跨房间发布修复与房间重命名）**：
  - [metal_trainer.py](../../tools/splat/metal_trainer.py)、[cuda_trainer.py](../../tools/splat/cuda_trainer.py)、[core.py](../../tools/studio/core.py)：在 `prepare_metal_dataset` 与 `_try_joint_ba` 补齐分阶段回调（SIFT 特征提取、多视角匹配、PyCOLMAP `next_image_callback` 实时闭环对齐计数、米制尺度校准、点云融合、训练视图准备、4K 静帧切分），并在 BA 阶段透传 `Cancelled` 中断；修复 `Job.publish()` 在训练期间同步其他无关房间导致全局 `revision` 增长时误报冲突的问题。
  - 房间重命名全栈打通：[store.py](../../server/store.py) 新增 `POST /api/rename`（同步推进 `updatedAt` 支持多端无损同步），[worker.py](../../tools/splat/worker.py) / [protocol.py](../../tools/studio/protocol.py) / [Studio.swift](../../tools/studio/mac/Studio.swift) / [App.swift](../../tools/studio/mac/App.swift) 支持在 macOS Studio 房间列表直接点击铅笔图标或右键重命名，[LocalHome.swift](../../iOS/iRoom/LocalHome.swift) / [Service.swift](../../iOS/iRoom/Service.swift) / [iRoomApp.swift](../../iOS/iRoom/iRoomApp.swift) 支持 iPhone 端离线/在线长按房间胶囊或右上角「…」重命名并双向同步。
  - [Engine.swift](../../tools/studio/mac/Engine.swift)、[Studio.swift](../../tools/studio/mac/Studio.swift)、[App.swift](../../tools/studio/mac/App.swift)：移除主界面的手动「训练步数」输入框（改由后端自动按场景规模匹配，内置示例与 `--smoke` 保留内部 100 步），移除重复绿色自动发现横幅与「载入已有任务…」按钮（移至菜单栏），将房间改为直观平铺列表 + 图标刷新按钮，底部任务栏实时展示前处理子阶段文案与百分比。
  - [MainWindow.xaml.cs](../../tools/studio/windows/MainWindow.xaml.cs)：同步接入 `prepare` 子阶段 `message` 与 `progress` 进度条显示。
- **编译与回归证据**：
  - `AITest.Integration.test_studio`、`test_m6_integration`、`test_paper_eval_mac`（含新增的 `test_prepare_metal_dataset_reports_substage_progress`、`test_publish_tolerates_unrelated_room_sync_during_training`、`test_rename_room_protocol_and_server` 与 Swift `CheckLocalHome` 重命名校验）全部通过；iOS 无签名 Release（`generic/platform=iOS`）构建通过。
  - `python -m tools.studio.build` 重打包并签名安装至 `/Applications/iRoom Studio.app`（`codesign --verify --deep --strict` 通过，Spotlight 唯一实例），重启后本机共享在线且 `厨房 / 书架 / 茶几 / 边柜` 均已就绪。
- **未验证项与下一步**：
  - Windows `MainWindow.xaml.cs` 在 Mac 端未执行 `.NET` 编译与实机验证；iOS 端房间重命名已编译通过但尚未推送覆盖安装至真机；下一步基于 `书架 / 茶几 / 边柜` 三组无隐私场景运行 `paper_eval_mac.py` 留出评测并推进画质优化（4K 覆盖切分 / 每帧曝光补偿 / 自适应纹理分辨率）。

## 2026-12-27 · Mac / iOS 多节点双向同步补齐、Xcode 编译验证与论文评测工具落地

接续 `a87165a`，在 Mac M3 Pro 端补齐并验证多节点同步的 macOS / iOS 侧实现，同时落地 [论文推进计划](paper_plan.md) 中 Mac 与 iOS 端评测脚本：

- **代码完成**：
  - **iOS 统一单家庭与多节点配对加固**（[LocalHome.swift](../../iOS/iRoom/LocalHome.swift)、[Service.swift](../../iOS/iRoom/Service.swift)、[iRoomApp.swift](../../iOS/iRoom/iRoomApp.swift)）：
    - 修复 `PairingStore.activeNode` 在用户显式断开（`activeId = nil`）后重启误激活首个节点的边界问题；修复历史分地址目录迁移排序，使最近同步目录在时间戳并列时胜出，并在 `mergeRoom` 保留全部非空附件字段（`raw/usdz/structure/floorAO/floorTexture/frames/splat`）。
    - 修复 `Service.swift` `pair()` 首次同步失败时 `online` 未回落、`synchronize()` 仅在 HTTP `404` 退回旧服务端路径（避免瞬断/鉴权失败静默退级）、`handleDiscoveredStudios()` 并发重入防抖，以及消除 `api.download` 的 `#ImplicitStrongCapture` 编译告警。
    - `HomeView` 离线状态卡新增已配对局域网设备一键重连入口；新增 Swift 单测 [CheckLocalHome.swift](../../AITest/Integration/CheckLocalHome.swift) 覆盖 `PairingStore`、独立 `updatedAt`/`splatUpdatedAt` 合并、删除墓碑防复活与非破坏性迁移。
  - **macOS Studio 对端双向同步补齐**（[Engine.swift](../../tools/studio/mac/Engine.swift)、[Studio.swift](../../tools/studio/mac/Studio.swift)、[App.swift](../../tools/studio/mac/App.swift)、[build.py](../../tools/studio/build.py)）：
    - `Engine.swift` 为 `StudioEvent` 增加 `sync-peer` 字段与自定义 `Decodable`，同时兼容 `rooms` 返回数组与 `synced` 返回房间总数整数。
    - `Studio.swift` 与 `App.swift` 对齐 Windows Studio 补齐 `sync-peer` 双向同步（连接外部 Windows Studio / NAS 自动与本机家庭无损合并并展示上传/下载进度、支持「与本机双向同步」与「切回本机共享」）；`build.py` 为 macOS PyInstaller 显式声明 `tools.studio.mdns`、`tools.splat.metal_trainer` 及 `pycolmap`/`numpy` 二进制收集。
    - 修复 macOS 27 SwiftUI `.sheet` 内漫游白屏（[SplatView.swift](../../iOS/iRoom/SplatView.swift)）：为 macOS `SplatMTKContainer` 启用 `wantsLayer = true` 并在 `setup`/`viewDidMoveToWindow`/`viewDidChangeBackingProperties`/`layout` 同步 `CAMetalLayer.contentsScale = backingScaleFactor`（解决 `.sheet` 下 `contentsScale = 0` 导致 WindowServer 合成白屏问题），异步加载模型期间亦正常清屏提交。
  - **Mac & iOS 论文预印本评测工具**（[paper_eval_mac.py](../../tools/experiments/paper_eval_mac.py)、[run_iphone_bench.py](../../tools/experiments/run_iphone_bench.py)、[test_paper_eval_mac.py](../../AITest/Integration/test_paper_eval_mac.py)）：
    - `paper_eval_mac.py` 支持从任意新采 `.iroomscan` 自动生成 0 泄漏 `split.json` 与仅训练帧 `conf==2` LiDAR 初始点云，批跑 V1 论文全部 7 组对比/消融方案 × 3 种子（打包单文件 `IRGS v3`），同时输出**原始留出位姿**与**冻结场景测试期 SIFT+PnP 位姿对齐**两套指标（含可选 `LPIPS`、关闭语言纠错的 Apple Vision OCR、10%–90% 边宽、漂浮率、深度/平面残差、**S2 直尺物理尺度误差 mm**）以及 Overleaf 兼容 `tables.tex` 与 `compare.html`。
    - `run_iphone_bench.py` 封装 `xcrun devicectl` 自动化 Mac → iPhone `DeviceIRGSBenchView` 真机基准闭环（推送 `IRGS v3`/漫游路径、拉取原生帧率/内存/热状态与 `1920×1440` 渲染图、与 Mac `BenchRoaming` 逐像素核对 MAE、跑 Vision OCR 并自动清理手机临时基准目录）。
- **编译与自动化回归证据**：
  - **iOS 编译通过**：`CheckCoverage.swift`、`CheckMotion.swift`、`CheckLocalHome.swift` 全部通过；iOS 无签名 Release（`generic/platform=iOS`）与签名 Debug（已连接 `iPhone 17 Pro Max`）均 `BUILD SUCCEEDED`，改动文件 0 告警。
  - **macOS Studio 重打包与安装通过**：`python -m tools.studio.build` 产出并签名安装至 `/Applications/iRoom Studio.app`（`codesign --verify --deep --strict` 通过，已清理构建目录重复 `.app`，Spotlight 唯一实例）；冻结 `StudioCore` 实测 `share` 正确输出 `node_id`/`role="studio"`，`sync-peer` 与模拟 NAS 节点双向收敛通过。
  - **全量集成测试通过**：开启 `IROOM_RUN_GPU_TESTS=1 IROOM_GPU_TEST=1`，`AITest/Integration` **74 项全部通过（71 ok，3 项跳过：Windows CUDA PyTorch 与 opt-in Chromium WebGL）**，含新增 6 项 `test_paper_eval_mac.py`（0 泄漏划分、S2 直尺测距、冻结场景刚体位姿对齐、LaTeX 表导出、iOS `CheckLocalHome` 与 macOS `StudioEvent` 解码）。
- **未通过 / 待真机确认项与下一步**：
  - 本轮未向已连接 iPhone 推送覆盖安装（保护手机现有数据）；**iPhone 真机跨 Mac / Windows Studio 现场切换同步**与 **4 组无隐私公开场景（`S1..S4`）真机拍摄 + 正式论文批跑/真机帧率回读**待用户确认后推进。

## 2026-12-26 · 多节点统一家庭离线双向同步与多设备记忆配对改造

- **角色与拓扑定型**：iPhone 为采集层（唯一输入源）+ 统一家庭主状态持有者 + 移动展示端；Mac Studio 与 Windows Studio 为数据加工与桌面展示节点（无需同时开机）；NAS 为完全可选的数据中转与 Web 展示端（不依赖 NAS 或 Web 也可完整闭环）。
- **代码完成**：
  - **服务端与同步协议**（[store.py](../../server/store.py)、[__main__.py](../../server/__main__.py)、[scene.py](../../server/scene.py)）：
    - 为每个节点持久化 `nodeId`（`.node_id`）及 `role`（`studio` / `nas`），随 `GET /api/state` 返回；新增 `deleted_rooms` 墓碑表，避免离线节点重连时复活已删除房间。
    - 新增 `GET /api/media-ids`、`HEAD /api/media/<id>` 与 `POST /api/media?ext=...&id=<uid>`（保留跨节点不变媒体 ID，同内容幂等、异内容冲突拒绝 `400`、禁止 `local_*` 临时 ID）。
    - 新增 `POST /api/sync` 幂等双向状态汇聚：按房间 `updatedAt` 与 `splatUpdatedAt` 独立合并，编辑家具/物品与 Studio 重建新 `splat` 互不覆盖，单侧持有 `splat` 或 `frames` 时永不被空节点覆盖。
    - `python -m server --host 0.0.0.0 --role nas` 支持可选 mDNS 广播 `_iroom._tcp.local.`（携带 `TXT id=<nodeId>, role=nas`）。
  - **Studio 与可选 NAS 双向同步**（[mdns.py](../../tools/studio/mdns.py)、[worker.py](../../tools/splat/worker.py)、[core.py](../../tools/studio/core.py)、[protocol.py](../../tools/studio/protocol.py)、[MainWindow.xaml](../../tools/studio/windows/MainWindow.xaml)、[MainWindow.xaml.cs](../../tools/studio/windows/MainWindow.xaml.cs)、[Engine.swift](../../tools/studio/mac/Engine.swift)、[Studio.swift](../../tools/studio/mac/Studio.swift)）：
    - `mdns.py` 修复 Windows 多网卡（WSL/VMware 虚拟网卡）A 记录串扰问题，改为按网卡独立广播本网卡 IPv4 与 `TXT id/role`，并缩短周期广播至 15 s；macOS Studio 同步在 `NetService` 写入 `TXT id/role`。
    - 新增 `sync_with_peer` / `sync-peer` 动作，Windows Studio「云端」页签支持连接可选 NAS 时自动/一键与本机家庭双向同步房间、扫描与实景。
  - **iOS 统一单家庭与多设备 Keychain 记忆**（[Models.swift](../../iOS/iRoom/Models.swift)、[LocalHome.swift](../../iOS/iRoom/LocalHome.swift)、[Service.swift](../../iOS/iRoom/Service.swift)、[iRoomApp.swift](../../iOS/iRoom/iRoomApp.swift)）：
    - `LocalHome` 合并为单一 `home` 目录，首次启动非破坏性迁移并合并历史按地址拆分的目录与缓存文件（保留原目录不清理历史资产），切换 Mac / Windows Studio / NAS 不再丢失既有房间（如 Mac 端厨房）。
    - 新增 `PairingStore`（Keychain `nodes` 项，兼容迁移旧单条 `Pairing`），同时记住多台 Studio 与 NAS 的 `nodeId`、地址与配对码，切换设备不忘记旧配对码；`StudioDiscovery` 解析 mDNS `TXT id/role`，局域网发现已配对设备时自动重连并双向同步（含中继 `frames` 与 `splat`），支持离线删除并同步墓碑。
- **验证状态（区分代码完成 / 编译通过 / 真机通过）**：
  - **Windows / 服务端测试通过**：`AITest/Integration` 全量回归（含新增 `test_multi_node_offline_bidirectional_sync_and_tombstones` 与 `TXT id/role` mDNS 单测）全部通过，完整覆盖 iPhone → Mac Studio (`splat_v1`) → Mac 离线 → 空 Windows Studio 零重复同步 → 并发改名+重建 `splat_v2` 独立合并 → 可选 NAS `sync-peer` → Mac 恢复在线收敛且不复活已删房间。
  - **Windows 独立 `.exe` 编译与冒烟**：见下方同日记录及最新 `iRoom Studio.exe` 构建校验结果。
  - **未验证项（Windows 环境限制）**：本机无 Xcode，**iOS (`Models/LocalHome/Service/iRoomApp.swift`) 与 macOS Studio (`Engine/Studio.swift`) 的 Swift 编译及 iPhone 真机跨 Mac/Windows Studio 切换自动同步尚未实测**，需在 Mac 上 `git pull` 后经 Xcode 编译安装至 iPhone 验证。

## 2026-12-26 · Windows RTX 3070 Ti（8 GiB VRAM）CUDA 纹理面片内核与 Studio 主路径跑通

- **环境与硬件**：Windows 10/11 x64、**NVIDIA GeForce RTX 3070 Ti（8,192 MiB VRAM，SM 8.6，驱动 `620.02`）**、独立虚拟环境 `.venv`（Python `3.10.6`、`torch 2.6.0+cu124`、`numpy 2.2.6`、`pillow 12.3.0`、`pycolmap 3.13.0`、`playwright 1.66.1`、`.NET SDK 9.0.321`）。
- **代码完成（零 MSVC / 零 CUDA Toolkit 依赖，洁净室 1:1 移植）**：
  - [CudaE07Shaders.cu](../../tools/experiments/CudaE07Shaders.cu) + [cuda_e07_backend.py](../../tools/experiments/cuda_e07_backend.py) + [torch_e07_trainer.py](../../tools/experiments/torch_e07_trainer.py)：将 `MetalE03Shaders.metal` 的全部 12 个计算核与 `MetalE03Trainer.swift` 训练管线洁净室移植至 CUDA，运行时通过 PyTorch 自带 `nvrtc64_*.dll` + 驱动 `nvcuda.dll` 编译至 PTX（`compute_86`）并在 PyTorch CUDA Stream 上原生执行，利用 GPU CUB `torch.sort` 排序与单视角流式上载确保大房间稳定运行在 8 GiB 显存内。
  - [cuda_trainer.py](../../tools/splat/cuda_trainer.py)、[core.py](../../tools/studio/core.py)、[protocol.py](../../tools/studio/protocol.py)：复用 `metal_trainer.py` 的全量闭环 PyCOLMAP BA、光电点云融合与 4K 静帧切片逻辑；Windows 检测到 CUDA GPU 时自动走 `cuda_surfel` 输出单文件 `IRGS v3 SH3`（默认 1,500 步，无实验开关；无 CUDA 时自动回退 Brush 0.3.0）。
  - Windows 兼容性与提速优化：[refine.py](../../tools/splat/refine.py) 与 [metal_trainer.py](../../tools/splat/metal_trainer.py) 解决 Windows 中文用户名路径导致 `pycolmap` C++ ANSI `ExistsDir` 失败的问题（自动优先使用 ASCII 临时目录），并新增 **FP32 双向比值+互检 GPU SIFT 匹配器**（`_match_sift_gpu_or_cpu` + `pycolmap.verify_matches`，大房间结合 ARKit 朝向过滤规避重复瓷砖误匹配）；[mdns.py](../../tools/studio/mdns.py) 实现零依赖 RFC 6762/6763 mDNS 广播 `_iroom._tcp.local.`；[MainWindow.xaml.cs](../../tools/studio/windows/MainWindow.xaml.cs)、[MainWindow.xaml](../../tools/studio/windows/MainWindow.xaml)、[CloudView.cs](../../tools/studio/windows/CloudView.cs) 与 [build.py](../../tools/studio/build.py) 对齐 Mac 体验（启动自动开启局域网共享与自动发现、固定 6 位配对码+换新码、3 秒自动轮询房间、自动推送回手机、本地结果推送手机、`IRSCAN v2` 校验、`IRGS v3` 点云预览、打包独立可双击 `iRoom Studio.exe`）。
- **实测证据（编译通过 / 数值核对 / 合成回归 / 显存压测 / 独立安装包冒烟）**：
  - **E07 FP32 微样本核对（`e07_parity.py`，`atol=1e-5, rtol=1e-4`）**：PyTorch CUDA 与 NVRTC CUDA 内核均 **28/28 项全部通过**（投影误差 `≤ 1.19e-7`、前向渲染 3,072 浮点 `≤ 3.58e-7`、损失 `≤ 1.28e-8`、单步 Adam / Sparse Tex Adam `≤ 2.38e-7`）。
  - **70 项解析梯度有限差分检验（`torch_e07_trainer.py --mode gradcheck --device cuda`）**：58 项几何梯度（`pos/scale/rot/opac/sh`，`max_abs ≤ 6.03e-6`）+ 12 项纹理梯度（`tex`，`max_abs = 5.56e-7`）**70/70 全部通过**。
  - **全量集成测试**：开启 `IROOM_RUN_GPU_TESTS=1`、`IROOM_GPU_TEST=1` 与 Edge WebGL2，`AITest/Integration` **67 项全部通过（61 ok，6 项 macOS 专属 Metal/Swift 跳过）**，涵盖 CUDA 核对与梯度检查、mDNS `_iroom._tcp.local.` 报文校验、Studio CUDA 训练→`IRGS v3` 打包→重开→发布→回读 SHA-256、训练中途取消清理、PyCOLMAP 束调整以及 Edge WebGL2 渲染 `IRGS v3`。
  - **独立可双击 `iRoom Studio.exe` 打包与全链路冒烟**：`python -m tools.studio.build` 构建至 `artifacts/studio/dist/0.3.0/iRoom Studio/iRoom Studio.exe`（0 警告 0 错误）；打包内 `StudioCore.exe` 实测返回 `stage="sharing", bonjour=true, port=8765`；`"iRoom Studio.exe" --check-ui` 退出码 `0`；`"iRoom Studio.exe" --smoke sample.iroomscan` 退出码 `0`（100 步 CUDA `IRGS v3` 训练 `4.48 s` + `CloudView` 点云预览 `result.png` + WebView2 WebGL2 漫游及移动/复位 `walk.png` 全部通过）。
  - **3 种子基准与 8 GiB 显存满载压测（合成样本）**：
    - 合成客厅（`studio_sample --room`）3 种子（42/43/44）× 1,500 步：单次训练 **`20.32–20.76 s`**（端到端 `24.30–24.49 s`），输出 `IRGS v3 SH3` **`86.32–86.38 MiB`（101K 面片）**，峰值显存 **`1,706.4 MiB`**，零 OOM / 零 NaN。
    - 100 视角 `1280×960` 满载压测（`max_splats=135,000`、`16×16` 纹理、1,500 步，CPU RAM 流式上载）：耗时 **`122.30 s`**，峰值显存仅 **`2,125.9 MiB` / 8,192 MiB**（保留 ~6 GiB 显存余量），收敛至 `rgb=0.0007, geom=0.0017`，成功导出校验 `IRGS v3 SH3`（`34.25 MiB`）。
  - **真实 600 帧厨房扫描端到端实测（与 Mac M3 Pro 同一份私有扫描包，未入库）**：
    - `check_capture` 只读校验通过：600 帧 `1920×1440` RGB-D + 85 张 `4032×3024` 4K 静帧，IMU 双路 `100.5 Hz`（`max_gap_ms = 9.95`，0 断采）。
    - **BA 提速实测**：引入 FP32 双向 GPU SIFT 匹配后，240 图（200 视频 + 40 张 4K）闭环 BA 从约 `600 s` 压缩至 **`134.03 s`（提速 4.5×）**，注册 `193/240` 图（159 视频帧 + 34 张 4K）、平均重投影误差 **`1.137 px`**、消除 `19.8 mm` 漂移、三角化 `8,104` 光学 3D 点；叠加 **4,800 步 RTX 3070 Ti GPU 训练 `176.56 s`（2.94 min，较 M3 Pro 快 2× 以上）**，整屋 600 帧端到端总耗时降至 **约 `5.8 min`**（快于 MacBook M3 Pro 的 `8.2 min`）。
    - 峰值 GPU 显存仅 **`1,792.4 MiB`（1.75 GiB / 8 GiB VRAM）**，峰值进程内存 **`7,435.3 MiB`（7.26 GiB）**；输出单文件 `IRGS v3 SH3` **`82.66 MiB`（`96,735` 面片）**，与 Mac M3 Pro（`82.66 MiB` / `96,733` 面片）几乎一致。
    - 导出后量化 `IRGS v3`（fp16 几何/SH3 + int8 `16×16` 纹理）在 8 个均匀分布视角回读实测：PSNR 均值 **`27.87 dB`**（中位 `27.14 dB`，范围 `25.95–31.63 dB`，首尾回访视角分别为 `25.95 / 26.67 dB`），RTX 3070 Ti `1280×960` 渲染中位帧时 **`3.85 ms`（`259.4 fps`）**。已目视核查私有首/中/尾对比图（水槽、黄瓶、燃气报警器、热水器面板 `44` 读数与贴纸），无重影拖影与漂浮点。
- **未验证项与下一步**：
  - 本机为 Windows，**未验证 Xcode、iOS/macOS Swift 构建与 iPhone 真机局域网配对/漫游**（局域网 mDNS 广播在 Windows 侧已单测与实机绑定 `5353` 端口验证，真机首次连接时若弹出 Windows Defender 防火墙需允许专用网络访问）；上述 8 视角 PSNR 为训练集内回读，独立留出房 LPIPS 验收待后续补齐。

## 2026-12-26 · 600 帧全屋多圈扫描闭环 BA + 4K 静帧修复（v3）

- **问题定位**：真实 600 帧（254.9 s、85 张 4K 静帧）全屋厨房扫描在 v2 无 BA 路径下，多圈回访同一水槽/热水器区域时出现严重斜向涂抹重影。原图逐帧核查清晰无拖影，RANSAC 特征重投影实测证实根因为 **ARKit 长时间多圈累积漂移**：相邻 0.9 s 误差 `3.4 px`，首尾回访（247.3 s）偏移高达 **`295.1 px`（中位 Sim3 漂移 `20.4 mm`、最大 `494.2 mm`）**；且 v2 对 `>56` 帧大场景跳过了 BA 与全部 4K 静帧。
- **修复实现**（[metal_trainer.py](../../tools/splat/metal_trainer.py)、[test_m6_integration.py](../../AITest/Integration/test_m6_integration.py)）：
  - 大房间改为 **200 帧稠密视频关键帧 + 40 张均匀 4K 静帧全量 PyCOLMAP 闭环 BA**（`match_exhaustive` + 75% 截尾 Umeyama Sim3 对齐 + 高置信 LiDAR 深度尺度校准，放开 COLMAP 任意尺度门限并增加中位残差安全阀），**禁止混用未对齐的原始 ARKit 位姿**。
  - BA 闭环通过后，用闭环位姿重新反投影 `conf == 2` LiDAR 初始点云并与光学 3D 点融合，全量纳入 100 帧闭环视频帧 + 全部已注册 4K 静帧原生 `960×720` 切片（3 切片/张），两阶段训练扩展至 `4800` 步、`max_splats <= 135K`。
- **实测证据（本机私有 600 帧厨房扫描，未入库）**：
  - PyCOLMAP 在 ~51–107 s 内收敛为单一全局统一地图（200 帧注册 165 帧、40 张 4K 注册 36–37 张、平均重投影误差 **`1.132 px`**，从 `295.1 px` 漂移收敛至亚像素级；LiDAR 尺度一致性 IQR `0.0042`）。
  - 全流程（含 BA + 4800 步 Metal 训练 + 打包）耗时 **`491.7 s`（8.2 min）**，峰值内存 **`6.32 GiB`**，输出单文件 `IRGS v3 SH3` **`82.66 MiB`（96,733 面片）**；M3 Pro `BenchRoaming` 实测 `1280×960` 端到端 `4.77–6.04 ms`（`165–210 fps`）。
  - 8 视角 PSNR 均值为 **`25.98 dB`**（范围 `19.94–32.62 dB`，水槽首尾分别 `25.79 / 27.01 dB`），较无 BA v2（早/中/晚 `18.64 / 19.97 / 22.59 dB`，均值 `20.40 dB`）提升 **`+5.58 dB`**，较 Brush 0.3.0 15,000 步 35.1 min 基线（`18.36 / 12.31 / 14.92 dB`，均值 `15.20 dB`）提升 **`+10.78 dB`**。目视核查水槽、黄瓶、燃气报警器、墙面插座、热水器贴纸及 3 组未见插值漫游视角，拖影与漂浮点消失。
- **构建、回归与下一步**：
  - `IROOM_RUN_GPU_TESTS=1 IROOM_GPU_TEST=1` 专项回归（`test_m6_integration`、`test_studio`、`test_hd_texture`、`test_e07_portability`）全部通过（新增任意尺度 Sim3 截尾回归单测通过）；`/Applications/iRoom Studio.app` 已重打包签名安装（Spotlight 唯一实例，内置 `pycolmap`），新模型已保留为 Studio 历史记录（未改动历史结果）。
  - **待真机确认与后续优化**：请用户在 iPhone 17 Pro Max 实机漫游验收 v3 厨房；后续可增加训练期每帧仿射曝光/白平衡补偿消除大面积纯色橱柜/吊顶的轻微色温斑驳（以及可选的标定卡精准模式）；Windows RTX 3070 仍按授权搁置。

## 2026-12-25 · M5 选型签收与 M6 产品集成完成（MacBook + iPhone 单流程闭环）

按用户明确授权（搁置 Windows RTX 3070 实测，以 Mac 闭环为准解锁 M6），提交 [M5 选型决策记录](decisions.md) 并完成 M6 全链路产品集成（单自动流程、无实验开关、向后兼容 `v0/v1/v2`）：

- **全端单文件 `IRGS v3` 协议打通**：
  - [ply_to_splat.py](../../tools/splat/ply_to_splat.py)：正式收录 `pack_irgs_v3` / `validate_irgs_v3`（32B 头 + `SH3/SH0` + `16×16 int8` 纹理 + 32B 对齐 + 单 SHA-256），`tools/experiments/irgs_v3.py` 复用同一实现。
  - [worker.py](../../tools/splat/worker.py) 与 [server/__main__.py](../../server/__main__.py)：校验并接受 `IRGS v1 / v2 / v3`，拒绝非法 flags、不支持的 `tex_res` 或截断文件。
  - [SplatView.swift](../../iOS/iRoom/SplatView.swift) 与 [web/splat.js](../../web/splat.js)：iPhone / macOS Metal 完整渲染 `IRGS v3` 面片纹理（与 Mac 逐像素零差），WebGL2 兼容加载 `IRGS v3` 几何与 SH3，原 `v0/v1/v2` 管线零回归。
- **macOS Studio 单自动重建流程**：
  - [metal_trainer.py](../../tools/splat/metal_trainer.py)、[core.py](../../tools/studio/core.py)、[protocol.py](../../tools/studio/protocol.py)、[build.py](../../tools/studio/build.py) 与 [Studio.swift](../../tools/studio/mac/Studio.swift) / [App.swift](../../tools/studio/mac/App.swift)：macOS 默认切换至 M5 选定 Metal 纹理面片内核（默认 1,500 步、约 3 分钟；100 步示例冒烟数秒完成；有 4K 静帧且 SIFT 匹配充足时自动运行联合 BA + 光电点云融合，无静帧或合成样本自动退回 LiDAR RGB-D 纹理训练），支持实时进度回报与中途取消清理。Windows 路径保持原有 Brush 逻辑未受影响。
- **真实扫描端到端验收与全量回归**：
  - 真实采集包 `high.iroomscan`（26 帧 RGB-D + 4 张 4K 静帧）经 `LocalServer` → `Studio Job`（默认 1,500 步，全流程 **193.5 s**）→ 单文件 `IRGS v3 SH3`（`25.40 MiB`、`29,722` 面片）→ `Job.reopen()` 发布与回读 SHA-256 校验通过；发布后模型在 `1920×1440` 渲染的 ROI 经非生成式 Vision OCR 达 **`100.0%`（26/26 字全中）**（`医用外科口罩说明书 INSTRUCTION FORUSE`，已目视核查 `m6.product_verify/m6_roi_03.png`）。
  - 全量 `IROOM_RUN_GPU_TESTS=1 IROOM_GPU_TEST=1` `AITest/Integration` **63/63 通过**（含新增 [test_m6_integration.py](../../AITest/Integration/test_m6_integration.py) 的服务端正负例、离线训练/重开/发布与中途取消清理）；macOS Studio SwiftUI 与 iOS 无签名 Release 构建通过。
- **未通过 / 搁置项**：Windows RTX 3070 实测与移植激活、独立留出房采集 + LPIPS、iPhone 连续十分钟热稳定性与 M1/M2 产品细项（见 [capture.md](capture.md)）待后续补测。

## 下一轮优先级

1. **论文预印本推进（V1 Preprint）**：详见 [论文推进计划](paper_plan.md)——完成 4 组无隐私公开场景采集（书架、桌面、茶几、角落多圈）、RTX 3070 Ti 公开基线（`Brush 0.3.0` + `gsplat` 3DGS/2DGS）与 `LPIPS` / 非生成式 OCR 批跑评测，以及英文 LaTeX 撰写与 Zenodo DOI / arXiv 发布。
2. **打包与真机日常体验**：如需要桌面 `.app` 安装包可运行 `python3 -m tools.studio.build` 打包新版 macOS `iRoom Studio.app`，并在已连接 iPhone 上走一遍完整采集 → Studio 重建 → 发布 → 手机实时漫游。
3. **后续可选补齐**：新采独立留出房间验收及 M1/M2 剩余产品检查项。

## 2026-12-25 · E07 真机验证（iPhone 17 Pro Max · Apple A19 Pro GPU）

在 [SplatView.swift](../../iOS/iRoom/SplatView.swift) 保持 `v0/v1/v2` 原管线与 `test_splat_metal.py` 不变的前提下，新增单文件 `IRGS v3` 只读渲染管线（`splatTexVertex` / `splatTexFragment`），并通过仅限 `#if DEBUG && !os(macOS)` 且受环境变量 `IROOM_BENCH_DIR` 控制的自动真机基准（Release 构建完全剔除，无用户界面开关），在已连接的 **iPhone 17 Pro Max（Apple A19 Pro GPU / iOS 27.2 Build 24B119）** 上以原生 **`1320×2868`** 分辨率实测全部 3 场景 × 3 格式（共 9 模型、各 60 帧平滑路径 + 原生 `1920×1440` 留出视角回传；测后已清空手机沙盒临时文件，未改动用户家庭数据）：

|场景 / 格式（`-O` Swift）|面片数 / 文件|A19 Pro GPU P50 / P95|CPU 排序 P95|总帧时 P95（FPS）|进程常驻内存|热状态|真机 vs Mac 逐像素差|真机渲染 Vision OCR|
|---|---:|---:|---:|---:|---:|---|---:|---:|
|03 `brush_irgs2`|34.2K / 4.2 MiB|5.09 / 6.01 ms|2.21 ms|7.60 ms (**132 fps**)|112.0 MiB|`nominal`|MAE `0.00000` (max `0`)|`0.0%`|
|03 `e07_v3_sh3`|35.7K / 30.5 MiB|7.20 / 7.73 ms|2.92 ms|11.27 ms (**89 fps**)|150.3 MiB|`nominal`|MAE `0.00000` (max `0`)|**`84.6%`**|
|03 `e07_v3_sh0`|36.0K / 27.4 MiB|7.14 / 7.45 ms|2.12 ms|10.36 ms (**97 fps**)|147.4 MiB|`nominal`|MAE `0.00000` (max `0`)|**`92.3%`**|
|04 `brush_irgs2`|39.6K / 4.8 MiB|6.07 / 6.13 ms|1.38 ms|7.73 ms (**129 fps**)|124.9 MiB|`nominal`|MAE `0.00000` (max `0`)|—|
|04 `e07_v3_sh3`|46.2K / 39.4 MiB|9.05 / 9.11 ms|1.56 ms|11.36 ms (**88 fps**)|159.8 MiB|`nominal`|MAE `0.00000` (max `0`)|—|
|04 `e07_v3_sh0`|46.2K / 35.2 MiB|8.97 / 9.16 ms|1.55 ms|11.52 ms (**87 fps**)|155.8 MiB|`nominal`|MAE `0.00000` (max `0`)|—|
|05 `brush_irgs2`|35.2K / 4.3 MiB|4.99 / 5.24 ms|1.14 ms|6.62 ms (**151 fps**)|124.8 MiB|`nominal`|MAE `0.00000` (max `0`)|`0.0%`|
|05 `e07_v3_sh3`|39.2K / 33.5 MiB|8.82 / 9.42 ms|3.16 ms|13.47 ms (**74 fps**)|157.6 MiB|`nominal`|MAE `0.00000` (max `0`)|**`96.2%`**|
|05 `e07_v3_sh0`|39.1K / 29.8 MiB|8.84 / 9.34 ms|3.22 ms|13.31 ms (**75 fps**)|154.0 MiB|`nominal`|MAE `0.00000` (max `0`)|**`84.6%`**|

- **真机达标结论**：三场景单文件 `IRGS v3 SH3`（`30.5–39.4 MiB`）在 iPhone 17 Pro Max 原生 `1320×2868` 下 GPU P95 仅 **`7.73–9.42 ms`（`106–129 fps`）**，叠加 16384 桶 CPU 排序后总帧时 P95 **`11.27–13.47 ms`（`74–89 fps`）**（即使在 `-Onone` Debug 下也达 `53–65 fps`），进程物理内存仅 **`150–160 MiB`**，全程热状态 `nominal`。
- **端到端零劣化核对**：将真机渲染的 9 张原生 `1920×1440` 留出视角（合计 2,488 万像素）拉回 Mac 与 `BenchRoaming` 逐像素对比，全部 **9/9 实现零差异逐比特一致（`MAE = 0.00000/255, max = 0`）**；真机渲染图经非生成式 Apple Vision OCR 在 `03/05` 达 **`84.6% / 96.2%`**（`SH3`，`05` 追平 GT 的 `96.2%`），对比 `brush_irgs2` 均为 `0.0%`，并已目视核查四格 ROI 对比图。
- **构建与回归状态**：iOS 签名 Debug（`-Onone` 与 `-O`）、iOS 无签名 Release 构建通过；`IROOM_RUN_GPU_TESTS=1` 全量 `AITest/Integration`（含 `test_splat_metal.py`）全部通过。未测连续十分钟热稳定性、未在低端旧 iPhone 上测算分块/LOD，Windows 3070 与独立留出集仍待补齐，正式训练内核保持未定。

## 2026-12-25 · E07 组合留一消融、微样本核对与单文件 `IRGS v3` 漫游基准

[方法与复跑命令](experiments.md#e07-组合留一微样本核对与单文件-irgs-v3-移植)。在 E06 基础上补齐 E07 全部 Mac 侧验证，未改产品默认路径：

- **微样本跨平台 FP32 核对（`e07_parity.py` + `MetalE03Trainer --mode parity`）**：4 面片 × 16×16 视口 × 4×4 纹理固定输入下，投影（`≤ 4.77e-7`）、前向颜色/深度/自由空间/法线（3,072 浮点 `≤ 4.77e-7`）、Stage 1/2 标量损失（`≤ 5.08e-8`）、解析梯度与单步 Adam/Sparse Tex Adam 更新（`≤ 7.45e-9`）共 **28/28 项全部通过**。同步新增 Windows 3070 可移植 PyTorch/CUDA 参考实现 [torch_e07_trainer.py](../../tools/experiments/torch_e07_trainer.py)。
- **组合留一消融（3 场景 × 3 种子 × 7 方案 = 63 次训练）**：
  - 仅去除 E03 LiDAR 深度/去漂浮/法向约束与法向扁平初始化（`e07_no_lidar`）后，三场景漂浮率暴涨 **21–44 倍**（`03`: `0.07% → 3.08%`，`04`: `0.88% → 31.75%`，`05`: `0.28% → 5.86%`），`03` OCR 从 `88.5%` 跌回 **`0.0%`**，`05` 从 `73.1%` 跌至 `26.9%`，证明 E03 几何底座在组合中不可或缺。
  - 仅去除 SH1..3（`e07_compact_sh0`，紧凑单文件 `IRGS v3 SH0`）在 `03` 达 **`92.3%` `[84.6..96.2]`**（单文件 `27.4 MiB`），但在 `05` 反光塑料袋的 seed 43 上因缺少视角相关高光建模出现单次波动（中位 `61.5%`，范围 `11.5..84.6%`），而保留 `SH3`（`30.5–33.5 MiB`）在三场景全部 9 个种子上稳健无回退。
- **单文件 `IRGS v3` 封装与 `1320×2868` Metal 漫游帧时/闪烁实测**：
  - 单文件 `IRGS v3`（32B 头 + `SH0/SH3` + `16×16 int8` 纹理，32B 对齐 + 单 SHA-256，[irgs_v3.py](../../tools/experiments/irgs_v3.py)）经 [BenchRoaming.swift](../../tools/experiments/BenchRoaming.swift) 在 Mac M3 Pro 上以 iPhone 17 Pro Max 原生 `1320×2868` 跑 60 帧平滑漫游（含同款 16384 桶 CPU 排序）：`e07_v3_sh3` GPU P95 仅 **`3.60–4.51 ms`（`222–278 fps`）**，总帧时 P95 **`4.59–5.61 ms`（`178–218 fps`）**，Metal 缓冲 `30.6–39.6 MiB`，相邻帧重投影非遮挡静态区亮度闪烁残差仅 **`0.0027–0.0031`**。
- **测试与边界**：全量 `AITest/Integration` 开启 `IROOM_RUN_GPU_TESTS=1` 运行 **59 项通过（56 ok，3 项 opt-in Brush/WebGL 跳过）**，含 [test_e07_portability.py](../../AITest/Integration/test_e07_portability.py) 的 `IRGS v3` 封装校验与 Metal FP32 核对测试；Playwright 校验 7 方案 `compare.html` 0 报错。Mac 帧时不能替代 iPhone 真机验收，Windows 3070 与独立留出集仍待补齐，正式训练内核保持未定。

## 2026-12-25 · E06 洁净室纹理面片与 4032×3024 静态图小字消融（3 场景 × 3 种子）

[方法与复跑命令](experiments.md#e06-纹理面片与-4032x3024-静态图消融)。因上游 [LiteTex-GS](https://github.com/insightlab-CG-3DV/LiteTex-GS)（无开源许可）与 [TextureSplat](https://github.com/maeyounes/TextureSplat)（非商用研究许可）均依赖 CUDA 且不可商用，本轮在 `tools/experiments/` 扩展原生 Apple Silicon Metal 可微训练器与 `RenderDepthViews.swift` 渲染器，实现洁净室 `16×16` 量化 `int8` 纹理面片（`IRGT` v1）、仅训练集联合 PyCOLMAP BA（视频帧 + 安全 4K 静帧，0 评测帧泄漏）+ 光学/LiDAR 点云融合、LiDAR 法向对齐的 KNN 自适应扁平面片初始化与 Sparse Tex Adam（58 几何 + 12 纹理 FP32 梯度检验全部通过 `atol=1e-5, rtol=1e-4`）。在 `03`、`04`、`05` 三包（含真实 `4032×3024` 静帧）× 3 种子（42/43/44）× 1500 步上于原生 `1920×1440` 留出视角评估，OCR 采用关闭语言纠错的非生成式 Apple Vision（`VisionOCR.swift`）：

|场景 / 方案|1920 PSNR|ROI PSNR|ROI 锐度|ROI 边宽 px|OCR 中位 `[范围]`|漂浮率 %|深度 / 墙面 mm|面片 / 体积|耗时 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|03 `brush_hd` (1280)|26.63|23.64|0.14|6.62|0.0% `[0.0..0.0]`|0.70|9.9 / 9.9|34K / 4.2 MiB|70|
|03 `plain_jba_eq` (普通高斯+4K)|23.10|18.57|0.33|2.77|46.2% `[38.5..53.8]`|0.07|13.1 / 12.1|86K / 10.4 MiB|145|
|03 `tex16_stills_raw` (原始位姿)|25.86|22.93|0.26|5.31|0.0% `[0.0..15.4]`|0.16|6.6 / 6.6|36K / 30.3 MiB|205|
|03 `tex16_rgbd_jba` (仅 1920)|23.14|18.81|0.27|3.56|80.8% `[30.8..88.5]`|0.05|9.8 / 9.6|35K / 30.0 MiB|295|
|03 `tex16_stills_jba` (完整 E06)|22.87|18.74|0.31|3.29|**88.5% `[76.9..92.3]`**|0.07|10.0 / 9.8|36K / 30.5 MiB|186|
|05 `brush_hd` (1280)|25.63|22.51|0.18|6.47|0.0% `[0.0..0.0]`|2.29|19.1 / 19.0|35K / 4.3 MiB|72|
|05 `plain_jba_eq` (普通高斯+4K)|20.30|16.02|0.39|2.38|46.2% `[15.4..57.7]`|0.29|17.6 / 17.5|86K / 10.5 MiB|159|
|05 `tex16_stills_raw` (原始位姿)|26.23|24.48|0.34|4.94|0.0% `[0.0..0.0]`|0.09|13.1 / 12.6|37K / 31.6 MiB|222|
|05 `tex16_rgbd_jba` (仅 1920)|20.33|16.23|0.24|4.18|11.5% `[0.0..38.5]`|0.25|14.2 / 14.5|39K / 33.2 MiB|304|
|05 `tex16_stills_jba` (完整 E06)|20.31|16.11|0.32|3.44|**73.1% `[34.6..96.2]`**|0.28|14.6 / 14.8|39K / 33.5 MiB|199|
|04 `brush_hd` (大客厅无文字)|25.85|28.29|0.22|7.83|—|62.68|73.9 / 52.8|40K / 4.8 MiB|71|
|04 `plain_jba_eq` (普通高斯+4K)|20.96|26.30|0.23|7.33|—|0.85|22.5 / 18.3|160K / 19.5 MiB|146|
|04 `tex16_stills_raw` (原始位姿)|**27.31**|**31.49**|**0.41**|7.02|—|**0.12**|20.2 / 14.8|45K / 38.4 MiB|172|
|04 `tex16_rgbd_jba` (仅 1920)|21.32|26.24|0.26|8.33|—|0.83|23.9 / 18.7|46K / 39.4 MiB|277|
|04 `tex16_stills_jba` (完整 E06)|20.69|25.66|0.28|7.73|—|0.88|23.1 / 18.1|46K / 39.4 MiB|178|

- **小字可读性与等体积对照**：在 `03` 和 `05` 两个含真实印刷文字的留出评测集上，`tex16_stills_jba` 将非生成式 OCR 字符准确率从 `brush_hd` 的 `0.0%`、未修位姿 `tex16_stills_raw` 的 `0.0%`、仅 1920 RGB-D 的 `11.5%–80.8%` 以及同底座普通高斯 `plain_jba_eq` 的 `46.2%` 提升至 **`88.5%`（`03`，范围 `76.9%–92.3%`）和 `73.1%`（`05`，范围 `34.6%–96.2%`，单帧最高 25/26 字符完全正确）**，同时漂浮率保持 `0.07%–0.28%`、ROI 边宽相对 Brush 减半（`6.62 → 3.29 px`、`6.47 → 3.44 px`）。
- **关键工程定位与大房间修复**：实验中实测确认 iPhone LiDAR 在近景半透明塑料袋上比双目 SIFT 光学三角化深约 `37–47 mm`，且未观测 texel 的 Adam TV 归一化会主动抹糊文字；通过光电点云融合 + Stage 1.5 深度放松 + 法向扁平面片 + Sparse Tex Adam 解决文字模糊，再通过 3-KNN 自适应面片尺度（`4.5–45 mm`）+ Stage 1 全景预热消除了大客厅 `04` 的白墙黑洞（`04` 上 `tex16_stills_raw` 达 `27.31 dB / 0.12% 漂浮`，对比 Brush `25.85 dB / 62.68% 漂浮`）。
- **未通过项与边界**：45 次训练全部完成（MacBook M3 Pro 单次 145–304 s，峰值进程 RSS `2.9–4.5 GiB`），57 项 `AITest/Integration`（含新增 `test_hd_texture.py` 与 Metal GPU 梯度/IRGT 回环测试）全部通过，Playwright 核查 `compare.html` 0 报错。但所有 Joint-BA 组在未对齐的原始 ARKit 留出机位上逐像素 PSNR 偏低（受 5–22 mm 评测机位刚体漂移影响）；尚未验证 LPIPS、固定标记评测机位、RTX 3070 复现或 iPhone 真机 `IRGT` 30 fps 漫游。未改产品默认路径，正式训练内核保持未定。

## 2026-12-25 · E03 LiDAR 深度与法线约束消融（4 场景 × 3 种子）

[方法与复跑命令](experiments.md#e03-lidar-深度与法线约束消融)。在 `01_cover`（E01 补缺 32 帧）及 `02`、`04`、`05`（M3 冻结 32 帧）上保留原始 ARKit 位姿，固定 640×480、SH3、1000 步、3 个种子（42/43/44）。因上游 [DN-Splatter / AGS-Mesh](https://github.com/maturk/dn-splatter)（`4fa5410a49906ae08034cbea78c2cbf953d89f35`，Apache-2.0）依赖 CUDA 无法在 Mac 原生运行，本轮在 `tools/experiments/` 实现独立 Apple Silicon Metal 可微 3DGS 训练器与同着色器 FP32 深度/空域漂浮评估器，58 项参数通过 `atol=1e-5, rtol=1e-4` 中心有限差分梯度核对。下表为各场景跨种子中位数（漂浮率指高置信度非断边区前景空域不透明度 > 15% 的像素比例，墙面残差指渲染点云到留出 LiDAR 局部平面的垂直 RMS）：

|场景 / 方案|PSNR dB|漂浮率 %|深度中位 mm|墙面残差 mm|墙面起伏 mm|法线误差 °|边缘 PSNR|10–90% 边宽 px|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|01_cover brush / rgb|17.01 / 16.04|22.20 / 19.27|21.0 / 23.6|19.1 / 22.8|2.2 / 3.9|17.7 / 23.6|12.44 / 11.48|7.42 / 5.50|
|01_cover depth_naive|16.02|11.12|19.3|19.9|3.4|19.0|11.51|5.93|
|01_cover depth_edge|16.14|4.19|21.0|21.2|3.1|17.0|11.60|5.80|
|01_cover depth_normal|16.13|5.38|19.3|20.1|2.8|17.2|11.57|5.90|
|02 brush / rgb|21.84 / 22.11|6.22 / 0.78|11.7 / 17.1|12.3 / 17.7|1.8 / 2.7|12.8 / 13.7|19.73 / 20.71|4.55 / 3.21|
|02 depth_naive|22.12|0.02|6.8|7.2|1.4|8.3|20.66|3.06|
|02 depth_edge|22.22|0.01|6.6|6.9|1.3|7.9|20.50|2.96|
|02 depth_normal|22.52|0.00|6.9|7.0|1.4|8.7|20.72|2.98|
|04 brush / rgb|27.32 / 28.07|65.99 / 58.88|86.1 / 79.7|61.6 / 60.7|2.5 / 4.0|15.1 / 20.6|20.53 / 21.61|4.54 / 4.04|
|04 depth_naive|27.92|16.76|23.3|20.6|4.2|16.9|21.48|4.21|
|04 depth_edge|28.02|0.27|15.2|11.0|3.1|13.5|21.71|4.13|
|04 depth_normal|27.88|0.44|18.5|12.8|2.8|11.5|21.60|4.22|
|05 brush / rgb|25.91 / 25.31|2.47 / 6.11|19.4 / 30.4|19.5 / 31.9|2.1 / 3.0|13.9 / 18.6|18.58 / 17.80|4.54 / 3.17|
|05 depth_naive|25.85|0.51|9.1|9.2|1.3|9.2|18.19|3.25|
|05 depth_edge|25.50|0.19|8.6|8.7|1.2|9.1|18.03|3.27|
|05 depth_normal|25.37|0.20|8.3|8.6|0.8|7.5|17.96|3.43|

- **漂浮点与墙体变形**：纯 RGB（含 `brush`）在纯色墙面（如 04）前形成大面积半透明雾状漂浮层（漂浮率 58.9%–66.0%，墙面前移 60.7–61.6 mm）。仅加朴素深度（`depth_naive`，`conf >= 1` 无断边屏蔽与去漂浮）仍残留 16.76% 漂浮且使 04 墙面起伏恶化（4.0 → 4.2 mm）。采用 `conf == 2` + 3×3 断边屏蔽 + `EdgeAwareLogL1` 光轴深度 + 自由空间去漂浮（`depth_edge`）后，12 组配对中漂浮率、测距误差、墙面残差与法线误差**全部改善**（04 漂浮率降至 0.27%、墙面残差降至 11.0 mm；02/05 墙面残差降至 6.9 / 8.7 mm、漂浮率 ≤ 0.19%）。
- **法线与边缘权衡**：叠加边缘加权法线与扁平尺度约束（`depth_normal`）进一步将 04/05 墙面起伏压至 2.8 / 0.8 mm、法线误差压至 11.5° / 7.5°，且相比同预算 `brush` 在 4 个场景上 10%–90% 边宽全部明显收窄（如 02：4.55 → 2.98 px，05：4.54 → 3.43 px）。但未通过项也需明确记录：相对内部 `rgb`，`depth_normal` 在 `01_cover`、`04`、`05` 上使 10%–90% 边宽略增 6.5%–9.8%（超出预登记 5% 门槛）；`01_cover` 因局部单视角支撑，`depth_edge` 漂浮率（4.19%）尚未降至 2% 以内。
- **边界与测试**：60 次训练全部完成（Metal 单次 18–63 s，峰值进程 RSS 485–554 MiB，4.2–6.9 万高斯），已目视核查私有渲染图、漂浮热图与深度误差图。未修改产品默认策略或指定正式训练内核，未验证 LPIPS、小字 OCR、独立物理测距、RTX 3070 或手机真机漫游。

## 2026-12-25 · E01 固定 32 张照片的空洞对照

[方法与复跑命令](experiments.md#e01-固定预算视角筛选)。01 的 298 帧中固定预留 148–150，隔离 147、151。候选 293 帧，3 个种子，300 步，640×480，训练组分别从所选帧重建点云。以下空洞指渲染不透明度低于 10% 的面积。

|01 选图方式|空洞中位|最差空洞|整图 PSNR dB|分块 SSIM|
|---|---:|---:|---:|---:|
|原时间窗口|45.40%|58.50%|7.62|0.351|
|全程均匀|7.17%|10.44%|13.71|0.646|
|优先补缺|1.46%|1.64%|16.18|0.704|
|混合取帧|3.17%|4.84%|15.06|0.699|

- 优先补缺与混合组达到本轮开发目标。优先补缺在 9 组配对中的 PSNR 和 SSIM 均高于原窗口。中间帧的可靠深度支持度从约 41% 提升至约 91%。仍有半透明区域，补齐空洞不能证明重建几何正确。
- 05 对照包原本空洞就少。原窗口、均匀、补缺、混合的最差空洞分别为 2.01%、0.41%、0.58%、0.55%，PSNR 中位为 25.06、26.10、25.50、26.08 dB。不能认定补缺对所有房间最优。
- 两包 18 次新训练，复用 6 个基准模型，共 72 帧评测。基准回读与上轮逐像素一致。保留开发脚本和本机对照页，未修改产品默认策略或采集协议。

## 2026-12-25 · M3 开发集与 M4 首轮位姿精修

[复跑步骤与统计口径](experiments.md#mac-开发实验-m3--e00--e02)。五包按采集顺序各取 3 个连续评测机位，共 149 个训练视角、15 个评测视角。官方 South Building 稀疏模型的固定内参束调整在提高迭代上限后收敛，平均重投影误差 0.497 → 0.488 px。没有复跑官方完整图片建图流程。

|开发包|训练帧|训练重投影误差 px|整图 PSNR 配对差中位及范围 dB|整图 SSIM 配对差中位|
|---|---:|---:|---:|---:|
|01|32|1.542 → 0.722|+0.163 [+0.051, +0.250]|+0.0031|
|02|32|1.108 → 0.615|+0.446 [−0.061, +0.487]|+0.0006|
|03|21|1.275 → 0.600|+0.128 [−0.024, +0.205]|+0.0063|
|04|32|1.498 → 0.876|−0.364 [−0.675, −0.310]|−0.0018|
|05|32|1.563 → 0.669|−0.018 [−0.249, +0.211]|+0.0022|

- 30 次短训练、90 帧 Metal 回读。15 组配对中 PSNR 提升 8 组，SSIM 提升 10 组。05 中央裁图 PSNR 配对差中位 +0.965 dB，不能推断小字可读性。01 中间评测帧的可靠深度点仅约 41% 在训练帧中有一致的深度支持，保留黑区计分。
- 主实验仅 02 收敛，另四包达到迭代上限。补充重跑上限 400 次后五包收敛。04 追加 3 次训练的整图 PSNR 差为 −0.096、+0.397、−0.391 dB。重跑包含重新匹配，不能把变化全部归因于迭代数。
- 46 项集成测试通过，45 组本地对照和中央放大已检查。五包仅用于开发，短训练未验证 LPIPS、文字、留出集、完整训练或手机渲染。暂不默认启用精修，未选正式内核。实验原始证据、图片和模型仅在本机私有目录。

## 2026-12-25 · Mac 回归与 iPhone 离线复测

- **代码与构建**。接续 7ba4e20。修正 Swift 单编尺寸检查，手机与 Mac 复用同一深度采样、局部纹理和覆盖格逻辑，阈值不变。Mac 44/44 集成测试、独立 Swift 运动测试、无签名 Debug 和 Release 及签名 Debug 构建通过。未改 v2 协议。写失败、容量与传输中断证据见[检查说明](capture.md#mac-故障与回放检查)。
- **M1 Mac**。前四包 988 帧深度、1082 张图片，Swift 重封后 2086 个条目逐字节相同，Studio 重新导入通过。984 对相邻帧的深度重投影，四包各自帧对残差中位数为 6.08、3.48、4.40、8.77 mm。包含遮挡，不代表绝对测距精度。长测媒体 776.33 MiB，先达到 600 帧上限。
- **M1 真机**。iPhone 17 Pro Max 第一轮用户确认白纸不继承绿色、移开恢复、旋转后目测对齐。中央绿峰值 56.9%，刷新中位 11.8 Hz。第二轮到第 20 秒只收录 1 个机位，中央未变绿。取消后本次临时关键帧目录清空，重取前一包与取消前逐字节一致。两次独立扫描，未测同一流程连续两间。无标注录屏，不能判定误绿率或像素偏移达标。
- **M2 真机**。第五包 51 帧 1920×1440 RGB-D 和 9 张 4032×3024 静态图，双路中位 100.5 Hz、最大间隔 10.57 ms，全部窗口完整。11 次静态返回中两次早于预览时间戳（约 42 ns、116.66 ms），均被拒绝。第二轮另一次因曝光偏置非有限被拒，随后自动重试成功。独立位姿重投影中位 3.16 px，零运动对照 80.35 px。未验证小字辨识。
- **M2 Mac**。前四包不使用 ARKit 位姿的 RGB-D PnP 时序检查筛出 488 对，最优偏移依次 −1、−8、+2、+1 ms。第五包 35 对，PnP 为 −4 ms，融合姿态为 +1 ms，未校准硬件。前四包中 88 张高清图有 10 张匹配不足，3 张原始双向匹配不足，7 张深度筛选后不足。仅 2 张可同时比较深度边界组与可靠组，不足以归因。最近帧误差上升的 5 张均属大运动组，保持原关联。详见私有 mac-check 报告。
- **证据范围**。第五包为离线临时家庭保存后通过局域网回读，核对设备 SHA-256 并在 Mac 封装。仅存本机私有目录。没有追加十分钟、正式家庭、生产发布或留出画质验收。

## 2026-12-24 · Mac 开发包回放（M1、M2 仍未验收）

- M1 长测 JPEG 近似回放共 69,512 格。25,538 格始终未达到像素密度，33,936 格密度够但局部细节不足。双参考漏掉的 1 格有 6 个有效方向，保留方向夹角 10.05°，穷举最大 12.06°。这是累计空间格统计，不能换算成屏幕橙色面积或遮挡误绿率。保持阈值。
- M2 [静态图重投影](capture.md#mac-静态图重投影检查)使用 03、04 的 88 张 4032×3024 原图。78 张匹配充足，其中 77 张使用实测位姿后误差下降。各图误差中位数再取中位，从零运动对照的 80.75 px 降至 5.57 px。小运动组 37/39 可测，中位 3.32 px，大运动组 41/49 可测，中位 7.89 px。
- 时间最近帧对照实际换帧 26 张，可测数从 21 降至 20。共同可测的 20 张有 15 张改善，中位 8.34 → 5.01 px，P90 为 35.62 → 10.37 px。保留原始关联，不自动替换。未独立验证内参、硬件对时或小字画质。
- Mac 集成测试 42/42 通过。本轮仅增加离线工具与测试，未改 iOS、未重新采集。私有证据见本机 mac-replay/report.md。

## 2026-12-24 · M2 时间一致性检查（未验收）

- 四包 SHA-256 与私有发布清单一致，共 988 帧 RGB-D、94 张静态图。94 张均记录与关联关键帧不同的位姿和内参数值，尚未测量标定精度。
- [只读检查](capture.md#mac-时间一致性检查)筛出 699 对相邻帧。三个可分段拟合的包（01、02、04）前后半段最优偏移分别为 0 → +1、0 → 0、−1 → 0 ms。03 每半段只有 9 对。04 套用前半段偏移后，后半段转角绝对误差中位数从 0.04559° 增至 0.04959°。不施加固定补偿，无法判定物理时钟漂移。
- Mac 集成测试 39/39 通过，含新增的合成偏移与缺测检查。本轮只做离线分析，未改采集协议，未新增真机或画质验收。

## 2026-12-24 · 高分辨率、覆盖颜色和原生 Mac 复测

- RoomPlan 启动后复制实际追踪配置，再申请推荐静态格式，保持世界坐标。短测 26 帧 RGB-D 和 4 张静态图，长测 600 帧和 84 张。两包的 RGB-D 均为 1920×1440，静态图均为 4032×3024，IMU 窗口全部完整。长测有 10 次静态校验拒绝，其中 9 次静态时间戳早于发起请求所用的预览 ARFrame 时间戳，不能据此推断硬件时差。保留严格校验，不改时间戳。
- 长测最后一次统计为第 364 秒，第 351 秒达到 600 帧上限，首末关键帧差 349.69 秒。覆盖刷新中位 11.7 Hz，采样到的内存峰值 1149 MiB，热状态正常。按用户要求结束，不计十分钟通过。
- 加强绿色可见度，区分细节不足和横移提示。单个机位未见绿色，用户确认横移能看到绿色。后续修复首视角居中时漏判左右视角的问题。长测 JPEG 回放中，单参考、双参考、穷举满足视角的格数为 3201、3327、3328。重放只近似相机亮度，非画质或遮挡真值。双参考已编译、通过 Swift 测试，未重新真机采集。
- 统一 Windows WPF 与 macOS SwiftUI 调用 StudioCore。Mac 两包均完成 100 步和原生 Metal 非空帧回读。37/37 集成测试通过。私有证据保留在本机复测报告中。下一步用固定标记、前后遮挡、横竖屏录屏测偏移和误绿率，另测重扫、取消、连续两间、容量和时钟偏差。未验收最终画质。

## 2026-12-24 · Mac 与 iPhone 交接（前一轮）

基线 4c5dee8 加工作区修复。M3 Pro / macOS 27.2.1 / Xcode 27.2，iPhone 17 Pro Max / iOS 27.2。Swift 运动窗口测试通过。拆分首页 SwiftUI 表达式后，无签名 Release 和签名 Debug 均编译通过。Debug 以 IROOM_TEST_OFFLINE=1 启动，使用进程独立临时家庭，退出前需导出。通过本地网络 devicectl 复制新导出，未验证 USB、NAS 或正式家庭同步。

|开发采集|RGB-D 与 IMU 窗口|独立静态图与 IMU 窗口|两路 IMU 中位频率 / 最大间隔|Mac Brush 基准 100 步|
|---|---|---|---|---|
|首次|298/298|0 张，未通过|100.5 Hz / 10.57 ms|训练 12 s，IRGS v2 60000 点|
|修复后短测|64/64|6/6，2016×1512|100.5 Hz / 9.95 ms|训练 13 s，IRGS v2 39800 点|

- 两包均为 1920×1440 RGB 和 256×192 sceneDepth。首包因 ARKit 位姿右下角最大偏差 1.79e-7 被严格相等检查拒绝。Studio 修复后原包均通过，600 和 138 个原始条目逐字节一致。相邻帧对重投影光轴深度绝对残差先逐对取中位数，再跨对取中位数，分别 6.08 和 3.48 mm。包含遮挡，仅反映内部一致性。
- 短测确认 RoomPlan 运行时视频格式的推荐标志为 false，实际可以拍照。改为检查返回像素与标定。静态图每边仅增加 5%，未验证小字收益。两轮路径不同，不能据此推断质量改善。
- Mac 上 IROOM_GPU_TEST=1，指定 Chromium Headless Shell，36/36 集成测试通过，包含 Metal、WebGL、PyCOLMAP、Brush 和导入负例。iRoom Studio 0.3.0 macOS 开发版已重新打包并启动。使用源码 Job 和缓存 Brush 跑首包，第二包使用打包内的 Brush。两份模型校验通过，Mac 用 iOS Metal 着色器在首、中、末训练机位各渲染 640×480，均有非空输出。无留出集，未验收画质、手机漫游或完整训练。私有报告保留在本机测试目录。
- 下一步仍为 M1。录屏核对静止、横移、遮挡、失去深度和旋转后的覆盖引导，测十分钟性能与热负载，再测重扫、取消、连续两间和写失败。M2 另采缓慢往返转动序列测时延与漂移。保持内核未定。

## 首轮交接（历史）

- 入口为 iOS/iRoom/Capture.swift、SurfaceCoverage.swift、TextureBaker.swift 和 tools/splat/prepare_from_zip.py。覆盖图在本间扫描期间驻留内存。当前采用 CPU 深度格查询与 SwiftUI Canvas 叠加。JPEG 编码、文件写入和评分仍在主线程，真机重点检查卡顿和热降频。显示阈值未校准，不能宣称重建清晰度达标。
- Windows 执行 python -m unittest discover -v -s AITest/Integration。开启 IROOM_GPU_TEST=1，使用缓存 Brush、PyCOLMAP 3.13.0、NumPy 2.0.2、Playwright 和 IROOM_BROWSER 指定的 Edge。33 项中 32 通过，Metal 仅限 Mac。合成输入的深度占位为零，仅覆盖格式和流水线。额外测试用已知深度 1.25 m 检查原始字节保留。
- 下一步先在 Mac 构建真机目标，检查 RoomPlan 开始后是否持续提供 sceneDepth 和 confidenceMap，再按采集验收表录屏、回读第一份新包。核对 6.25 cm 格、650 像素/米、约 11 度视角差和局部纹理阈值。场景格上限 18 万，满后未记录区域仍显示红色。同步重建 Studio 安装包，不能使用已有 v1 二进制做验收。

## M2 交接（历史）

[真机快速验收](capture.md#mac-与真机快速验收) 包含 Swift 采样窗口测试、设备构建、引导扫描和本地包检查。入口为 Capture.swift、ScanMotion.swift 和 tools/studio/check_capture.py。默认高清模式自动拍摄，静态照片和 IMU 不进入 Brush 对照训练。同步更新 Studio 源码及打包示例，未生成新的发布包。

Windows 上开启 GPU、PyCOLMAP 和 WebGL 的合成集成测试共 36 项，35 通过，Metal 跳过。覆盖独立照片标定、错位窗口拒绝、断采、截断、非有限数值和原始字节回读。Swift 文件通过语法解析，Info.plist 结构可读。未运行 swiftc、Xcode 或真实传感器。下一步先验证真实静态帧与深度可同时获取，再校准稳定阈值、IMU 对时和热负载。训练内核保持未定。
