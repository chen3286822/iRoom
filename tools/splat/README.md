# RGB-D v2 研究基准

只使用全新采集。详见[实验协议](../../docs/reconstruction/experiments.md)。Brush 为对照工具，内核待定。实验在私有目录内进行。不要把完整采集包中的点云用于留出评测。下列命令仅验证导入和训练链路。

Apple Silicon 推荐 macOS 14 以上、原生 arm64 Python 3.11 和 [Brush](https://github.com/ArthurBrussee/brush)。在项目根目录执行以下命令。PyCOLMAP 已包含所用 COLMAP 接口，NAS 不需要安装。

```sh
python3.11 -m venv ~/.venvs/iroom-hd
source ~/.venvs/iroom-hd/bin/activate
python -m pip install numpy==2.0.2 pycolmap==3.13.0 pillow
python -m unittest AITest.Integration.test_refine AITest.Integration.test_splat_quality
export BRUSH="/Applications/Brush/brush_app"  # 改为本机 CLI 的实际路径
"$BRUSH" --help
export RUN="$HOME/iRoom-rgbd"
mkdir -p "$RUN"
```

换终端后重新激活环境并设置变量。目录包含室内照片，放在私人磁盘，勿提交 Git。保留原包、两份数据集和训练输出需要数 GB 空间。

## 新扫描离线对比

如果已经有新扫描 ZIP，复制到 `$RUN/frames.zip` 并跳过下载。以下配对步骤针对 macOS 默认 zsh。通过现有可信局域网连接服务器。配对码不要写入文档或提交。

```sh
export NAS="http://192.168.1.10:8765"  # 改为实际地址
read -s 'CODE?配对码 '
python -c 'from tools.splat.worker import Client; import sys; print([(r["name"],r["id"]) for r in Client(*sys.argv[1:]).state()["rooms"]])' "$NAS" "$CODE"
export ROOM="填入上面列出的新房间 ID"
python -m tools.splat.worker --url "$NAS" --code "$CODE" --room-id "$ROOM" \
  --download-frames "$RUN/frames.zip"
```

下面命令只在本地输出。每次实验使用新目录，避免把旧图像与新位姿混在一起。

```sh
python -m tools.splat.prepare_from_zip "$RUN/frames.zip" "$RUN/raw"
python -m tools.splat.refine "$RUN/raw" "$RUN/refined"
cat "$RUN/refined/refinement.json"
for group in raw refined; do
  mkdir -p "$RUN/$group-out"
  "$BRUSH" "$RUN/$group" --total-steps 15000 --export-every 15000 \
    --export-path "$RUN/$group-out" --export-name final.ply
done
```

先在 Brush 中用相同位置、朝向、视场角检查电饭煲面板、吊柜接缝、锅沿和玻璃轮廓。记录 Brush 版本、训练分辨率、球谐阶数、步数、点数和耗时。确保 Brush 实际加载了各目录的 transforms.json。若使用 GUI，分别选两个目录。保持其他参数不变，再用 30000 步对比。不要用不同视角截图判断导出损失。

精修从 ARKit 的相机到世界矩阵出发，翻转相机 Y/Z 轴后输入 COLMAP。逐帧固定针孔内参，CPU 顺序匹配、已知位姿三角化、鲁棒全局束调整，再用相机朝向和中心恢复原坐标及米制尺度。原始点云保留在房间坐标中。只有副本的 transforms.json 更新，采集文件 capture.json 仍是原始记录。

默认模式下，若任一帧三角化观测少于 12、平均重投影误差增大或超过 3 px、任一位姿移动超过 15 cm 或旋转超过 6°，本次精修停止。检查模糊帧、遮挡、时序和相邻视角重叠。可以直接用 raw 继续训练。报告反映匹配点误差，无法单独证明新视角画质改善。

### 局部缺少纹理时保留 ARKit 参考帧

若部分画面缺少观测，可在独立目录尝试以下命令。默认精修和自动训练仍采用原来的严格检查。

```sh
python -m tools.splat.refine "$RUN/raw" "$RUN/anchored" --anchored
cat "$RUN/anchored/refinement.json"
```

此模式匹配最多 22 帧的连续邻域，把观测少于 30 的帧、首尾帧和每隔 12 帧的参考帧固定在原始位姿，其他帧参与优化。至少需要两帧可调整。报告中 `fixed_frames` 列出所有固定帧，`weak_frames` 列出观测少于 12 的帧。仍检查误差、15 cm 位移和 6° 旋转上限。若 `termination` 为 `NO_CONVERGENCE`，求解器在停止前未达到收敛条件。即使通过数值检查，也应与 raw 同机位对比后再决定是否采用。

## 比较同一 PLY 的两种导出

```sh
PLY="$RUN/refined-out/final.ply"
python -m tools.splat.ply_to_splat "$PLY" "$RUN/v1.splat" --format irgs
python -m tools.splat.ply_to_splat "$PLY" "$RUN/v2.splat" --format irgs2
```

确认要替换该房间当前实景后再运行下一条。保留旧 PLY 以便恢复。要恢复旧模型，使用原 PLY 和原转换参数重新上传。这里只替换房间关联，不会重训。

```sh
python -m tools.splat.worker --url "$NAS" --code "$CODE" --room-id "$ROOM" \
  --upload-ply "$PLY" --format irgs2 --max-splats 0
```

- 默认 irgs 为 v1，32 字节头和每点 32 字节，固定 RGB。irgs2 沿用头部，版本为 2，每点 128 字节，前 32 字节与 v1 相同，后 96 字节按基函数顺序存 16 组小端半精度 RGB。标准二进制 PLY 的 f_rest 按通道排列，支持 SH1、SH2、SH3，低阶补零。只有 SH0 时改用 v1 或重新训练导出高阶系数。
- Metal 与 WebGL2 按相机指向高斯中心的世界方向计算颜色。旧版 .splat 仍可读取。iOS 使用屏幕原生倍率，Web 上限 2 倍且最长边 2880 像素。观察帧率、内存和发热。高阶系数可以表达随视角变化的颜色，无法恢复缺失几何或保证真实玻璃折射。
- 默认不按总数裁剪。v1 过滤 alpha 小于 0.008 的点，v2 过滤低于 1/255 的点。服务端模型上限 256 MiB，v2 最多 2097151 点。超限可设 `--max-splats 1500000` 或改回 v1。裁剪会优先保留不透明且尺寸较小的点，可能影响透明区域。

## 新扫描与自动训练

开扫前选高清或标准，再点“开始扫描”。高清使用 ARKit 视频原尺寸，JPEG 0.95，最多 600 帧，移动约 6 cm 或转动约 5.7° 即可采样。清晰度阈值按最近 15 次候选值调整。标准模式最长边 1440、JPEG 0.85、200 帧、14 cm 或约 11.5°。每间 JPEG 累计上限 1000 MiB，ZIP 逐张写入。高清可能增加发热和耗时。缓慢横移，从上、中、下三种高度覆盖，玻璃附近把有纹理的边框一起拍入。

下列命令只处理指定且尚未关联实景的房间。更新 ROOM 为新房间 ID。自动上传成功后，原始包、数据集、精修报告和 PLY 仍保存在 runs 下。省略 --keep-runs 时工作目录是临时的。省略 --refine-poses 时沿用原始位姿。

```sh
python -m tools.splat.worker --url "$NAS" --code "$CODE" --room-id "$ROOM" \
  --brush "$BRUSH" --steps 30000 --poll 0 --refine-poses --format irgs2 \
  --keep-runs "$RUN/runs"
unset CODE
```

### 仍需验证

在 LiDAR iPhone 上重新进行高清长扫描，检查 NAS 代理对大包的上传与下载、RoomPlan 户型叠合和连续换房。记录采集时的峰值内存、持续帧率和发热情况。使用未参与训练的照片检查新视角细节。

### 发布校验

worker 下载要求服务端提供 Content-Length 和 X-Content-SHA256。旧版 NAS 请先升级。手动上传必须指定 --room-id，既有模型会在验证通过后被替换。自动训练只处理尚无模型的房间。
训练开始或手动上传时记录 revision、采集包和旧模型 ID。转换后检查 IRGS 头、点数和长度，上传前和回读校验后各复查一次。即使是其他房间导致的 revision 变化也会停止本次发布。若已上传，未关联的媒体会留在服务端。先查看当前关联，再决定是否重新发布。未指定 --keep-runs 时，发布失败的 PLY 保存在日志指示的临时目录，请及时移出并妥善保管。
