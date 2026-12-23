# iRoom 高清重建与 Mac 迁移

本次改动基于 main 的 `143029e`。目标是分开验证采集与位姿、Brush 训练、iRoom 显示三个环节。原始厨房没有随代码提供。优先用同一份旧采集包做对照，再决定是否重扫。

## 换 Mac

1. 如果改动已合入仓库，拉取对应提交即可。若只拿到离线补丁，在干净的仓库根目录运行下面三条命令。已包含改动的版本不要再打补丁。

   ```sh
   git switch -c kitchen-hd 143029e
   git apply --check ~/Downloads/iRoom-HD.patch
   git apply ~/Downloads/iRoom-HD.patch
   ```
2. 拷贝旧 Mac 的原始 frames.zip、Brush 导出 PLY、训练参数和保留的运行目录。若服务也迁移，请停服后备份完整数据目录，保留媒体与状态文件的对应关系。代码补丁不包含家庭数据、配对码或 Brush。若 NAS 不变，直接连原 NAS。
3. 先更新服务端和 Web，再用 Xcode 打开 `iOS/iRoom.xcodeproj`，选择自己的签名团队并部署到真机。新的 ZIP 上限为 1024 MiB，反向代理也需能接收对应大小。旧客户端会误读 v2，全部更新前使用 v1。
4. Apple Silicon 推荐 macOS 14 以上、原生 arm64 Python 3.11 和 [Brush](https://github.com/ArthurBrussee/brush)。在项目根目录执行以下命令。PyCOLMAP 已包含所用 COLMAP 接口，NAS 不需要安装。

```sh
python3.11 -m venv ~/.venvs/iroom-hd
source ~/.venvs/iroom-hd/bin/activate
python -m pip install numpy==2.0.2 pycolmap==3.13.0 pillow
python -m unittest AITest.Integration.test_refine AITest.Integration.test_splat_quality
export BRUSH="/Applications/Brush/brush_app"  # 改为本机 CLI 的实际路径
"$BRUSH" --help
export RUN="$HOME/iRoom-kitchen"
mkdir -p "$RUN"
```

换终端后重新激活环境并设置变量。目录包含室内照片，放在私人磁盘，勿提交 Git。保留原包、两份数据集和训练输出需要数 GB 空间。

## 已有厨房，先离线对比

如果已经有原始 ZIP，复制到 `$RUN/frames.zip` 并跳过下载。以下配对步骤针对 macOS 默认 zsh。通过现有可信局域网连接服务器。配对码不要写入文档或提交。

```sh
export NAS="http://192.168.1.10:8765"  # 改为实际地址
read -s 'CODE?配对码 '
python -c 'from tools.splat.worker import Client; import sys; print([(r["name"],r["id"]) for r in Client(*sys.argv[1:]).state()["rooms"]])' "$NAS" "$CODE"
export ROOM="填入上面列出的厨房 ID"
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

精修从 ARKit 的相机到世界矩阵出发，翻转相机 Y/Z 轴后输入 COLMAP。逐帧固定针孔内参，CPU 顺序匹配、已知位姿三角化、鲁棒全局束调整，再用相机朝向和中心恢复原坐标及米制尺度。原始点云保留在房间坐标中。只有副本的 transforms.json 更新，兼容文件 frames.json 仍是原始记录。

若任一帧三角化观测少于 12、平均重投影误差增大或超过 3 px、任一位姿移动超过 15 cm 或旋转超过 6°，本次精修停止。检查模糊帧、遮挡、时序和相邻视角重叠。可以直接用 raw 继续训练。报告反映匹配点误差，无法单独证明新视角画质改善。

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

## 验证记录与待办

- Windows 上已用 8 帧双平面合成场景验证 PyCOLMAP 3.13.0。人为加入约 2 mm 上下偏移，平均重投影误差约 0.495 → 0.001 px。真实厨房尚未验证。
- 已测试 SH 系数排列、旧格式、服务端校验和 Chromium 内核 WebGL2 像素输出。WebGL 测试需安装 playwright 并提供 Chromium，可用环境变量 IROOM_BROWSER 指向浏览器可执行文件。
- 换 Mac 后运行 `python -m unittest discover -s AITest/Web`，用 Xcode 真机检查 Metal 着色器编译、高清长扫描、ZIP 上传与解压、户型叠合、v1/v2 对照、峰值内存和帧率。实际 Brush CLI 版本和训练效果尚需在 Mac 上确认。
