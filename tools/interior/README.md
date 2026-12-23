# 室内资源

## 来源

模型、贴图和全景取自 [Poly Haven](https://polyhaven.com/license)，按 CC0 授权。原始资源页均可用 https://polyhaven.com/a/ 加下表的标识访问。

| 项目文件名 | 原始资源标识 |
| --- | --- |
| chair、dining | dining_chair_02、dining_table |
| console、coffee、lounge | modern_wooden_cabinet、modern_coffee_table_01、modern_arm_chair_01 |
| planter、vase | potted_plant_04、ceramic_vase_01 |
| oakFloor、stoneFloor、plasterWall | wood_floor、interior_tiles、painted_plaster_wall |
| 家具木纹与织物法线 | oak_veneer_01、rough_linen |
| daylight.hdr | green_point_park |

其余 20 款模型由 models.py 在 Blender 中建模。示例中的同款家具共用资源，按每件家具原有包围盒居中和缩放。文件名与方向由 server/example.py 指定。所有运行时资源均在本地，浏览器仅在进入漫游后加载 3D 资源。

## 本地重建软包和柜体

仓库内的 `textures/oak.jpg` 和 `textures/weave.jpg` 复用原版 GLB 内嵌的 Poly Haven CC0 贴图。重建以下十款时无需额外下载。沙发、床品的接触遮挡由 Cycles 烘焙到 GLB 顶点颜色，USDZ 转换只保留几何和材质。使用 Blender 4.3 在仓库根目录执行以下 PowerShell 命令。

```powershell
$env:ONLY = "sofa,bed,buffet,wardrobe,drawer,vanity,kitchen,sink,double,stove"
blender -b --factory-startup --python-exit-code 1 -P tools/interior/models.py -- "$PWD/web"
Remove-Item Env:ONLY
```

更新网格后按下方步骤同步 USDZ 和房间光照贴图。独立预览左上角的 Cycles 效果图链接随房间切换。每张图使用固定相机，移动视角时由 WebGL 实时绘制。

在仓库根目录执行 `blender -b --factory-startup --python-exit-code 1 -P tools/interior/photo.py`。脚本读取示例布局和现有 GLB，优先使用 OptiX，输出七张 1920 × 1200 的 `web/*-cycles.jpg`、七张 Web 光照贴图和七个 `web/ex*Details.glb`。客厅和两间卧室共用同一套窗帘建模逻辑。设置环境变量 `IROOM_DETAILS_ONLY=1` 可单独更新软装模型，`IROOM_DRAFT=1` 可在系统临时目录生成小尺寸预览图。装饰和拍摄机位按当前示例户型设计，修改户型时需要同步调整。

要单独导出可编辑的整屋工程，先在 PowerShell 设置 `$env:IROOM_BLEND = "$PWD/iRoom-Interiors.blend"`，再运行上述 Blender 命令。这个模式会打包贴图和七台相机，跳过烘焙和出图。完成后执行 `Remove-Item Env:IROOM_BLEND` 恢复默认行为。

## 重新生成

1. 从 Poly Haven 下载对应的 1K glTF 资源。在独立工作目录为每个标识建立同名子目录，保留纹理和二进制文件的相对路径，将主文件命名为标识加 .gltf。将 potted_plant_04 的三张 JPG 缩放至 512 像素。将橡木漫反射图与粗麻布 OpenGL 法线图缩放至 512 像素，分别保存为工作目录下的 oak.jpg 和 weave.jpg。
2. 在工作目录下执行下列命令。ROOT 为仓库绝对路径。模型脚本使用 Blender 4.3，转换脚本需要 Python、NumPy 和 usd-core。转换器只处理本脚本输出的单网格、无动画 GLB。

```sh
blender -b -t 4 -P "$ROOT/tools/interior/models.py" -- "$ROOT/web"
cd "$ROOT"
python3 tools/interior/usdz.py
python3 -m unittest AITest.Web.test_interior
```

3. 房间表面的 1K JPG 使用 diff、nor_gl、arm 后缀，放入 web。iOS/iRoom/Interior 复用前两张。1K HDR 全景在 web 和 iOS/iRoom/Interior/Daylight.skybox 各放一份。
4. Three.js 使用 [MIT 许可](../../web/three.LICENSE.txt)。更新浏览器运行库时，在仓库根目录运行以下命令，检查许可证是否变更。

```sh
deps=$(mktemp -d)
npm install --prefix "$deps" three@0.180.0 esbuild@0.28.2
NODE_PATH="$deps/node_modules" "$deps/node_modules/.bin/esbuild" tools/interior/vendor.js --bundle --format=esm --minify --outfile=web/three.js
cp "$deps/node_modules/three/LICENSE" web/three.LICENSE.txt
```

## 示例光照

Web 用 Cycles 在整屋场景中烘焙窗光、灯具及其漫反射，太阳直射和阴影由 Three.js 实时计算。桌面浮点渲染模式下，两间卫生间按当前相机位置计算平面镜反射。移动端使用环境反射。

iOS 地面遮挡使用 [Embree](https://github.com/RenderKit/embree) 分房间计算。模型假定示例房间为轴对齐矩形、有一扇窗、层高 2.8 米。需要用简化版 Web 贴图替换 Cycles 烘焙结果时，给 lightmap 命令追加 `--web-fallback`。

```sh
python3 -m pip install numpy scipy pillow trimesh embreex
python3 -m tools.interior.lightmap
python3 -m unittest AITest.Web.test_interior
```

Web 的每张 PNG 包含 3 × 2 个 128 像素方块，依次为地面、天花板、北墙、南墙、西墙和东墙。第二套 UV 将这些方块映射到 [Three.js 的 lightMap](https://github.com/mrdoob/three.js/blob/r180/src/materials/MeshStandardMaterial.js)。线性辐照度编码范围为 0 至 8。iOS 使用独立的地面透明遮挡图，不覆盖原有纹理 UV。扫描房间和编辑中的布局不使用示例贴图。

## 实时漫游和扫描房间

WebGL 2 按设备能力选择固定的渲染配置。桌面浮点路径在移动和静止时都使用 GTAO、色调映射和 FXAA。首次显示前，离屏预热当前房组的材质。服务端 JPEG 预览固定在 1080 × 768 以内，只用于兼容性预览。

每间房按面积选取最多三扇窗，按窗户的空间位置、朝向和尺寸估算天空散射光及地面反射。照片贴图和烘焙表面会减弱额外的散射光。该近似不追踪窗前遮挡物，太阳直射则使用场景阴影贴图。没有窗户记录的房间不会生成窗形反射。

桌面浮点管线在 GTAO 后复用当前帧的深度、法线和线性 HDR 颜色。标准不透明材质将粗糙度写入颜色缓冲的 alpha 通道。每帧以固定半宽半高估算一次漫反射反弹和光滑表面的反射，再根据深度和法线做双边上采样。2560 × 1440 时，间接光缓冲为 1280 × 720。主画面、GTAO 和合成保持全分辨率。没有停下后累积采样或移动时切换画质的逻辑。

屏幕外的物体由房间环境探针近似。加载或重建场景时，最多为十间房各拍摄一张六面 128 像素的 HDR 立方体贴图。每次取样按房间包围盒修正视差。包围盒中心在房间外的凹多边形、临时布局和软件渲染跳过探针采集。探针不随相机移动重新拍摄，屏幕空间光照会随当前可见内容变化。

扫描房间的墙、地面、重建家具及导入的标准材质模型使用同一套实时光照。兼有 3DGS 和房间几何的房间默认显示扫描原景，漫游栏的“网格光影”可切换到重建几何。切换仅作用于当前房间，不修改扫描数据。3DGS 自身保留采集时的明暗。

## 2560 × 1440 漫游测试

启动 `python -m tools.interior.preview` 后，在另一个 PowerShell 窗口运行以下命令。需要本机 Edge 和 Node.js。

```powershell
npm install --prefix "$env:TEMP\iroomtest" playwright-core
$env:NODE_PATH="$env:TEMP\iroomtest\node_modules"
node tools/interior/benchmark.cjs
```

脚本逐间从出生点按住 Q 转向，预热 750 毫秒后同时按 W 前进。每轮统计 8 个完整秒的 GPU 完成信号，检查 WebGL 缓冲区尺寸，并输出平均吞吐量、最低单秒完成数、提交间隔 P95 和超过 16.67 毫秒的间隔数。最低单秒低于 60 会返回非零状态。结果包含碰撞限制及可能的跨房间移动，不代表显示器实际呈现帧数，也不覆盖首次加载。

当浏览器支持 GPU 计时扩展且能读到有效数据时，`gpuP95ms` 给出首次索引绘制至该帧提交结束的 GPU 用时 P95。没有可用计时数据时显示 `null`。
