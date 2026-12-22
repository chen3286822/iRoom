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

仓库内的 `textures/oak.jpg` 和 `textures/weave.jpg` 复用原版 GLB 内嵌的 Poly Haven CC0 贴图。仅重建以下四款时无需额外下载。沙发、床品的接触遮挡由 Cycles 烘焙到 GLB 顶点颜色，USDZ 转换只保留几何和材质。使用 Blender 4.3 在仓库根目录执行以下 PowerShell 命令。

```powershell
$env:ONLY = "sofa,bed,buffet,wardrobe"
blender -b --factory-startup --python-exit-code 1 -P tools/interior/models.py -- "$PWD/web"
Remove-Item Env:ONLY
```

更新网格后按下方步骤同步 USDZ 和房间光照贴图。独立预览的「客厅离线效果图」使用固定相机、示例家具和独立的布光与装饰。执行 `blender -b --factory-startup --python-exit-code 1 -P tools/interior/photo.py` 重建 1920 × 1200 的 `web/living-cycles.jpg`。脚本优先使用 OptiX，仅修改当前后台进程的渲染偏好。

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

使用 [Embree](https://github.com/RenderKit/embree) 的 Python 绑定在 CPU 上离线追踪遮挡射线。每个房间的窗和顶灯都按面光源采样，计算首轮漫反射时考虑家具遮挡。模型假定示例房间为轴对齐矩形、有一扇窗、层高 2.8 米。门洞相邻房间未参与光照计算。更换家具网格、布局或窗户尺寸后，在仓库根目录重新生成贴图。

```sh
python3 -m pip install numpy scipy pillow trimesh embreex
python3 -m tools.interior.lightmap
python3 -m unittest AITest.Web.test_interior
```

Web 的每张 PNG 包含 3 × 2 个 128 像素方块，依次为地面、天花板、北墙、南墙、西墙和东墙。第二套 UV 将这些方块映射到 [Three.js 的 lightMap](https://github.com/mrdoob/three.js/blob/r180/src/materials/MeshStandardMaterial.js)。线性辐照度编码范围为 0 至 8。iOS 使用独立的地面透明遮挡图，不覆盖原有纹理 UV。扫描房间和编辑中的布局不使用示例贴图。
