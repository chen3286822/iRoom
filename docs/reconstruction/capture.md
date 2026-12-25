# RGB-D 采集协议与验收

## v2 唯一输入

.iroomscan 使用八字节签名（六字符 IRSCAN、版本字节 02 和换行），随后为小端 UInt64 ZIP 长度、32 字节 SHA-256、ZIP 原文，最大 1 GiB。NAS 直接存 ZIP。拒绝历史签名和旧清单。首项 capture.json，UTF-8 JSON，根字段 version 为 2，frames 为 1 到 600 条严格按时间递增的记录。可选 points3d.ply 仅用于基准初始化。训练所需 transforms.json 在私有数据集内派生。

每帧 photo 取 frame_0000 起的连续编号，对应 images/frame_0000.jpg 和 depth/frame_0000.bin。width、height 是保存的 JPEG 像素宽高。pose 为相机到世界的列主序 4×4，单位米，右、上、向后为正。intrinsics 为 JPEG 像素标定的列主序 3×3。timestamp 是 ARFrame 系统运行秒，exposure 是曝光秒，bias 为曝光偏置 EV，sharpness 为缩略图拉普拉斯方差。depthSource 记录 sceneDepth 或 smoothedSceneDepth。禁止把平滑深度标为原始观测。

depthWidth × depthHeight 个小端 Float32 米制光轴深度，紧接相同数量的 UInt8 置信度，按原图方向、从上到下行优先，无行填充。置信度 0、1、2 分别为低、中、高。非有限或非正深度无效。Studio 仅对位姿右下角与 1 的绝对误差允许 1e-6，底行前三项仍须为零。只在派生训练矩阵中将右下角置为 1，原始清单不变。深度内参按宽高比分别缩放 JPEG 内参。反投影使用像素中心、翻转 y 和 z。消费端按可靠性过滤，无同步深度和置信度时不提交该帧。缩放与显示方向变换独立。静态照片与 IMU 按下列规则记录。传感器硬件延迟和卷帘读出时间仍待实测。

## 静态照片与运动同步

- 高清模式请求 [Apple 推荐配置](https://developer.apple.com/documentation/arkit/arconfiguration/recommendedvideoformatforhighresolutionframecapturing)，RoomPlan 运行后检查实际 videoFormat。高清模式在 RoomPlan 启动后若格式被替换，复制实际追踪配置并重试推荐格式一次，四秒内未恢复有效追踪和深度则回退。推荐标志为假时仍可尝试拍照，以返回尺寸、标定与质量检查决定是否接收。画面稳定约 180 ms，位移小于 1.8 cm 且转角约 1.4° 内时，用 [ARSession.captureHighResolutionFrame](https://developer.apple.com/documentation/arkit/arsession/capturehighresolutionframe(completion:)) 自动请求。单次只允许一个请求，相邻尝试至少间隔 1.2 秒。每个关键帧至多触发一张。清晰度门槛及移动阈值为初值。标准模式仅保存 RGB-D 和 IMU。
- 可选 frames[i].still 对应 stills/frame_NNNN.jpg，编号只关联触发记录。静态照片的 timestamp、pose、intrinsics、width、height、exposure、bias、sharpness、imu 全部独立。只接收实际像素总数大于视频帧且标定尺寸匹配的照片。静态照片没有深度关联，不能直接套用触发帧的 LiDAR 或姿态。不能假定静态照片的时间在下一张 RGB-D 之前。静态照片上限 400 MiB，RGB-D 加静态图共用 1000 MiB 预算，另留传感器及归档空间。
- 以 [ARFrame.timestamp](https://developer.apple.com/documentation/arkit/arframe/timestamp) 和 [CMLogItem.timestamp](https://developer.apple.com/documentation/coremotion/cmlogitem/timestamp) 的秒值直接匹配，不使用回调到达时间或墙钟。假设两路在设备运行期间使用一致的单调时间基准。未估计硬件时延、镜头与设备轴变换、滚动读出方向和行时间。同步标记代表采样覆盖情况，不能作为硬件对时精度证明。
- 根字段 motion 为 {"gyro": N, "accel": M}。各请求 100 Hz，保留原始测量时间戳，按设备轴记录旋转速率 rad/s 与含重力加速度 g。每通道最多 300000 条。数量为零时省略对应文件。imu/gyro.bin 与 imu/accel.bin 分别按小端 <dfff 重复存放时间戳 Float64 和 xyz 三个 Float32，每样本 20 字节。每间房重新开始，传感器缺失不阻塞扫描。
- 每个 RGB-D 和静态图的 imu 各自包含 gyro、accel 两个零基半开区间 [start, end)。取 t 左右各 exposure + 20 ms，含两端外侧最近样本。曝光相位未知，不假设 t 恰好是曝光中心。缺任一端、曝光非正或区间内相邻样本差超过 40 ms 时，相关通道使用空数组。对齐要求两通道均非空。Studio 根据原始数据重新计算并比对。结束时最多等待静态任务 2 秒，再收集 180 ms 尾部。取消、重扫和切换房间必须隔离旧请求。
- 静态 JPG、IMU 和完整清单留在新数据集，当前 Brush 对照训练只用 RGB-D 的 RGB 图。两类补充数据留给 E01、E04 和 E05。服务端存储完整 ZIP，已有外观估计只消费 RGB-D，不会把静态照片当成同帧深度输入。

## Mac 时间一致性检查

在仓库根目录用已安装 NumPy 和采集校验依赖的环境运行 `python -m tools.studio.check_timing "$SCAN"`，可传多个 v2 包，输出顺序与输入相同。原包只读。比较相邻 RGB-D 位姿转角与陀螺仪积分转角，正偏移表示取更晚的陀螺仪数据。帧间隔不超过 0.5 秒、转角至少 2°，在 ±80 ms 搜索范围内要求完整采样、间隙不超过 40 ms。步长 1 ms，前半段拟合，后半段与零偏移比较。每段至少 12 对，边界解或平坦曲线不采信。

ARKit 位姿融合了惯性信息，转角大小也无法验证旋转轴。此检查不能独立校准硬件时差、漂移、静态曝光或逐行读出。静态图相对关联关键帧的时间差包含等候稳定的时间，不能当作拍照延迟。预览帧时间戳也不能替代 API 调用时刻。

## Mac 静态图重投影检查

在安装 NumPy、Pillow、pycolmap 3.13.0 和采集校验依赖的环境运行 `python -m tools.studio.check_stills "$SCAN"`。按包和含静态图的关键帧顺序输出。可选 `--nearest` 只切换到时间戳最近的 RGB-D 参考帧，保留原静态图及其标定。须在两组都有足够匹配的共同样本上比较，另报各组可测数量。此操作只限开发包，不得跨留出边界。两图等比缩到宽 1200 做 CPU SIFT 双向匹配，双向距离比均低于 0.75。仅使用 RGB-D 上置信度 2、深度 0.25–6.5 米、3×3 邻域极差不超过 3 cm 或深度 3% 中较大值的点。投影到静态相机后去掉相机背后的点，不按误差剔除匹配。

每对至少 12 个有效匹配才输出静态原图像素误差中位数。两组均使用各自内参，`pose_px` 使用实测相对位姿，`stationary_px` 假设相机未移动。平移至少 2 cm 或转角至少 2° 记为 large。跨图像对汇总时按分辨率分组，每对等权。误差包含匹配、深度、运动、遮挡、内参与位姿等影响。弱纹理区域可能没有匹配，不能据此验收静态内参精度或小字画质。

## Mac 与真机快速验收

从仓库根目录运行以下命令。分别检查覆盖格、异步运动样本和真机路径构建。签名安装仍在 Xcode 中完成。

```sh
swiftc iOS/iRoom/CoverageGrid.swift AITest/Integration/CheckCoverage.swift -o "$TMPDIR/iroom-grid" && "$TMPDIR/iroom-grid"
swiftc iOS/iRoom/ScanMotion.swift AITest/Integration/CheckMotion.swift -o "$TMPDIR/iroom-motion-check" && "$TMPDIR/iroom-motion-check"
xcodebuild -project iOS/iRoom.xcodeproj -scheme iRoom -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build
```

1. 在有纹理的面板前打开高清扫描，停稳 2 秒，横向移动 20–30 cm，再停稳。做 5 次。观察静态计数、分辨率、IMU 状态和覆盖颜色。原地长时间保持不应反复存同机位。移动途中短时失败应允许后续重试。
2. 拍照中点结束、重扫、取消以及连续扫描两间。检查静态文件没有跨房间串入，临时文件不会随取消保留。若当前格式不支持高清，记录实际机型、系统、状态文案和 RGB-D 是否继续。
3. 在命名页检查静态和 RGB-D 各自的同步数量。用 Finder 文件共享导出 .iroomscan。在安装了 Pillow 的 Python 环境运行下方只读检查。临时展开需要足够空间，结束后清理，不发送数据。

```sh
python3 -m tools.studio.check_capture "/path/to/new.iroomscan"
```

4. 看 stills.count、resolutions、synced 和两路 median_hz、max_gap_ms。missing_indices 按各类图像自己的顺序从零计数。初测目标为五次停稳至少三张静态照片，分辨率高于预览，两个通道中位采样率在 80–120 Hz，除起止边界外完整窗口比例至少 95%。零张、缺样或明显偏差必须记录。结构校验通过不能代替这些判断。
5. 单独录一段缓慢左右转动、停顿、再反向的测试序列。后续对比视觉姿态增量与陀螺仪积分，检查时钟偏移与漂移。未经验证不要宣称已完成卷帘校正。

## 覆盖引导

预览使用当前可见深度回查房间坐标中的表面格，屏幕方向和裁切使用 ARFrame.displayTransform。每格只累计成功落盘的不同视角。保留两个相隔较远的参考方向，约 11° 视差才变绿，避免中间首帧漏掉左右两侧的组合。原地停稳不会增加视差。约一米处建议横移 25–35 cm。红缺照片，橙建议靠近或稳住，黄需横移，绿代表采集条件达标，灰为不可靠。纯色墙可能保守地维持橙色，不得伪造完成率。当前画面外和从未发现的区域不能从可见像素推算。初始阈值见 SurfaceCoverage.swift，必须用实测校准。

## Mac 故障与回放检查

运行 `python -m unittest -v AITest.Integration.test_capture_io AITest.Integration.test_coverage`。Mac 直接编译设备端 Swift 文件。用不可替换的非空目录模拟 JPEG 写失败，确认同次深度回滚。用缺失输入模拟 ZIP 中途失败，验证无半包、既有输出不变。另测导入中断、磁盘写失败、400/1000 MiB 边界、曝光和时间戳、降采样、单机位、低置信度、无效深度、前景及新房间。仍须单独验证真机传感器、真实掉电和屏幕叠加。

回放时只读 v2 开发包，保留原始清单和图像，逐帧核对标定、IMU 区间及 JPEG 解码。按相邻位姿把置信度至少 1 的有效深度投射至下一帧，报告每对深度绝对差中位数。JPEG 灰度只能近似实时亮度。时序交叉检查使用双向 SIFT 匹配，按静态图检查的可靠深度规则反投影，以后帧内参和 4 px RANSAC 阈值估计 PnP，相机位姿不参与拟合。内点至少 12 个且占一半以上，再按时间一致性检查筛选。不能凭这些结果确认读出或时钟已校准。

## 测试步骤

- Windows 或 Mac 运行 python -m unittest discover -s AITest/Integration，确认 v2 正例、旧签名、坏深度、丢帧和路径校验。用新构建的 Studio 导入，逐帧对比深度边缘、原图和三维重投影。不能只测合成样本。
- Mac 运行 xcodebuild -project iOS/iRoom.xcodeproj -scheme iRoom -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build。模拟器跳过了真机采集路径。使用支持 RoomPlan 的 LiDAR iPhone 记录机型、系统、方向和光线。
- 在标尺、细字面板、白墙、镜子、前后遮挡物前测试。固定不动 10 秒不变绿，远处小字不能变绿，靠近稳住再横移可变绿。转身返回保留进度，前景不能继承背景绿色。重扫和下一间清空。遮挡相机、追踪中断、无深度和容量耗尽时不再累加。
- 录屏核对红橙黄绿和文字引导，横竖屏及裁切后颜色跟随表面。初拟静止边缘偏移中位数小于画面短边 2%，遮挡误绿率低于 5%，持续扫描 10 分钟无崩溃或相机卡死。记录覆盖刷新率、帧延迟、峰值内存、温度和掉帧。用独立参考图核对绿色区域纹理，按场景报告误绿、漏绿及样本量。
- 保存、取消、连续两间、重扫、导出、USB 导入、NAS 下载分别检查。验证每对文件严格同帧、字节长度正确、清单无孤儿、原始数据未被精修覆盖。掉电或写失败不能留下被识别为成功的半包。
