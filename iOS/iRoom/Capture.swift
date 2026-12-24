import SwiftUI
import AVFoundation
import CoreImage
#if !targetEnvironment(simulator)
import RoomPlan
import ARKit
import simd
#endif

struct CloudPoint {
    var x: Float
    var y: Float
    var z: Float
    var r: UInt8
    var g: UInt8
    var b: UInt8
}

struct StillRecord {
    let file: URL
    let timestamp: Double
    let exposure: Double
    let bias: Double
    let sharpness: Double
    let pose: [Double]
    let intrinsics: [Double]
    let width: Int
    let height: Int
}

struct KeyframeRecord {
    var still: StillRecord? = nil
    var file: URL
    var depthFile: URL
    var depthWidth: Int
    var depthHeight: Int
    var depthSource: String
    var timestamp: Double
    var exposure: Double
    var bias: Double
    var sharpness: Double
    var pose: [Double]
    var intrinsics: [Double]
    var width: Double
    var height: Double
}

struct ScannedRoom {
    var room: Room
    var usdz: URL
    var raw: URL
    var structure: URL?
    var motion = ScanMotion()
    var keyframes: [KeyframeRecord] = []
    var points: [CloudPoint] = []
}

struct ScanView: View {
    let onComplete: ([ScannedRoom]) -> Void

    var body: some View {
        #if targetEnvironment(simulator)
        CaptureScreen(title: "扫描房间", supported: false) { EmptyView() }
        #else
        CaptureScreen(title: "扫描房间", supported: RoomCaptureSession.isSupported) {
            RoomScanner(onComplete: onComplete)
        }
        #endif
    }
}

@MainActor
final class CaptureCancellation: ObservableObject {
    var action: (() -> Void)?
}

struct CaptureScreen<Content: View>: View {
    let title: String
    let supported: Bool
    @ViewBuilder let content: () -> Content
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var scene
    @State private var authorized: Bool?
    @StateObject private var cancellation = CaptureCancellation()

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(title).font(.title3.bold())
                Spacer()
                Button("取消") {
                    cancellation.action?()
                    dismiss()
                }.buttonStyle(.bordered)
            }
            .padding(.horizontal).padding(.vertical, 8)
            Group {
                if !supported || UIDevice.current.userInterfaceIdiom != .phone {
                    ContentUnavailableView("当前设备不支持", systemImage: "iphone.slash",
                        description: Text("请在支持此功能、配备激光雷达的 iPhone Pro 真机上使用。"))
                } else if authorized == true {
                    content().environmentObject(cancellation)
                } else if authorized == false {
                    ContentUnavailableView("无法使用相机", systemImage: "camera.fill",
                        description: Text("请在「设置 → 隐私与安全性 → 相机」中允许 iRoom 访问相机。"))
                } else {
                    ProgressView("正在检查相机权限…")
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .background(Color(red: 0.02, green: 0.15, blue: 0.16).ignoresSafeArea())
        .preferredColorScheme(.dark)
        .tint(.mint)
        .interactiveDismissDisabled()
        .task(id: scene) {
            guard supported, UIDevice.current.userInterfaceIdiom == .phone, scene == .active else { return }
            authorized = await AVCaptureDevice.requestAccess(for: .video)
        }
    }
}

#if !targetEnvironment(simulator)
private extension CapturedRoom.Object {
    var label: (name: String, movable: Bool) {
        switch category {
        case .storage: return (attribute(of: StorageType.self) == .shelf ? "置物架" : "收纳柜", true)
        case .bed: return ("床", true)
        case .table:
            switch attribute(of: TableType.self) {
            case .dining: return ("餐桌", true)
            case .coffee: return ("茶几", true)
            default: return ("桌子", true)
            }
        case .sofa: return ("沙发", true)
        case .chair: return ("椅子", true)
        case .television: return ("电视", true)
        case .refrigerator: return ("冰箱", true)
        case .washerDryer: return ("洗衣机或烘干机", false)
        case .stove: return ("灶台", false)
        case .sink: return ("水槽", false)
        case .toilet: return ("马桶", false)
        case .bathtub: return ("浴缸", false)
        case .oven: return ("烤箱", false)
        case .dishwasher: return ("洗碗机", false)
        case .fireplace: return ("壁炉", false)
        case .stairs: return ("楼梯", false)
        @unknown default: return ("未分类家具", false)
        }
    }
}

private struct ScanIssue: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

private extension CapturedRoom {
    func boundary() throws -> [Point] {
        guard floors.count == 1, let floor = floors.first, !walls.isEmpty else {
            throw ScanIssue(message: "需要一块连续地板和清晰的墙面。请一次只扫一间，沿墙根和转角补扫。")
        }
        // 角点是地板平面的局部坐标；完整变换到世界空间后才能投影到 XZ。
        var points: [Point] = []
        for corner in floor.polygonCorners {
            let world = floor.transform * SIMD4<Float>(corner, 1)
            let p = Point(x: Double(world.x), z: Double(world.z))
            if p != points.last { points.append(p) }
        }
        if points.count > 1, points.first == points.last { points.removeLast() }
        let twiceArea = points.indices.reduce(0.0) { sum, index in
            let a = points[index], b = points[(index + 1) % points.count]
            return sum + (a.x * b.z - b.x * a.z)
        }
        guard points.count >= 3, twiceArea.isFinite, abs(twiceArea) > 0.01 else {
            throw ScanIssue(message: "地板轮廓不完整，请对准墙根、门口和所有转角重新扫描。")
        }
        return points
    }

    func sceneRoom(name: String, group: String) throws -> Room {
        func pose(_ matrix: simd_float4x4) -> Pose {
            let center = matrix.columns.3, axis = matrix.columns.0
            return Pose(x: Double(center.x), y: Double(center.y), z: Double(center.z),
                        yaw: atan2(-Double(axis.z), Double(axis.x)))
        }
        func size(_ d: SIMD3<Float>) -> Size3 {
            Size3(width: Double(d.x), height: Double(d.y), depth: Double(d.z))
        }
        // 同一扇门可能同时出现在两个房间，场景节点 ID 在全屋范围内必须唯一。
        func nodeID(_ id: UUID) -> String { identifier.uuidString + "_" + id.uuidString }
        func surfaces(_ list: [CapturedRoom.Surface], _ kind: String) -> [SurfaceNode] {
            list.map { SurfaceNode(id: nodeID($0.identifier), kind: kind,
                                   size: size($0.dimensions), pose: pose($0.transform)) }
        }
        let elements = surfaces(walls, "wall") + surfaces(doors, "door")
            + surfaces(windows, "window") + surfaces(openings, "opening")
        let furniture = objects.map { object in
            Furniture(id: nodeID(object.identifier), name: object.label.name,
                      category: String(describing: object.category), size: size(object.dimensions),
                      pose: pose(object.transform), movable: object.label.movable)
        }
        return Room(id: identifier.uuidString, name: name, group: group,
                    polygon: try boundary(), surfaces: elements, furniture: furniture)
    }
}

private typealias SurfaceNode = Surface

private struct RoomRecord {
    let capture: CapturedRoom
    let name: String
    let motion: ScanMotion
    let keyframes: [KeyframeRecord]
    let points: [CloudPoint]

    static func export(_ records: [RoomRecord], to folder: URL) async throws -> [ScannedRoom] {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let group = folder.lastPathComponent
        var structureURL: URL?
        if records.count > 1 {
            let builder = StructureBuilder(options: [.beautifyObjects])
            let structure = try await builder.capturedStructure(from: records.map(\.capture))
            try Task.checkCancellation()
            let url = folder.appendingPathComponent("structure.usdz")
            try structure.export(to: url, exportOptions: .mesh)
            structureURL = url
        }
        return try records.map { record in
            try Task.checkCancellation()
            let captured = record.capture
            let room = try captured.sceneRoom(name: record.name, group: group)
            let raw = folder.appendingPathComponent(room.id + ".json")
            let usdz = folder.appendingPathComponent(room.id + ".usdz")
            try JSONEncoder().encode(captured).write(to: raw, options: .atomic)
            try captured.export(to: usdz, exportOptions: .mesh)
            return ScannedRoom(room: room, usdz: usdz, raw: raw, structure: structureURL,
                               motion: record.motion, keyframes: record.keyframes, points: record.points)
        }
    }
}

private struct RoomCoverage {
    var counts = "等待识别墙面、门窗和家具…"
    var warning = ""

    init(_ room: CapturedRoom? = nil) {
        guard let room else { return }
        counts = "墙 \(room.walls.count) · 门 \(room.doors.count) · 窗 \(room.windows.count) · 开口 \(room.openings.count) · 家具 \(room.objects.count)"
        var uncertain: [String] = []
        let surfaces = [("墙", room.walls), ("门", room.doors), ("窗", room.windows), ("开口", room.openings)]
        for (label, list) in surfaces {
            let count = list.filter { $0.confidence == .low }.count
            if count > 0 { uncertain.append("\(label) × \(count)") }
        }
        uncertain += room.objects.filter { $0.confidence == .low }.map { $0.label.name }
        if !uncertain.isEmpty { warning = "低置信度，请换角度补扫：" + uncertain.joined(separator: "、") }
    }
}

#if DEBUG
private struct CaptureMetrics {
    private let start = CACurrentMediaTime()
    private var lastReport = 0.0
    private var lastFrame = 0.0
    private var lastUpdate = 0.0
    private var maxGap = 0.0
    private var worstAge = 0.0
    private var updates = 0
    private var visible = 0
    private var peak = 0
    private var colors = [Int](repeating: 0, count: 5)
    mutating func record(now: Double, frame: ARFrame?, mask: CoverageMask?, saved: Int, stills: Int, bytes: Int) {
        updates += 1
        if let t = frame?.timestamp, t > lastFrame {
            lastFrame = t
            if lastUpdate > 0 { maxGap = max(maxGap, now - lastUpdate) }
            lastUpdate = now
        }
        if let mask {
            visible += 1
            for i in colors.indices { colors[i] += mask.counts[i] }
        }
        if lastFrame > 0 { worstAge = max(worstAge, CACurrentMediaTime() - lastFrame) }
        let elapsed = now - start
        guard elapsed - lastReport >= 2 else { return }
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: info) / 4)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        if result == KERN_SUCCESS { peak = max(peak, Int(info.phys_footprint / 1048576)) }
        let hz = Double(visible) / (elapsed - lastReport)
        print("[Scan] t=\(Int(elapsed)) frames=\(saved) stills=\(stills) mb=\(bytes/1048576) active=\(visible)/\(updates) hz=\(String(format: "%.1f",hz)) gapMS=\(Int(maxGap*1000)) ageMS=\(Int(worstAge*1000)) peakMiB=\(peak) thermal=\(ProcessInfo.processInfo.thermalState.rawValue) center=\(colors)")
        lastReport = elapsed
        visible = 0
        updates = 0
        worstAge = 0
        colors = [Int](repeating: 0, count: 5)
    }
}
#endif

@MainActor @objc(IRoomScanCoordinator)
private final class RoomScan: NSObject, ObservableObject, RoomCaptureSessionDelegate, RoomCaptureViewDelegate {
    enum Phase: Equatable { case scanning, building, naming, ready, exporting, failed, exportFailed, closed }
    private let tracking = ARSession()
    lazy var view = RoomCaptureView(frame: .zero, arSession: tracking)
    private var surface = SurfaceCoverage()
    @Published private(set) var mask: CoverageMask?
    @Published private(set) var coverageHint = ""
    private var checkedFormat = false
    private var restoreFormat: ARWorldTrackingConfiguration?
    private var formatDeadline = 0.0
    #if DEBUG
    private var metrics = CaptureMetrics()
    #endif
    private var lastAttempt = -Double.infinity
    private var motionRecorder: MotionRecorder?
    private var recordedMotion = ScanMotion()
    private var stillTask: Task<Void, Never>?
    private var scanID = UUID()
    private var stableSince: (time: Double, pose: simd_float4x4)?
    private var stillAttempt = -Double.infinity
    private var stillBytes = 0
    private var stillCount = 0
    private var stillStatus = "" {
        didSet {
            #if DEBUG
            if oldValue != stillStatus { print("[Still] \(stillStatus)") }
            #endif
        }
    }
    @Published private(set) var sensorStats = ""
    @Published private(set) var phase = Phase.ready
    @Published private(set) var coverage = RoomCoverage()
    @Published private(set) var captureStats = ""
    @Published private(set) var guidance = ""
    @Published private(set) var records: [RoomRecord] = []
    @Published private(set) var interrupted = false
    @Published var name = ""
    private var pending: CapturedRoom?
    private var task: Task<Void, Never>?
    private var samplerTask: Task<Void, Never>?
    private var currentKeyframes: [KeyframeRecord] = []
    private var currentPoints: [CloudPoint] = []
    private var lastFrameTransform: simd_float4x4?
    private let ciContext = CIContext(options: nil)
    @Published var highQuality = true
    private var maxKeyframes: Int { highQuality ? 600 : 200 }
    private var capturedBytes = 0
    private var storageFull = false
    private var recentSharpness: [Double] = []
    private let maxCloudPoints = 60_000
    private var session: RoomCaptureSession { view.captureSession }

    override init() {
        super.init()
        view.delegate = self
        session.delegate = self
    }

    nonisolated required init?(coder: NSCoder) { nil }
    nonisolated func encode(with coder: NSCoder) {}
    nonisolated func captureView(shouldPresent roomDataForProcessing: CapturedRoomData, error: Error?) -> Bool {
        false
    }

    private func startKeyframeSampler() {
        samplerTask?.cancel()
        cancelSensors()
        discardFiles(currentKeyframes)
        recordedMotion = ScanMotion()
        motionRecorder = MotionRecorder()
        motionRecorder?.start()
        stillBytes = 0
        stillCount = 0
        stillAttempt = -Double.infinity
        stableSince = nil
        stillStatus = highQuality ? "稳住自动拍照" : "标准模式"
        sensorStats = ""
        surface = SurfaceCoverage()
        mask = nil
        coverageHint = "正在等待深度…"
        checkedFormat = false
        restoreFormat = nil
        #if DEBUG
        metrics = CaptureMetrics()
        #endif
        lastAttempt = -Double.infinity
        currentKeyframes = []
        currentPoints = []
        capturedBytes = 0
        storageFull = false
        recentSharpness.removeAll()
        captureStats = "RGB-D 0/\(maxKeyframes) · 点云 0"
        lastFrameTransform = nil
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("kf-" + UUID().uuidString)
        samplerTask = Task { [weak self] in
            while !Task.isCancelled {
                do { try await Task.sleep(nanoseconds: 66_000_000) } catch { return }
                guard let self, !Task.isCancelled, self.phase == .scanning else { break }
                self.updateCoverage(into: folder)
            }
        }
    }

    nonisolated private static func estimateSharpness(_ cgImage: CGImage) -> Double {
        let w = 160, h = 120
        var gray = [UInt8](repeating: 0, count: w * h)
        let cs = CGColorSpaceCreateDeviceGray()
        let drawn = gray.withUnsafeMutableBytes { pixels -> Bool in
            guard let ctx = CGContext(data: pixels.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                      bytesPerRow: w, space: cs, bitmapInfo: 0) else { return false }
            ctx.interpolationQuality = .low
            ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard drawn else { return 0 }
        var sum = 0.0, sumSq = 0.0, count = 0.0
        for y in 1..<(h - 1) {
            let row = y * w
            for x in 1..<(w - 1) {
                let c = Int(gray[row + x])
                let lap = Double(Int(gray[row + x - 1]) + Int(gray[row + x + 1]) + Int(gray[row - w + x]) + Int(gray[row + w + x]) - 4 * c)
                sum += lap
                sumSq += lap * lap
                count += 1
            }
        }
        guard count > 0 else { return 0 }
        let mean = sum / count
        return max(0, sumSq / count - mean * mean)
    }

    private func samplePoints(from frame: ARFrame, depthMap: DepthSample, rgbImage: CGImage) {
        guard currentPoints.count < maxCloudPoints else { return }
        // Downsample once to the depth grid, avoiding a full-resolution RGBA allocation.
        let dw = depthMap.width, dh = depthMap.height
        var rgba = [UInt8](repeating: 0, count: dw * dh * 4)
        let drawn = rgba.withUnsafeMutableBytes { data -> Bool in
            guard let ctx = CGContext(data: data.baseAddress, width: dw, height: dh, bitsPerComponent: 8,
                bytesPerRow: dw * 4, space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
            else { return false }
            ctx.draw(rgbImage, in: CGRect(x: 0, y: 0, width: dw, height: dh))
            return true
        }
        guard drawn else { return }
        let k = frame.camera.intrinsics
        let size = frame.camera.imageResolution
        let scaleX = Float(size.width) / Float(dw), scaleY = Float(size.height) / Float(dh)
        for y in stride(from: 4, to: dh - 4, by: 8) {
            for x in stride(from: 4, to: dw - 4, by: 8) {
                if currentPoints.count >= maxCloudPoints { return }
                let i = y * dw + x
                let z = depthMap.meters[i]
                guard depthMap.confidence[i] == 2, z.isFinite, z >= 0.25, z <= 6.5 else { continue }
                let u = (Float(x) + 0.5) * scaleX, v = (Float(y) + 0.5) * scaleY
                let camX = (u - k.columns.2.x) * z / k.columns.0.x
                let camY = (k.columns.2.y - v) * z / k.columns.1.y
                let p = frame.camera.transform * SIMD4<Float>(camX, camY, -z, 1)
                currentPoints.append(CloudPoint(x: p.x, y: p.y, z: p.z,
                    r: rgba[4*i], g: rgba[4*i+1], b: rgba[4*i+2]))
            }
        }
    }

    private func updateCoverage(into folder: URL) {
        let now = CACurrentMediaTime()
        #if DEBUG
        defer {
            metrics.record(now: now, frame: tracking.currentFrame, mask: mask, saved: currentKeyframes.count,
                           stills: stillCount, bytes: capturedBytes)
        }
        #endif
        // RoomPlan can replace our requested format when starting the session.
        // Preserve its configuration and world origin. Try once, before recording.
        if !checkedFormat, highQuality, tracking.currentFrame != nil,
           let active = tracking.configuration as? ARWorldTrackingConfiguration {
            checkedFormat = true
            if let format = ARWorldTrackingConfiguration.recommendedVideoFormatForHighResolutionFrameCapturing,
               !active.videoFormat.isRecommendedForHighResolutionFrameCapturing,
               let updated = active.copy() as? ARWorldTrackingConfiguration {
                #if DEBUG
                print("[Format] from=\(active.videoFormat.imageResolution) fps=\(active.videoFormat.framesPerSecond) to=\(format.imageResolution) fps=\(format.framesPerSecond)")
                #endif
                updated.videoFormat = format
                restoreFormat = active
                formatDeadline = now + 4
                tracking.run(updated)
                return
            }
        }
        if let previous = restoreFormat, now >= formatDeadline {
            restoreFormat = nil
            tracking.run(previous)
            mask = nil
            stableSince = nil
            return
        }
        guard let frame = tracking.currentFrame, frame.timestamp >= 0, now - frame.timestamp < 0.5, case .normal = frame.camera.trackingState,
              let orientation = view.window?.windowScene?.interfaceOrientation,
              orientation != .unknown, let depth = DepthSample(frame) else {
            mask = nil
            stableSince = nil
            coverageHint = "等待定位和深度，请对准有纹理的表面"
            return
        }
        guard frame.timestamp.isFinite, frame.camera.exposureDuration.isFinite,
              frame.camera.exposureDuration > 0, frame.camera.exposureOffset.isFinite,
              CaptureChecks.calibrated(frame.camera.transform, frame.camera.intrinsics,
                                       width: CVPixelBufferGetWidth(frame.capturedImage),
                                       height: CVPixelBufferGetHeight(frame.capturedImage)) else {
            stableSince = nil
            mask = nil
            coverageHint = "正在等待相机曝光稳定"
            return
        }
        restoreFormat = nil
        let count = currentKeyframes.count
        if !storageFull, count < maxKeyframes, frame.timestamp - lastAttempt >= 0.18 {
            lastAttempt = frame.timestamp
            captureKeyframeIfMoved(frame, depth: depth, into: folder)
        }
        if currentKeyframes.count < maxKeyframes { scheduleStill(frame, folder: folder) }
        let status = motionRecorder?.status(at: frame.timestamp) ?? "IMU 未开启"
        let line = "静态 \(stillCount) · \(stillStatus) · \(status)"
        if sensorStats != line { sensorStats = line }
        let savedWidth = currentKeyframes.count > count ? currentKeyframes.last.map { Int($0.width) } : nil
        mask = surface.render(frame: frame, depth: depth, savedWidth: savedWidth,
                              orientation: orientation, viewport: view.bounds.size)
        coverageHint = storageFull || currentKeyframes.count >= maxKeyframes
            ? "已停止收录，请结束本间扫描" : (mask?.hint ?? "正在校准画面")
    }

    private func cancelSensors() {
        scanID = UUID()
        stillTask?.cancel()
        stillTask = nil
        motionRecorder?.stop()
        motionRecorder = nil
    }

    private func scheduleStill(_ frame: ARFrame, folder: URL) {
        guard highQuality, !storageFull, stillTask == nil, let index = currentKeyframes.indices.last,
              currentKeyframes[index].still == nil else { return }
        guard stillBytes < 400 * 1024 * 1024 else { stillStatus = "静态容量已满"; return }
        guard let config = tracking.configuration as? ARWorldTrackingConfiguration else { return }
        // RoomPlan can change the streaming format. A recommendation is not
        // a capability check. Verify the returned dimensions and calibration.
        let recommended = config.videoFormat.isRecommendedForHighResolutionFrameCapturing
        let t = frame.timestamp, pose = frame.camera.transform
        guard let anchor = stableSince, t > anchor.time, t - anchor.time < 0.6,
              simd_distance(pose.columns.3, anchor.pose.columns.3) < 0.018,
              simd_dot(pose.columns.2, anchor.pose.columns.2) > 0.9997,
              simd_dot(pose.columns.0, anchor.pose.columns.0) > 0.9997 else {
            stableSince = (t, pose)
            return
        }
        guard t - anchor.time >= 0.18, t - stillAttempt >= 1.2 else { return }
        stableSince = nil
        stillAttempt = t
        #if DEBUG
        print("[Still] recommended=\(recommended) preview=\(frame.camera.imageResolution)")
        #endif
        stillStatus = "拍照中"
        let id = scanID
        let session = tracking
        let previewPixels = CVPixelBufferGetWidth(frame.capturedImage) * CVPixelBufferGetHeight(frame.capturedImage)
        stillTask = Task { [weak self] in
            defer { if self?.scanID == id { self?.stillTask = nil } }
            do {
                let photo = try await session.captureHighResolutionFrame()
                guard let self, self.scanID == id, !Task.isCancelled else { return }
                let camera = photo.camera
                let width = CVPixelBufferGetWidth(photo.capturedImage)
                let height = CVPixelBufferGetHeight(photo.capturedImage)
                #if DEBUG
                print("[Still] actual=\(width)x\(height) calibration=\(camera.imageResolution) tracking=\(camera.trackingState) delay=\(photo.timestamp - t) exposure=\(camera.exposureDuration)")
                #endif
                let normal: Bool
                if case .normal = camera.trackingState { normal = true } else { normal = false }
                if let reason = CaptureChecks.stillRejection(
                    tracking: normal, timestamp: photo.timestamp, preview: t,
                    exposure: camera.exposureDuration, bias: Double(camera.exposureOffset),
                    width: width, height: height, resolution: camera.imageResolution, previewPixels: previewPixels) {
                    #if DEBUG
                    print("[Still] rejected=\(reason)")
                    #endif
                    self.stillStatus = width * height <= previewPixels ? "当前格式仅支持 RGB-D" : "静态帧无效，继续 RGB-D"
                    return
                }
                let m = camera.transform, k = camera.intrinsics
                let pose = [m.columns.0, m.columns.1, m.columns.2, m.columns.3].flatMap {
                    [Double($0.x), Double($0.y), Double($0.z), Double($0.w)]
                }
                let intr = [k.columns.0, k.columns.1, k.columns.2].flatMap {
                    [Double($0.x), Double($0.y), Double($0.z)]
                }
                guard CaptureChecks.calibrated(m, k, width: width, height: height) else {
                    self.stillStatus = "静态标定不可用"
                    return
                }
                let image = CIImage(cvPixelBuffer: photo.capturedImage)
                let context = self.ciContext
                let encoded = await Task.detached(priority: .utility) { () -> (Data, Double)? in
                    guard let cg = context.createCGImage(image, from: image.extent) else { return nil }
                    let score = RoomScan.estimateSharpness(cg)
                    guard score >= 18, let jpeg = UIImage(cgImage: cg).jpegData(compressionQuality: 0.97)
                    else { return nil }
                    return (jpeg, score)
                }.value
                guard self.scanID == id, !Task.isCancelled else { return }
                guard let (jpeg, score) = encoded else {
                    self.stillStatus = "请稳住重拍"
                    return
                }
                guard !self.storageFull, CaptureChecks.fits(used: self.capturedBytes, adding: jpeg.count, stillUsed: self.stillBytes) else {
                    self.stillStatus = "静态容量已满"
                    self.stillBytes = 400 * 1024 * 1024
                    return
                }
                let path = folder.appendingPathComponent(String(format: "still_%04d.jpg", index))
                try jpeg.write(to: path, options: .atomic)
                self.currentKeyframes[index].still = StillRecord(
                    file: path, timestamp: photo.timestamp, exposure: camera.exposureDuration,
                    bias: Double(camera.exposureOffset), sharpness: score, pose: pose,
                    intrinsics: intr, width: width, height: height)
                self.capturedBytes += jpeg.count
                self.stillBytes += jpeg.count
                self.stillCount += 1
                self.stillStatus = "\(width)×\(height)"
            } catch {
                #if DEBUG
                print("[Still] error=\((error as NSError).domain) code=\((error as NSError).code)")
                #endif
                if self?.scanID == id, !Task.isCancelled {
                    self?.stillStatus = recommended ? "拍照失败，稍后重试" : "当前格式拍照失败，继续 RGB-D"
                }
            }
        }
    }

    private func captureKeyframeIfMoved(_ frame: ARFrame, depth: DepthSample, into folder: URL) {
        let t = frame.camera.transform
        if let last = lastFrameTransform {
            let p0 = SIMD3<Float>(last.columns.3.x, last.columns.3.y, last.columns.3.z)
            let p1 = SIMD3<Float>(t.columns.3.x, t.columns.3.y, t.columns.3.z)
            let moved = simd_distance(p0, p1)
            let z0 = SIMD3<Float>(last.columns.2.x, last.columns.2.y, last.columns.2.z)
            let z1 = SIMD3<Float>(t.columns.2.x, t.columns.2.y, t.columns.2.z)
            let cosAngle = max(-1, min(1, simd_dot(z0, z1)))
            let rotated = acos(cosAngle)
            if moved < (highQuality ? 0.06 : 0.14) && rotated < (highQuality ? 0.10 : 0.20) { return }
        }
        let buffer = frame.capturedImage
        let ciImage = CIImage(cvPixelBuffer: buffer)
        let origW = ciImage.extent.width
        let origH = ciImage.extent.height
        let maxSide = max(origW, origH)
        let scale = !highQuality && maxSide > 1440 ? (1440.0 / maxSide) : 1.0
        let scaled = scale < 1.0 ? ciImage.transformed(by: CGAffineTransform(scaleX: scale, y: scale)) : ciImage
        guard let cgImage = ciContext.createCGImage(scaled, from: scaled.extent) else { return }

        // 运动模糊过滤：前 5 帧跳过阈值避免冷启动误拒；其余明显模糊帧直接丢弃
        let sharpness = Self.estimateSharpness(cgImage)
        if highQuality {
            let median = recentSharpness.isEmpty ? 0 : recentSharpness.sorted()[recentSharpness.count / 2]
            recentSharpness.append(sharpness)
            if recentSharpness.count > 15 { recentSharpness.removeFirst() }
            if sharpness < max(18, min(80, median * 0.25)) {
                captureStats = "请减速或对准有纹理的边缘 · 已收录 " + String(currentKeyframes.count)
                return
            }
        } else if currentKeyframes.count >= 5 && sharpness < 18.0 { return }

        guard let jpeg = UIImage(cgImage: cgImage).jpegData(compressionQuality: highQuality ? 0.95 : 0.85) else { return }
        // Reserve room for the point cloud, JSON and ZIP directory.
        let payload = depth.payload
        guard CaptureChecks.fits(used: capturedBytes, adding: jpeg.count + payload.count) else {
            storageFull = true
            captureStats = "实景包已达容量上限，可结束本间扫描"
            return
        }
        let outURL = folder.appendingPathComponent(String(format: "frame_%04d.jpg", currentKeyframes.count))
        let depthURL = outURL.deletingPathExtension().appendingPathExtension("bin")
        do {
            if currentKeyframes.isEmpty {
                try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
            }
            try CaptureChecks.writePair(depth: payload, image: jpeg, to: outURL)
        } catch {
            if currentKeyframes.isEmpty, (try? FileManager.default.contentsOfDirectory(atPath: folder.path))?.isEmpty == true {
                try? FileManager.default.removeItem(at: folder)
            }
            storageFull = true
            captureStats = "无法保存新照片，请检查可用空间"
            return
        }

        capturedBytes += jpeg.count + payload.count
        let sx = Double(cgImage.width) / Double(origW)
        let sy = Double(cgImage.height) / Double(origH)
        samplePoints(from: frame, depthMap: depth, rgbImage: cgImage)

        let intr = frame.camera.intrinsics
        let pose: [Double] = [
            Double(t.columns.0.x), Double(t.columns.0.y), Double(t.columns.0.z), Double(t.columns.0.w),
            Double(t.columns.1.x), Double(t.columns.1.y), Double(t.columns.1.z), Double(t.columns.1.w),
            Double(t.columns.2.x), Double(t.columns.2.y), Double(t.columns.2.z), Double(t.columns.2.w),
            Double(t.columns.3.x), Double(t.columns.3.y), Double(t.columns.3.z), Double(t.columns.3.w)
        ]
        let intrinsics: [Double] = [
            Double(intr.columns.0.x) * sx, Double(intr.columns.0.y) * sy, Double(intr.columns.0.z),
            Double(intr.columns.1.x) * sx, Double(intr.columns.1.y) * sy, Double(intr.columns.1.z),
            Double(intr.columns.2.x) * sx, Double(intr.columns.2.y) * sy, Double(intr.columns.2.z)
        ]
        currentKeyframes.append(KeyframeRecord(
            file: outURL, depthFile: depthURL,
            depthWidth: depth.width, depthHeight: depth.height, depthSource: depth.source,
            timestamp: frame.timestamp, exposure: frame.camera.exposureDuration,
            bias: Double(frame.camera.exposureOffset), sharpness: sharpness,
            pose: pose,
            intrinsics: intrinsics,
            width: Double(cgImage.width),
            height: Double(cgImage.height)
        ))
        lastFrameTransform = t
        captureStats = "RGB-D \(currentKeyframes.count)/\(maxKeyframes) · 点云 \(currentPoints.count)"
    }

    func start() {
        guard !interrupted, phase == .ready || phase == .failed || phase == .naming else { return }
        if !records.isEmpty {
            guard case .normal? = session.arSession.currentFrame?.camera.trackingState else {
                guidance = "定位尚未恢复，请回到上个门口缓慢环视，待定位稳定后重试。"
                if phase != .naming { phase = .failed }
                return
            }
        }
        pending = nil
        phase = .scanning
        coverage = RoomCoverage()
        guidance = "缓慢环视一周，扫过墙根、转角、门窗和家具。"
        if tracking.configuration == nil {
            let config = ARWorldTrackingConfiguration()
            if let format = ARWorldTrackingConfiguration.recommendedVideoFormatForHighResolutionFrameCapturing {
                config.videoFormat = format
            }
            if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
                config.frameSemantics.insert(.sceneDepth)
            }
            tracking.run(config)
        }
        session.run(configuration: .init())
        startKeyframeSampler()
    }

    var hasSavedFrame: Bool { !currentKeyframes.isEmpty }

    func finishRoom() {
        guard phase == .scanning, hasSavedFrame else { return }
        samplerTask?.cancel()
        samplerTask = nil
        phase = .building
        task = Task { [weak self] in
            // Let an outstanding still finish and collect the far side of its IMU window.
            for _ in 0..<40 {
                if self?.stillTask == nil { break }
                do { try await Task.sleep(nanoseconds: 50_000_000) } catch { return }
            }
            guard let self, self.phase == .building, !Task.isCancelled else { return }
            self.stillTask?.cancel()
            self.stillTask = nil
            do { try await Task.sleep(nanoseconds: 180_000_000) } catch { return }
            guard self.phase == .building, !Task.isCancelled else { return }
            self.recordedMotion = self.motionRecorder?.stop() ?? ScanMotion()
            self.motionRecorder = nil
            let n = self.currentKeyframes.filter { frame in
                self.recordedMotion.windows(frame.timestamp, frame.exposure).values.allSatisfy { !$0.isEmpty }
            }.count
            let syncedStills = self.currentKeyframes.compactMap(\.still).filter { still in
                self.recordedMotion.windows(still.timestamp, still.exposure).values.allSatisfy { !$0.isEmpty }
            }.count
            self.sensorStats = "IMU 对齐 · 静态 \(syncedStills)/\(self.stillCount) · RGB-D \(n)/\(self.currentKeyframes.count)"
            self.session.stop(pauseARSession: false)
        }
    }

    nonisolated func captureSession(_ session: RoomCaptureSession, didUpdate room: CapturedRoom) {
        let value = RoomCoverage(room)
        Task { @MainActor in
            if phase == .scanning { coverage = value }
        }
    }

    nonisolated func captureSession(_ session: RoomCaptureSession, didProvide instruction: RoomCaptureSession.Instruction) {
        let text: String
        switch instruction {
        case .moveCloseToWall: text = "请靠近墙面，扫清边缘。"
        case .moveAwayFromWall: text = "请稍微后退，让墙面完整入镜。"
        case .slowDown: text = "请放慢脚步，保持手机稳定。"
        case .turnOnLight: text = "环境过暗，请打开室内灯。"
        case .lowTexture: text = "此处纹理较少，请把门框或转角一起扫入。"
        default: text = "缓慢环视，检查是否遗漏门窗、开口和家具。"
        }
        Task { @MainActor in
            if phase == .scanning { guidance = text }
        }
    }

    nonisolated func captureSession(_ session: RoomCaptureSession, didEndWith data: CapturedRoomData, error: Error?) {
        Task { @MainActor in
            samplerTask?.cancel()
            samplerTask = nil
            guard phase == .building || phase == .scanning else { return }
            guard error == nil, phase == .building, motionRecorder == nil else {
                phase = .failed
                interrupt(error?.localizedDescription ?? "扫描意外停止。")
                return
            }
            task = Task {
                do {
                    let capture = try await RoomBuilder(options: [.beautifyObjects]).capturedRoom(from: data)
                    try Task.checkCancellation()
                    _ = try capture.boundary()
                    pending = capture
                    coverage = RoomCoverage(capture)
                    guidance = ""
                    name = "房间 \(records.count + 1)"
                    phase = .naming
                } catch {
                    guard !Task.isCancelled else { return }
                    guidance = "本间建模失败：\(error.localizedDescription)"
                    phase = .failed
                }
            }
        }
    }

    func saveRoom() {
        guard phase == .naming, let pending else { return }
        records.append(RoomRecord(capture: pending,
                                  name: name.trimmingCharacters(in: .whitespacesAndNewlines),
                                  motion: recordedMotion, keyframes: currentKeyframes,
                                  points: currentPoints))
        currentKeyframes = []
        currentPoints = []
        recordedMotion = ScanMotion()
        sensorStats = ""
        captureStats = ""
        lastFrameTransform = nil
        self.pending = nil
        phase = .ready
    }

    func removeLast() {
        guard phase == .exportFailed, records.count > 1 else { return }
        let removed = records.removeLast()
        discardFiles(removed.keyframes)
        phase = .ready
    }

    func export(_ completion: @escaping ([ScannedRoom]) -> Void) {
        guard !records.isEmpty, [.ready, .failed, .exportFailed].contains(phase) else { return }
        phase = .exporting
        samplerTask?.cancel()
        samplerTask = nil
        session.arSession.pause()
        interrupted = true
        task = Task {
            let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            do {
                let result = try await RoomRecord.export(records, to: folder)
                try Task.checkCancellation()
                // Ownership of saved frame files moves to the local import queue.
                records.removeAll()
                phase = .closed
                completion(result)
            } catch {
                try? FileManager.default.removeItem(at: folder)
                guard !Task.isCancelled else { return }
                guidance = "拼合或导出失败：\(error.localizedDescription)"
                phase = .exportFailed
            }
        }
    }

    func interrupt(_ reason: String) {
        guard !interrupted, phase != .closed else { return }
        let waitingForStill = phase == .building && motionRecorder != nil
        interrupted = true
        cancelSensors()
        samplerTask?.cancel()
        samplerTask = nil
        if phase == .scanning || phase == .building {
            let scanning = phase == .scanning || waitingForStill
            phase = .failed
            task?.cancel()
            if scanning { session.stop() }
        }
        session.arSession.pause()
        guidance = reason
    }

    private func discardFiles(_ frames: [KeyframeRecord]) {
        for folder in Set(frames.map { $0.file.deletingLastPathComponent() }) {
            try? FileManager.default.removeItem(at: folder)
        }
    }

    func close() {
        let scanning = phase == .scanning || (phase == .building && motionRecorder != nil)
        phase = .closed
        cancelSensors()
        samplerTask?.cancel()
        samplerTask = nil
        task?.cancel()
        session.delegate = nil
        if scanning { session.stop() }
        session.arSession.pause()
        discardFiles(currentKeyframes)
        discardFiles(records.flatMap(\.keyframes))
        records.removeAll()
        currentKeyframes = []
    }
}

private struct RoomCamera: UIViewRepresentable {
    let view: RoomCaptureView
    func makeUIView(context: Context) -> RoomCaptureView { view }
    func updateUIView(_ uiView: RoomCaptureView, context: Context) {}
}

private struct RoomScanner: View {
    let onComplete: ([ScannedRoom]) -> Void
    @StateObject private var scan = RoomScan()
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var scene
    @EnvironmentObject private var cancellation: CaptureCancellation

    private func legend(_ color: Color, _ label: String) -> some View {
        HStack(spacing: 3) {
            Circle().fill(color).frame(width: 8, height: 8)
            Text(label)
        }
    }

    var body: some View {
        VStack(spacing: 12) {
            RoomCamera(view: scan.view).clipped()
                .overlay {
                    if scan.phase == .scanning, let mask = scan.mask {
                        CoverageOverlay(mask: mask)
                    }
                }
                .overlay(alignment: .top) {
                    if scan.phase == .scanning {
                        VStack(spacing: 5) {
                            Text(scan.coverageHint).font(.subheadline.bold())
                            HStack(spacing: 8) {
                                legend(.red, "补拍")
                                legend(.orange, "细节不足")
                                legend(.yellow, "横移")
                                legend(.green, "完成")
                                legend(.gray, "未知")
                            }.font(.caption2)
                        }
                        .foregroundStyle(.white).padding(9)
                        .background(.black.opacity(0.68), in: RoundedRectangle(cornerRadius: 12))
                        .padding(8).allowsHitTesting(false)
                    }
                }
            VStack(spacing: 10) {
                if [.scanning, .building, .naming].contains(scan.phase) {
                    Text(scan.coverage.counts).font(.subheadline.monospacedDigit())
                    if !scan.captureStats.isEmpty {
                        Text(scan.captureStats).font(.caption.monospacedDigit()).foregroundStyle(.mint)
                    }
                    if !scan.sensorStats.isEmpty {
                        Text(scan.sensorStats).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                    }
                    if !scan.coverage.warning.isEmpty {
                        Text(scan.coverage.warning).font(.footnote).foregroundStyle(.orange).lineLimit(3)
                    }
                }
                switch scan.phase {
                case .scanning:
                    Text(scan.guidance)
                    Button("结束本间扫描", action: scan.finishRoom).buttonStyle(.borderedProminent)
                        .disabled(!scan.hasSavedFrame)
                case .building:
                    ProgressView("正在生成房间轮廓…")
                case .naming:
                    if !scan.guidance.isEmpty { Text(scan.guidance).font(.footnote).foregroundStyle(.orange) }
                    TextField("房间名称", text: $scan.name).textFieldStyle(.roundedBorder)
                    HStack {
                        if !scan.interrupted { Button("重扫本间", action: scan.start) }
                        Button("确认房间", action: scan.saveRoom)
                            .buttonStyle(.borderedProminent)
                            .disabled(scan.name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                                      || scan.name.unicodeScalars.count > 120)
                    }
                case .ready, .failed, .exportFailed:
                    if scan.phase != .ready { Text(scan.guidance).foregroundStyle(.orange) }
                    if scan.interrupted {
                        Text("连续定位已结束。可导出已确认房间，或取消后重新扫描。").font(.footnote)
                    } else if scan.phase == .ready {
                        Toggle("高清实景（RGB-D + 自动静态拍照）", isOn: $scan.highQuality)
                        if !scan.records.isEmpty { Text("保持相机朝前，缓慢走到相邻房间后再开扫。") }
                    }
                    if !scan.records.isEmpty {
                        Text(scan.records.map(\.name).joined(separator: " · ")).lineLimit(2).font(.subheadline)
                    }
                    HStack {
                        if !scan.interrupted {
                            Button(scan.phase == .failed ? "重扫本间" : (scan.records.isEmpty ? "开始扫描" : "扫描下一间"), action: scan.start)
                        }
                        if !scan.records.isEmpty {
                            Button("保存到本机（\(scan.records.count) 间）") {
                                scan.export { result in
                                    onComplete(result)
                                    dismiss()
                                }
                            }.buttonStyle(.borderedProminent)
                        }
                    }
                    if scan.phase == .exportFailed && scan.records.count > 1 {
                        Button("移除最后一间并保留其余房间", action: scan.removeLast)
                    }
                case .exporting:
                    ProgressView(scan.records.count > 1 ? "正在拼合房间并导出…" : "正在导出房间…")
                case .closed:
                    EmptyView()
                }
            }
            .multilineTextAlignment(.center).padding(.horizontal).padding(.bottom)
        }
        .onAppear {
            cancellation.action = scan.close
        }
        .onChange(of: scene) { _, value in
            if value == .background { scan.interrupt("进入后台，当前扫描已中断。") }
        }
        .onDisappear {
            cancellation.action = nil
            scan.close()
        }
    }
}
#endif
