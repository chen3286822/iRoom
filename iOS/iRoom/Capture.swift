import SwiftUI
import AVFoundation
import CoreImage
#if !targetEnvironment(simulator)
import RoomPlan
import ARKit
import simd
#endif

struct KeyframeRecord {
    var file: URL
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
    var keyframes: [KeyframeRecord] = []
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
    let keyframes: [KeyframeRecord]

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
            return ScannedRoom(room: room, usdz: usdz, raw: raw, structure: structureURL, keyframes: record.keyframes)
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

@MainActor @objc(IRoomScanCoordinator)
private final class RoomScan: NSObject, ObservableObject, RoomCaptureSessionDelegate, RoomCaptureViewDelegate {
    enum Phase: Equatable { case scanning, building, naming, ready, exporting, failed, exportFailed, closed }
    // 交给 RoomPlan 配置 ARSession；整个连续扫描流程始终复用这一个视图和会话。
    let view = RoomCaptureView(frame: .zero)
    @Published private(set) var phase = Phase.ready
    @Published private(set) var coverage = RoomCoverage()
    @Published private(set) var guidance = ""
    @Published private(set) var records: [RoomRecord] = []
    @Published private(set) var interrupted = false
    @Published var name = ""
    private var pending: CapturedRoom?
    private var task: Task<Void, Never>?
    private var samplerTask: Task<Void, Never>?
    private var currentKeyframes: [KeyframeRecord] = []
    private var lastFrameTransform: simd_float4x4?
    private let ciContext = CIContext(options: nil)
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
        currentKeyframes = []
        lastFrameTransform = nil
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("kf-" + UUID().uuidString)
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        samplerTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 350_000_000)
                guard let self, !Task.isCancelled, self.phase == .scanning else { break }
                self.captureKeyframeIfMoved(into: folder)
            }
        }
    }

    private func captureKeyframeIfMoved(into folder: URL) {
        guard currentKeyframes.count < 60,
              let frame = session.arSession.currentFrame,
              case .normal = frame.camera.trackingState else { return }
        let t = frame.camera.transform
        if let last = lastFrameTransform {
            let p0 = SIMD3<Float>(last.columns.3.x, last.columns.3.y, last.columns.3.z)
            let p1 = SIMD3<Float>(t.columns.3.x, t.columns.3.y, t.columns.3.z)
            let moved = simd_distance(p0, p1)
            let z0 = SIMD3<Float>(last.columns.2.x, last.columns.2.y, last.columns.2.z)
            let z1 = SIMD3<Float>(t.columns.2.x, t.columns.2.y, t.columns.2.z)
            let cosAngle = max(-1, min(1, simd_dot(z0, z1)))
            let rotated = acos(cosAngle)
            if moved < 0.28 && rotated < 0.24 { return }
        }
        let buffer = frame.capturedImage
        let ciImage = CIImage(cvPixelBuffer: buffer)
        let origW = ciImage.extent.width
        let origH = ciImage.extent.height
        let maxSide = max(origW, origH)
        let scale = maxSide > 1024 ? (1024.0 / maxSide) : 1.0
        let scaled = scale < 1.0 ? ciImage.transformed(by: CGAffineTransform(scaleX: scale, y: scale)) : ciImage
        guard let cgImage = ciContext.createCGImage(scaled, from: scaled.extent),
              let jpeg = UIImage(cgImage: cgImage).jpegData(compressionQuality: 0.72) else { return }
        let outURL = folder.appendingPathComponent(UUID().uuidString + ".jpg")
        guard (try? jpeg.write(to: outURL, options: .atomic)) != nil else { return }
        let s = Double(scale)
        let intr = frame.camera.intrinsics
        let pose: [Double] = [
            Double(t.columns.0.x), Double(t.columns.0.y), Double(t.columns.0.z), Double(t.columns.0.w),
            Double(t.columns.1.x), Double(t.columns.1.y), Double(t.columns.1.z), Double(t.columns.1.w),
            Double(t.columns.2.x), Double(t.columns.2.y), Double(t.columns.2.z), Double(t.columns.2.w),
            Double(t.columns.3.x), Double(t.columns.3.y), Double(t.columns.3.z), Double(t.columns.3.w)
        ]
        let intrinsics: [Double] = [
            Double(intr.columns.0.x) * s, Double(intr.columns.0.y) * s, Double(intr.columns.0.z),
            Double(intr.columns.1.x) * s, Double(intr.columns.1.y) * s, Double(intr.columns.1.z),
            Double(intr.columns.2.x) * s, Double(intr.columns.2.y) * s, Double(intr.columns.2.z)
        ]
        currentKeyframes.append(KeyframeRecord(
            file: outURL,
            pose: pose,
            intrinsics: intrinsics,
            width: Double(scaled.extent.width),
            height: Double(scaled.extent.height)
        ))
        lastFrameTransform = t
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
        session.run(configuration: .init())
        startKeyframeSampler()
    }

    func finishRoom() {
        guard phase == .scanning else { return }
        samplerTask?.cancel()
        samplerTask = nil
        phase = .building
        session.stop(pauseARSession: false)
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
            guard error == nil, phase == .building else {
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
                                  keyframes: currentKeyframes))
        currentKeyframes = []
        lastFrameTransform = nil
        self.pending = nil
        phase = .ready
    }

    func removeLast() {
        guard phase == .exportFailed, records.count > 1 else { return }
        records.removeLast()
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
        interrupted = true
        samplerTask?.cancel()
        samplerTask = nil
        if phase == .scanning || phase == .building {
            let scanning = phase == .scanning
            phase = .failed
            task?.cancel()
            if scanning { session.stop() }
        }
        session.arSession.pause()
        guidance = reason
    }

    func close() {
        let scanning = phase == .scanning
        phase = .closed
        samplerTask?.cancel()
        samplerTask = nil
        task?.cancel()
        session.delegate = nil
        if scanning { session.stop() }
        session.arSession.pause()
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

    var body: some View {
        VStack(spacing: 12) {
            RoomCamera(view: scan.view).clipped()
            VStack(spacing: 10) {
                if [.scanning, .building, .naming].contains(scan.phase) {
                    Text(scan.coverage.counts).font(.subheadline.monospacedDigit())
                    if !scan.coverage.warning.isEmpty {
                        Text(scan.coverage.warning).font(.footnote).foregroundStyle(.orange).lineLimit(3)
                    }
                }
                switch scan.phase {
                case .scanning:
                    Text(scan.guidance)
                    Button("结束本间扫描", action: scan.finishRoom).buttonStyle(.borderedProminent)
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
                        Text("保持相机朝前，缓慢走到相邻房间后再开扫。")
                    }
                    if !scan.records.isEmpty {
                        Text(scan.records.map(\.name).joined(separator: " · ")).lineLimit(2).font(.subheadline)
                    }
                    HStack {
                        if !scan.interrupted {
                            Button(scan.phase == .failed ? "重扫本间" : "扫描下一间", action: scan.start)
                        }
                        if !scan.records.isEmpty {
                            Button("完成 \(scan.records.count) 间") {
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
            scan.start()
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
