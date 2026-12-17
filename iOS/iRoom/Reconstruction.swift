import SwiftUI
#if !targetEnvironment(simulator)
import RealityKit
#endif

struct ReconstructionView: View {
    let onComplete: (URL) -> Void

    var body: some View {
        #if targetEnvironment(simulator)
        CaptureScreen(title: "实物重建", supported: false) { EmptyView() }
        #else
        CaptureScreen(title: "实物重建",
                      supported: ObjectCaptureSession.isSupported && PhotogrammetrySession.isSupported) {
            ObjectScanner(onComplete: onComplete)
        }
        #endif
    }
}

#if !targetEnvironment(simulator)
private struct ReconstructionFiles {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    var work: URL { root.appendingPathComponent("work") }
    var images: URL { work.appendingPathComponent("images") }
    var checkpoints: URL { work.appendingPathComponent("checkpoints") }
    var model: URL { root.appendingPathComponent("model.usdz") }

    func prepare() throws {
        for folder in [images, checkpoints] {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        }
    }
}

private enum ReconstructionError: LocalizedError {
    case interrupted, missingModel, incomplete

    var errorDescription: String? {
        switch self {
        case .interrupted: return "相机采集已中断。"
        case .missingModel: return "没有生成有效的实物模型。"
        case .incomplete: return "照片未能完整拼合。请增加相邻角度的重叠，避免强反光。"
        }
    }
}

private actor ModelBuilder {
    private var session: PhotogrammetrySession?
    private var cancelled = false

    func cancel() {
        cancelled = true
        session?.cancel()
    }

    func build(_ files: ReconstructionFiles,
               update: @MainActor (Double?, String?) -> Void) async throws {
        guard !cancelled else { throw CancellationError() }
        let config = PhotogrammetrySession.Configuration(checkpointDirectory: files.checkpoints)
        let processor = try PhotogrammetrySession(input: files.images, configuration: config)
        session = processor
        defer { session = nil }
        let outputs = processor.outputs
        try processor.process(requests: [.modelFile(url: files.model, detail: .reduced)])
        var result: URL?
        var failure: Error?
        for try await output in outputs {
            switch output {
            case .requestProgress(_, let fraction):
                await update(fraction, nil)
            case .requestProgressInfo(_, let info):
                if let stage = info.processingStage { await update(nil, stage.title) }
            case .requestComplete(_, .modelFile(let url)):
                result = url
            case .stitchingIncomplete:
                failure = ReconstructionError.incomplete
            case .requestError(_, let error):
                failure = error
            case .processingCancelled:
                throw CancellationError()
            case .processingComplete:
                guard !cancelled else { throw CancellationError() }
                if let failure { throw failure }
                guard let result, result.resolvingSymlinksInPath() == files.model.resolvingSymlinksInPath(),
                      let bytes = try result.resourceValues(forKeys: [.fileSizeKey]).fileSize, bytes > 0 else {
                    throw ReconstructionError.missingModel
                }
                return
            default:
                break
            }
        }
        throw failure ?? ReconstructionError.missingModel
    }
}

private extension PhotogrammetrySession.Output.ProcessingStage {
    var title: String {
        switch self {
        case .preProcessing: return "预处理照片"
        case .imageAlignment: return "对齐拍摄角度"
        case .pointCloudGeneration: return "生成点云"
        case .meshGeneration: return "生成实物网格"
        case .textureMapping: return "映射实拍纹理"
        case .optimization: return "优化模型"
        @unknown default: return "正在重建"
        }
    }
}

@MainActor
private final class ObjectScan: ObservableObject {
    @Published private(set) var session: ObjectCaptureSession?
    @Published private(set) var failure: String?
    @Published private(set) var progress: Double?
    @Published private(set) var stage = ""
    private let builder = ModelBuilder()
    private var cancelled = false
    private var running = false

    func start(_ completion: @escaping (URL) -> Void) {
        guard !running, !cancelled else { return }
        running = true
        failure = nil
        progress = nil
        stage = "准备相机…"
        Task {
            let files = ReconstructionFiles()
            defer { running = false }
            do {
                guard !cancelled else { return }
                try files.prepare()
                try await capture(files)
                guard !cancelled else { throw CancellationError() }
                stage = "正在读取绕拍照片…"
                try await builder.build(files) { fraction, title in
                    if let fraction { self.progress = fraction }
                    if let title { self.stage = title }
                }
                guard !cancelled else { throw CancellationError() }
                try FileManager.default.removeItem(at: files.work)
                completion(files.model)
            } catch {
                try? FileManager.default.removeItem(at: files.root)
                guard !cancelled else { return }
                failure = error.localizedDescription
            }
        }
    }

    private func capture(_ files: ReconstructionFiles) async throws {
        let camera = ObjectCaptureSession()
        session = camera
        defer { session = nil }
        var configuration = ObjectCaptureSession.Configuration()
        configuration.checkpointDirectory = files.checkpoints
        configuration.isOverCaptureEnabled = false
        let states = camera.stateUpdates
        camera.start(imagesDirectory: files.images, configuration: configuration)
        if case .failed(let error) = camera.state { throw error }
        for await state in states {
            switch state {
            case .completed: return
            case .failed(let error): throw error
            default: break
            }
        }
        throw ReconstructionError.interrupted
    }

    func cancel() {
        guard !cancelled else { return }
        cancelled = true
        // 等相机或重建器发出终止事件后再清理目录，避免删除正在写入的文件。
        session?.cancel()
        Task { await builder.cancel() }
    }
}

private struct ObjectScanner: View {
    let onComplete: (URL) -> Void
    @StateObject private var scan = ObjectScan()
    @EnvironmentObject private var cancellation: CaptureCancellation
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        ZStack {
            if let session = scan.session {
                ObjectCamera(session: session)
            } else if let failure = scan.failure {
                VStack(spacing: 16) {
                    Label("未能完成重建", systemImage: "exclamationmark.triangle").font(.headline)
                    Text(failure)
                    Text("请检查剩余空间，在均匀光线下保持家具静止。沿不同高度缓慢绕拍，补齐侧面、背面和顶部。")
                        .foregroundStyle(.secondary)
                    Button("重新绕拍", action: start).buttonStyle(.borderedProminent)
                }.multilineTextAlignment(.center).padding()
            } else {
                VStack(spacing: 18) {
                    Image(systemName: "cube.transparent").font(.largeTitle).foregroundStyle(.mint)
                    Text(scan.stage).font(.headline)
                    if let progress = scan.progress {
                        ProgressView(value: progress)
                        Text(progress, format: .percent.precision(.fractionLength(0))).monospacedDigit()
                    } else {
                        ProgressView()
                    }
                    Text("在本机处理，请保持应用在前台。").font(.footnote)
                }.padding(32)
            }
        }
        .onAppear {
            cancellation.action = scan.cancel
            start()
        }
        .onDisappear {
            cancellation.action = nil
            scan.cancel()
        }
    }

    private func start() {
        scan.start { url in
            onComplete(url)
            dismiss()
        }
    }
}

private struct ObjectCamera: View {
    let session: ObjectCaptureSession
    @State private var detectionFailed = false

    var body: some View {
        VStack(spacing: 12) {
            ObjectCaptureView(session: session).clipped()
            VStack(spacing: 10) {
                if let warning { Text(warning).foregroundStyle(.orange).font(.callout) }
                switch session.state {
                case .initializing:
                    ProgressView("请对准家具，缓慢移动手机…")
                case .ready:
                    Text(detectionFailed ? "请后退一点，换个角度框选家具。" : "将整件家具放在取景框中心，保持周围光线均匀。")
                    Button("框选家具") { detectionFailed = !session.startDetecting() }
                        .buttonStyle(.borderedProminent)
                case .detecting:
                    Text("调整选框，包住整件家具，不要框入旁边物品。")
                    HStack {
                        Button("重新框选") { session.resetDetection() }
                        Button("开始绕拍") { session.startCapturing() }.buttonStyle(.borderedProminent)
                    }
                case .capturing:
                    captureControls
                case .finishing, .completed:
                    ProgressView("正在保存绕拍照片…")
                case .failed:
                    Text("绕拍已停止")
                @unknown default:
                    Text("请按照取景框提示操作。")
                }
            }
            .multilineTextAlignment(.center).padding(.horizontal).padding(.bottom)
        }
    }

    @ViewBuilder private var captureControls: some View {
        let full = session.numberOfShotsTaken >= session.maximumNumberOfInputImages
        Text("已拍 \(session.numberOfShotsTaken) 张 · 本机上限 \(session.maximumNumberOfInputImages) 张")
            .font(.subheadline.monospacedDigit())
        if session.isPaused {
            Button("继续绕拍") { session.resume() }.buttonStyle(.bordered)
        } else if full {
            Text("已达到本机照片上限，可开始重建。")
        } else if session.userCompletedScanPass {
            Text("已绕拍一圈，可换个高度补拍顶部和细节。")
        } else {
            Text("保持家具静止，沿圆环缓慢走一圈，系统会自动拍摄。")
        }
        HStack {
            if !full {
                if session.userCompletedScanPass {
                    Button("换高度再拍一圈") { session.beginNewScanPass() }
                } else {
                    Button("补拍一张") { session.requestImageCapture() }.disabled(!session.canRequestImageCapture)
                }
            }
            Button("本机重建") { session.finish() }
                .buttonStyle(.borderedProminent)
                .disabled(!session.userCompletedScanPass && !full)
        }
    }

    private var warning: String? {
        let feedback = session.feedback
        if feedback.contains(.environmentTooDark) || feedback.contains(.environmentLowLight) { return "光线不足，请补充柔和光源。" }
        if feedback.contains(.movingTooFast) { return "请放慢脚步，保持手机稳定。" }
        if feedback.contains(.outOfFieldOfView) { return "请让整件家具回到画面中。" }
        if feedback.contains(.objectTooClose) { return "离家具太近，请稍微后退。" }
        if feedback.contains(.objectTooFar) { return "离家具太远，请靠近一些。" }
        if #available(iOS 17.4, *), feedback.contains(.objectNotDetected) { return "未找到家具，请换个角度框选。" }
        if session.cameraTracking != .normal { return "正在定位，请缓慢移动，让周围纹理入镜。" }
        return nil
    }
}
#endif
