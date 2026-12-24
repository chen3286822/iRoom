import SwiftUI
import UniformTypeIdentifiers

enum SourceTab: String, CaseIterable {
    case local = "本地文件", remote = "家庭服务", history = "重建记录"
    var icon: String {
        switch self {
        case .local: "folder"
        case .remote: "network"
        case .history: "clock.arrow.circlepath"
        }
    }
}

struct ResultItem: Identifiable {
    let id: URL
    let job: StudioEvent
    var model: URL { id.appendingPathComponent("room.splat") }
    static func read(_ folder: URL) -> ResultItem? {
        guard let data = try? Data(contentsOf: folder.appendingPathComponent("job.json")),
              let job = try? JSONDecoder().decode(StudioEvent.self, from: data),
              ["complete", "published"].contains(job.stage),
              FileManager.default.fileExists(atPath: folder.appendingPathComponent("room.splat").path)
        else { return nil }
        return ResultItem(id: folder, job: job)
    }
}

@MainActor final class Studio: ObservableObject {
    @Published var tab = SourceTab.local
    @Published var archive: URL?
    @Published var steps = 30000
    @Published var address = ""
    @Published var code = ""
    @Published var rooms: [RoomChoice] = []
    @Published var roomID = ""
    @Published var revision: Int?
    @Published var stage = ""
    @Published var progress: Double?
    @Published var started = Date()
    @Published var action = ""
    @Published var failure: String?
    @Published var folder: URL?
    @Published var result: ResultItem?
    @Published var history: [ResultItem] = []
    @Published var sharing: StudioEvent?
    @Published var sharingStarted = false
    private var task: Engine?
    private var server: Engine?
    private var publication: [String: Any]?
    private var connected: [String: Any] = [:]
    let runs = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("iRoomStudio/runs", isDirectory: true)

    var busy: Bool { !action.isEmpty }
    var canPublish: Bool { publication != nil && result != nil && !busy }
    var room: RoomChoice? { rooms.first { $0.id == roomID } }
    var ready: Bool { tab == .local ? archive != nil : room != nil }
    var publishTarget: String { "\(room?.name ?? "") · \(address)" }

    func refreshHistory() {
        let folders = (try? FileManager.default.contentsOfDirectory(at: runs, includingPropertiesForKeys: nil,
                                                                   options: .skipsHiddenFiles)) ?? []
        history = folders.sorted { $0.lastPathComponent > $1.lastPathComponent }.compactMap(ResultItem.read)
    }

    func reset() {
        result = nil
        folder = nil
        publication = nil
        progress = nil
        stage = ""
    }

    func disconnect() {
        connected = [:]
        revision = nil
        rooms = []
        roomID = ""
        reset()
    }

    func pick(_ url: URL, demo: Bool = false) {
        guard !busy else { return }
        guard url.isFileURL, url.pathExtension.lowercased() == "iroomscan" else {
            failure = "请选择 iPhone 导出的 .iroomscan 文件。"
            return
        }
        reset()
        tab = .local
        archive = url
        steps = demo ? 100 : 30000
    }

    func choose() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "iroomscan") ?? .data]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url { pick(url) }
    }

    func connect() {
        disconnect()
        connected = ["address": address.trimmingCharacters(in: .whitespacesAndNewlines),
                     "code": code.trimmingCharacters(in: .whitespacesAndNewlines)]
        run("rooms", connected)
    }

    func reconstruct(reopen: URL? = nil) {
        var request: [String: Any] = [:]
        if tab == .local, let archive {
            request["archive"] = archive.path
        } else if tab == .remote, let revision, let room {
            request = connected
            request["room"] = room.id
            request["revision"] = revision
        } else { return }
        reset()
        request["steps"] = steps
        if let reopen {
            folder = reopen
            request["folder"] = reopen.path
        }
        run(reopen == nil ? "train" : "reopen", request)
    }

    func loadJob() {
        let panel = NSOpenPanel()
        panel.directoryURL = runs
        panel.allowedContentTypes = [.json]
        if panel.runModal() == .OK, let file = panel.url, file.lastPathComponent == "job.json" {
            reconstruct(reopen: file.deletingLastPathComponent())
        }
    }

    func publish() {
        guard var request = publication, let result else { return }
        request["folder"] = result.id.path
        request["confirm"] = true
        request["replace"] = room?.splat != nil
        run("publish", request)
    }

    func toggleShare() {
        if sharingStarted {
            server?.stop()
            return
        }
        do {
            sharingStarted = true
            server = try Engine(["action": "share"], event: { [weak self] item in
                if item.stage == "sharing" { self?.sharing = item }
            }, finished: { [weak self] error in
                self?.sharingStarted = false
                self?.sharing = nil
                self?.server = nil
                if let error { self?.failure = error }
            })
        } catch {
            sharingStarted = false
            failure = error.localizedDescription
        }
    }

    func stop() {
        task?.stop()
        stage = "正在停止…"
    }

    func shutdown() {
        task?.stop()
        server?.stop()
    }

    private func run(_ operation: String, _ params: [String: Any]) {
        guard !busy else { return }
        action = operation
        progress = nil
        started = Date()
        stage = ["rooms": "正在读取房间", "publish": "正在核对房间版本",
                 "reopen": "正在验证已有结果"][operation] ?? "准备重建"
        var request = params
        request["action"] = operation
        do {
            task = try Engine(request, event: { [weak self] item in
                self?.handle(item, params)
            }, finished: { [weak self] error in
                guard let self else { return }
                task = nil
                action = ""
                if let error {
                    failure = error
                    stage = "操作未完成"
                }
                refreshHistory()
            })
        } catch {
            action = ""
            failure = error.localizedDescription
        }
    }

    private func handle(_ event: StudioEvent, _ params: [String: Any]) {
        switch event.stage {
        case "rooms":
            rooms = event.rooms ?? []
            roomID = rooms.first?.id ?? ""
            revision = event.revision
            stage = rooms.isEmpty ? "没有可重建的扫描" : ""
        case "folder":
            folder = event.path.map { URL(fileURLWithPath: $0) }
        case "copy": stage = "正在校验扫描文件"
        case "download":
            stage = "正在下载采集包"
            if let received = event.received, let total = event.total, total > 0 {
                progress = Double(received) / Double(total)
            }
        case "prepare":
            stage = "正在核对照片、深度和相机标定"
            progress = nil
        case "train":
            stage = "正在重建 · \(event.frames ?? 0) 帧"
            if let i = event.iteration, let total = event.steps, total > 0 {
                progress = Double(i) / Double(total)
                stage += " · \(i) / \(total) 步"
            }
        case "convert":
            stage = "正在导出和验证实景"
            progress = nil
        case "complete", "published":
            if let folder { result = ResultItem.read(folder) }
            publication = event.stage == "complete" && params["address"] != nil ? params : nil
            progress = 1
            stage = event.stage == "published" ? "已发布到房间" : "重建完成"
        case "publishing": stage = "正在发布并回读校验"
        case "cancelled": stage = "已取消，已生成的文件保留在任务目录"
        default: break
        }
    }
}
