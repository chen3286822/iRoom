import SwiftUI
import UniformTypeIdentifiers

enum SourceTab: String, CaseIterable {
    case remote = "局域网手机", local = "本地文件", history = "重建记录"
    var icon: String {
        switch self {
        case .remote: "iphone.radiowaves.left.and.right"
        case .local: "folder"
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
    @Published var tab = SourceTab.remote
    @Published var archive: URL?
    @Published var address = ""
    @Published var code = ""
    @Published var rooms: [RoomChoice] = []
    @Published var allRooms: [RoomChoice] = []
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
    @Published var autoPublish = true
    @Published var localSyncRooms: [RoomChoice] = []
    @Published var localSyncRevision: Int?
    private var task: Engine?
    private var server: Engine?
    private var bonjour: NetService?
    private var poller: Task<Void, Never>?
    private var publication: [String: Any]?
    private var connected: [String: Any] = [:]
    private var pendingReloadAfterSync = false
    private var customSteps: Int?
    let runs = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("iRoomStudio/runs", isDirectory: true)

    var busy: Bool { !action.isEmpty }
    var canPublish: Bool { publication != nil && result != nil && !busy }
    var room: RoomChoice? { rooms.first { $0.id == roomID } }
    var ready: Bool { tab == .local ? archive != nil : room != nil }
    var publishTarget: String { "\(room?.name ?? "") · \(address)" }
    var localServerAddress: String? {
        guard let port = sharing?.port else { return nil }
        return "http://127.0.0.1:\(port)"
    }
    var isExternalPeer: Bool {
        let trimmed = address.trimmingCharacters(in: .whitespacesAndNewlines)
        return !trimmed.isEmpty && !trimmed.hasPrefix("http://127.0.0.1:")
    }
    var publishableRooms: [RoomChoice] {
        if !allRooms.isEmpty { return allRooms }
        return localSyncRooms
    }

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
        allRooms = []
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
        customSteps = demo ? 100 : nil
    }

    func choose() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "iroomscan") ?? .data]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url { pick(url) }
    }

    func connect() {
        disconnect()
        connected = ["address": address.trimmingCharacters(in: .whitespacesAndNewlines).trimmingCharacters(in: CharacterSet(charactersIn: "/")),
                     "code": code.trimmingCharacters(in: .whitespacesAndNewlines)]
        run("rooms", connected)
    }

    func syncPeer(reloadAfter: Bool = true) {
        let addr = address.trimmingCharacters(in: .whitespacesAndNewlines).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let token = code.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !addr.isEmpty, !token.isEmpty else {
            failure = "请填写对端 Studio 或 NAS 的服务地址与配对码。"
            return
        }
        guard !busy else { return }
        disconnect()
        address = addr
        code = token
        connected = ["address": addr, "code": token]
        pendingReloadAfterSync = reloadAfter
        run("sync-peer", connected)
    }

    func switchToLocalShare() {
        guard !busy, let localAddr = localServerAddress, let localCode = sharing?.code else { return }
        disconnect()
        address = localAddr
        code = localCode
        connected = ["address": localAddr, "code": localCode]
        Task { await pollLocalServer() }
    }

    func refreshRooms() {
        guard !busy else { return }
        if isExternalPeer {
            connect()
        } else {
            Task { await pollLocalServer() }
        }
    }

    func renameRoom(_ target: RoomChoice, to newName: String) {
        let trimmed = newName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.count <= 120 else {
            failure = "房间名称不能为空或超过 120 字。"
            return
        }
        guard trimmed != target.name else { return }
        guard !busy, !connected.isEmpty else { return }
        var request = connected
        request["room"] = target.id
        request["name"] = trimmed
        if let revision {
            request["revision"] = revision
        }
        run("rename", request)
    }

    func reconstruct(reopen: URL? = nil) {
        var request: [String: Any] = [:]
        if tab == .local, let archive {
            request["archive"] = archive.path
            if let customSteps {
                request["steps"] = customSteps
            }
        } else if tab == .remote, let revision, let room {
            request = connected
            request["room"] = room.id
            request["revision"] = revision
            if reopen == nil && autoPublish {
                request["auto_publish"] = true
            }
        } else { return }
        reset()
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

    func publishLocalResult(_ item: ResultItem, to targetRoom: RoomChoice) {
        guard !busy else { return }
        let targetAddr: String
        let targetCode: String
        let targetRev: Int
        if let rev = revision, !connected.isEmpty,
           let a = connected["address"] as? String, let c = connected["code"] as? String {
            targetAddr = a; targetCode = c; targetRev = rev
        } else if let a = localServerAddress, let c = sharing?.code, let rev = localSyncRevision {
            targetAddr = a; targetCode = c; targetRev = rev
        } else {
            failure = "请先开启局域网共享并连接手机同步房间。"
            return
        }
        let req: [String: Any] = [
            "address": targetAddr,
            "code": targetCode,
            "room": targetRoom.id,
            "revision": targetRev,
            "folder": item.id.path,
            "confirm": true,
            "replace": targetRoom.splat != nil,
        ]
        run("publish-local", req)
    }

    func startSharingIfNeeded() {
        guard !sharingStarted else { return }
        toggleShare()
    }

    func toggleShare(resetCode: Bool = false) {
        if sharingStarted && !resetCode {
            stopBonjourAndPoll()
            server?.stop()
            return
        }
        if resetCode {
            stopBonjourAndPoll()
            server?.stop()
            sharingStarted = false
            sharing = nil
            server = nil
        }
        do {
            sharingStarted = true
            var req: [String: Any] = ["action": "share"]
            if resetCode { req["reset_code"] = true }
            server = try Engine(req, event: { [weak self] item in
                guard let self else { return }
                if item.stage == "sharing" {
                    self.sharing = item
                    self.startBonjour(port: item.port ?? 8765, nodeId: item.node_id)
                    self.connectLocalShare(item)
                    self.startLocalPoller()
                }
            }, finished: { [weak self] error in
                guard let self else { return }
                self.stopBonjourAndPoll()
                self.sharingStarted = false
                self.sharing = nil
                self.server = nil
                if let error { self.failure = error }
            })
        } catch {
            sharingStarted = false
            failure = error.localizedDescription
        }
    }

    private func startBonjour(port: Int, nodeId: String?) {
        bonjour?.stop()
        let hostName = Host.current().localizedName ?? "iRoom Studio"
        let svc = NetService(domain: "local.", type: "_iroom._tcp.", name: hostName, port: Int32(port))
        var txt: [String: Data] = ["role": Data("studio".utf8)]
        if let nodeId, !nodeId.isEmpty {
            txt["id"] = Data(nodeId.utf8)
        }
        svc.setTXTRecord(NetService.data(fromTXTRecord: txt))
        svc.publish()
        bonjour = svc
    }

    private func stopBonjourAndPoll() {
        bonjour?.stop()
        bonjour = nil
        poller?.cancel()
        poller = nil
    }

    private func connectLocalShare(_ item: StudioEvent) {
        guard let code = item.code, let port = item.port else { return }
        let localAddr = "http://127.0.0.1:\(port)"
        if address.isEmpty || address.hasPrefix("http://127.0.0.1:") {
            address = localAddr
            self.code = code
            connected = ["address": localAddr, "code": code]
        }
    }

    private func startLocalPoller() {
        poller?.cancel()
        poller = Task { [weak self] in
            while !Task.isCancelled {
                await self?.pollLocalServer()
                try? await Task.sleep(for: .seconds(3))
            }
        }
    }

    private func pollLocalServer() async {
        guard let addr = localServerAddress, let code = sharing?.code,
              let url = URL(string: "\(addr)/api/state") else { return }
        var req = URLRequest(url: url, timeoutInterval: 2)
        req.setValue("Bearer \(code)", forHTTPHeaderField: "Authorization")
        guard let (data, resp) = try? await URLSession.shared.data(for: req),
              (resp as? HTTPURLResponse)?.statusCode == 200 else { return }
        struct StateResp: Decodable {
            let revision: Int
            let rooms: [RoomChoice]
        }
        guard let st = try? JSONDecoder().decode(StateResp.self, from: data) else { return }
        localSyncRevision = st.revision
        localSyncRooms = st.rooms
        if address == addr && self.code == code {
            let trainable = st.rooms.filter { $0.frames != nil }
            let changed = (revision != st.revision) || (rooms != trainable) || (allRooms != st.rooms)
            if changed {
                revision = st.revision
                allRooms = st.rooms
                rooms = trainable
                if !rooms.contains(where: { $0.id == roomID }) {
                    roomID = rooms.first?.id ?? ""
                }
                connected = ["address": addr, "code": code]
            }
        }
    }

    func stop() {
        task?.stop()
        stage = "正在停止…"
    }

    func shutdown() {
        stopBonjourAndPoll()
        task?.stop()
        server?.stop()
    }

    private func run(_ operation: String, _ params: [String: Any]) {
        guard !busy else { return }
        action = operation
        progress = nil
        started = Date()
        stage = ["rooms": "正在读取房间", "publish": "正在核对房间版本",
                 "reopen": "正在验证已有结果", "sync-peer": "正在与对端双向同步家庭状态",
                 "rename": "正在重命名房间"][operation] ?? "准备重建"
        var request = params
        request["action"] = operation
        do {
            task = try Engine(request, event: { [weak self] item in
                self?.handle(item, params)
            }, finished: { [weak self] error in
                guard let self else { return }
                let finishedAction = self.action
                let shouldReload = self.pendingReloadAfterSync
                self.pendingReloadAfterSync = false
                task = nil
                action = ""
                if let error {
                    failure = error
                    stage = "操作未完成"
                } else if finishedAction == "sync-peer" {
                    Task { await self.pollLocalServer() }
                    if shouldReload {
                        self.connect()
                    }
                } else if finishedAction == "rename" {
                    if self.isExternalPeer {
                        self.connect()
                    } else {
                        Task { await self.pollLocalServer() }
                    }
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
            allRooms = event.all_rooms ?? rooms
            roomID = rooms.first?.id ?? ""
            revision = event.revision
            stage = rooms.isEmpty ? "还没有收到手机同步的扫描" : ""
        case "folder":
            folder = event.path.map { URL(fileURLWithPath: $0) }
        case "copy": stage = "正在校验扫描文件"
        case "download":
            stage = "正在下载采集包"
            if let received = event.received, let total = event.total, total > 0 {
                progress = Double(received) / Double(total)
            }
        case "prepare":
            stage = event.message ?? "正在核对照片、深度和相机标定"
            progress = event.progress
        case "train":
            stage = "正在重建 · \(event.frames ?? 0) 帧"
            if let i = event.iteration, let total = event.steps, total > 0 {
                progress = Double(i) / Double(total)
                stage += " · \(i) / \(total) 步"
            } else {
                progress = nil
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
        case "syncing":
            if event.detail == "upload" {
                stage = "正在上传房间与实景到对端…"
            } else if event.detail == "download" {
                stage = "正在从对端拉取房间与实景…"
            } else {
                stage = "正在比对本机与对端家庭状态…"
            }
            progress = nil
        case "synced":
            let up = event.uploaded ?? 0
            let down = event.downloaded ?? 0
            let totalRooms = event.syncedRooms ?? 0
            let peer = event.peer_node ?? "对端"
            stage = "已与 \(peer) 完成双向同步（上传 \(up) / 下载 \(down)，共 \(totalRooms) 个房间）"
            progress = 1
        case "renamed":
            if let rev = event.revision { revision = rev }
            stage = event.name.map { "已重命名为「\($0)」" } ?? "已重命名"
        case "cancelled": stage = "已取消，已生成的文件保留在任务目录"
        default: break
        }
    }
}
