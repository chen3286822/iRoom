import SwiftUI
import Network

struct Notice: LocalizedError {
    var errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

struct Candidate: Decodable, Identifiable {
    let id = UUID()
    var name: String
    let aliases: [String]
    let attributes: [String]
    let confidence: Double
    var checked = false
    enum CodingKeys: CodingKey { case name, aliases, attributes, confidence }
}

struct Service {
    private let base: URL
    private let code: String
    private let session = URLSession(configuration: .ephemeral)

    init(address: String, code: String) throws {
        let address = address.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: address), ["http", "https"].contains(url.scheme),
              url.host != nil, url.user == nil, url.password == nil,
              url.query == nil, url.fragment == nil, ["", "/"].contains(url.path),
              !code.isEmpty else { throw Notice("请填写完整的服务地址和配对码") }
        base = url.appendingPathComponent("api")
        self.code = code
    }

    private func request(_ path: String, query: [URLQueryItem] = []) -> URLRequest {
        var url = base.appendingPathComponent(path)
        if !query.isEmpty { url.append(queryItems: query) }
        var req = URLRequest(url: url, timeoutInterval: 120)
        req.setValue("Bearer \(code)", forHTTPHeaderField: "Authorization")
        return req
    }

    private func decoded<T: Decodable>(_ pair: (Data, URLResponse)) throws -> T {
        if (pair.1 as? HTTPURLResponse)?.statusCode == 401 { throw Notice("配对码已失效，请重新配对") }
        guard (pair.1 as? HTTPURLResponse)?.statusCode == 200 else {
            let message = try? JSONDecoder().decode([String: String].self, from: pair.0)
            throw Notice(message?["error"] ?? "请求失败，请检查服务地址")
        }
        return try JSONDecoder().decode(T.self, from: pair.0)
    }

    func state() async throws -> HomeState {
        var req = request("state")
        req.timeoutInterval = 8
        return try await decoded(session.data(for: req))
    }

    func example() async throws -> HomeState {
        try await decoded(session.data(for: request("example")))
    }

    func search(_ query: String, example: Bool = false) async throws -> [Hit] {
        struct Results: Decodable { var hits: [Hit] }
        var items = [URLQueryItem(name: "q", value: query)]
        if example { items.append(URLQueryItem(name: "example", value: "1")) }
        let req = request("search", query: items)
        let result: Results = try await decoded(session.data(for: req))
        return result.hits
    }

    func post<T: Decodable>(_ path: String, _ body: [String: Any]) async throws -> T {
        var req = request(path)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: body)
        return try await decoded(session.data(for: req))
    }

    func upload(_ file: URL, ext: String) async throws -> String {
        struct Media: Decodable { var id: String }
        var req = request("media", query: [URLQueryItem(name: "ext", value: ext)])
        req.httpMethod = "POST"
        if ext == "zip" { req.timeoutInterval = 600 }
        let media: Media = try await decoded(session.upload(for: req, fromFile: file))
        return media.id
    }

    func download(_ id: String, to file: URL, progress: @escaping @Sendable (Int64, Int64, Bool) -> Void) async throws -> URL {
        let req = request("media/\(id)")
        do {
            return try await MediaTransfer(file: file, progress: progress).start(req)
        } catch MediaTransfer.Retry.fullDownload {
            return try await MediaTransfer(file: file, progress: progress).start(req)
        }
    }

    func recognize(photo: String, furniture: Bool) async throws -> [Candidate] {
        struct Response: Decodable { var candidates: [Candidate] }
        let response: Response = try await post("recognize", [
            "photo": photo, "kind": furniture ? "furniture" : "items", "consent": true
        ])
        return response.candidates
    }
}

extension Encodable {
    func jsonObject() throws -> Any {
        try JSONSerialization.jsonObject(with: JSONEncoder().encode(self))
    }
}

struct DiscoveredStudio: Identifiable, Equatable {
    let id: String
    let name: String
    let address: String
}

@MainActor
final class StudioDiscovery: NSObject, ObservableObject {
    @Published private(set) var studios: [DiscoveredStudio] = []
    private let browser = NetServiceBrowser()
    private var resolving: [NetService] = []
    private var started = false

    override init() {
        super.init()
        browser.delegate = self
    }

    func start() {
        guard !started else { return }
        started = true
        browser.searchForServices(ofType: "_iroom._tcp.", inDomain: "local.")
    }

    func stop() {
        guard started else { return }
        started = false
        browser.stop()
        for svc in resolving { svc.stop() }
        resolving.removeAll()
    }

    private static func ipv4Address(from addresses: [Data]?) -> String? {
        guard let addresses else { return nil }
        for data in addresses {
            var addr = sockaddr_storage()
            guard data.count >= MemoryLayout<sockaddr_in>.size else { continue }
            _ = withUnsafeMutableBytes(of: &addr) { data.copyBytes(to: $0, count: min($0.count, data.count)) }
            guard Int32(addr.ss_family) == AF_INET else { continue }
            var sin = withUnsafePointer(to: &addr) {
                $0.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { $0.pointee }
            }
            var buf = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
            guard inet_ntop(AF_INET, &sin.sin_addr, &buf, socklen_t(INET_ADDRSTRLEN)) != nil else { continue }
            let ip = String(cString: buf)
            if !ip.hasPrefix("127.") && !ip.hasPrefix("169.254.") {
                return ip
            }
        }
        return nil
    }
}

extension StudioDiscovery: NetServiceBrowserDelegate, NetServiceDelegate {
    nonisolated func netServiceBrowser(_ browser: NetServiceBrowser, didFind service: NetService, moreComing: Bool) {
        Task { @MainActor in
            if !self.resolving.contains(where: { $0.name == service.name }) {
                self.resolving.append(service)
            }
            service.delegate = self
            service.resolve(withTimeout: 5.0)
        }
    }

    nonisolated func netServiceBrowser(_ browser: NetServiceBrowser, didRemove service: NetService, moreComing: Bool) {
        Task { @MainActor in
            self.resolving.removeAll { $0.name == service.name }
            self.studios.removeAll { $0.id == service.name }
        }
    }

    nonisolated func netServiceDidResolveAddress(_ sender: NetService) {
        let name = sender.name
        let port = sender.port
        let addrs = sender.addresses
        Task { @MainActor in
            guard port > 0, let ip = Self.ipv4Address(from: addrs) else { return }
            let item = DiscoveredStudio(id: name, name: name, address: "http://\(ip):\(port)")
            if let i = self.studios.firstIndex(where: { $0.id == name }) {
                self.studios[i] = item
            } else {
                self.studios.append(item)
            }
        }
    }
}

@MainActor
final class Household: ObservableObject {
    @Published private(set) var state: HomeState?
    @Published private(set) var example: HomeState?
    @Published private(set) var models: [String: URL] = [:]
    @Published private(set) var floorAOs: [String: URL] = [:]
    @Published private(set) var textures: [String: URL] = [:]
    @Published private(set) var splats: [String: URL] = [:]
    @Published var readySplatRoomID: String?
    @Published private(set) var legacyServer = false
    @Published private(set) var fallbackRooms = Set<String>()
    @Published var pending: [ScannedRoom] = []
    private(set) var service: Service?

    @Published private(set) var address: String?
    @Published private(set) var online = false
    @Published private(set) var busy = false
    @Published var status = ""
    @Published private(set) var waiting = 0
    @Published var received: Int64 = 0
    @Published var total: Int64 = 0
    @Published var transferLabel = ""
    private var disk = LocalHome()
    private var folder = LocalHome.folder(nil)
    private var downloads = [URL: Task<URL, Error>]()
    private var transferID: UUID?
    private var transferFile: URL?
    private let testFolder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    var isTest: Bool {
        #if DEBUG && targetEnvironment(simulator)
        let env = ProcessInfo.processInfo.environment
        return env["IROOM_TEST_URL"] != nil || env["IROOM_TEST_OFFLINE"] != nil
        #elseif DEBUG
        // Device capture checks must never reconnect to the owner's paired home.
        return ProcessInfo.processInfo.environment["IROOM_TEST_OFFLINE"] == "1"
        #else
        return false
        #endif
    }
    var lastSync: Date? { disk.lastSync }
    var canManage: Bool { online && waiting == 0 && !busy }
    func canDelete(_ room: Room) -> Bool { canManage || (!busy && disk.groups.contains(room.group)) }
    private var localFiles: URL { (isTest ? testFolder : MediaCache.root).appendingPathComponent("captures") }
    var paired: Bool { service != nil }
    var transferring: Bool { !transferLabel.isEmpty }

    private let monitor = NWPathMonitor()
    private var retry: Task<Void, Never>?
    private var networkWasDown = false

    init() {
        restore()
        guard !isTest else { return }
        monitor.pathUpdateHandler = { [weak self] path in
            let available = path.status == .satisfied
            Task { @MainActor in self?.networkChanged(available) }
        }
        monitor.start(queue: DispatchQueue(label: "iRoom.network"))
    }

    deinit { monitor.cancel() }

    private func networkChanged(_ available: Bool) {
        retry?.cancel()
        guard available else {
            networkWasDown = true
            online = false
            if paired { status = "网络不可用，使用本机数据" }
            return
        }
        guard networkWasDown else { return }
        networkWasDown = false
        guard paired else { return }
        retry = Task { [weak self] in
            for delay in [2, 5, 15] {
                try? await Task.sleep(for: .seconds(delay))
                guard !Task.isCancelled, let self, self.paired, !self.online else { return }
                await self.reconnect()
            }
        }
    }

    func restore() {
        do {
            if isTest {
                folder = testFolder
                if ProcessInfo.processInfo.environment["IROOM_TEST_URL"] == nil { publish(LocalHome()) }
                return
            }
            if let saved = try Pairing.read() {
                service = try Service(address: saved.address, code: saved.code)
                address = saved.address
                folder = LocalHome.folder(saved.address)
            }
            let stored = try LocalHome.read(folder)
            publish(stored)
            status = paired ? "正在连接，先使用本机数据" : "仅本机"
        } catch {
            status = "本机数据读取失败，原文件已保留。\(error.localizedDescription)"
        }
    }

    private func publish(_ next: LocalHome) {
        disk = next
        waiting = next.groups.count + next.originals.count
        state = next.home
    }

    private func commit(_ next: LocalHome) throws {
        try next.write(folder)
        publish(next)
    }

    private func resetMedia() {
        retry?.cancel()
        models = [:]
        floorAOs = [:]
        textures = [:]
        splats = [:]
        fallbackRooms = []
        legacyServer = false
        transferID = nil
        transferLabel = ""
    }

    func cancelDownload() {
        if let transferFile { downloads[transferFile]?.cancel() }
    }

    func clearDownloads() async throws {
        guard paired, !busy, downloads.isEmpty, pending.isEmpty else {
            throw Notice("请先等待当前操作完成")
        }
        busy = true
        defer { busy = false }
        let origin = folder
        online = false
        resetMedia()
        try await Task.detached(priority: .utility) {
            try MediaCache.clearDownloads(in: origin)
        }.value
        var next = disk
        next.downloadedSplats = nil
        try commit(next)
        status = "已清除下载缓存。刷新可重新下载。"
    }

    func pair(_ address: String, code: String, includeLocal: Bool = false) async throws {
        guard !busy, pending.isEmpty, downloads.isEmpty else { throw Notice("请等当前操作完成") }
        busy = true
        defer { busy = false }
        let name = address.trimmingCharacters(in: .whitespacesAndNewlines).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let api = try Service(address: name, code: code)
        let data = try await api.state()
        let target = isTest ? FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString) : LocalHome.folder(name)
        var next = try LocalHome.read(target)
        try next.merge(data)
        if includeLocal && !paired {
            for room in disk.home.rooms where !next.home.rooms.contains(where: { $0.id == room.id }) {
                guard !data.rooms.contains(where: { $0.group == room.group }) else {
                    throw Notice("服务器已有同组扫描，未导入本机副本")
                }
                next.home.rooms.append(room)
                next.groups.insert(room.group)
            }
        }
        try next.write(target)
        if !isTest { try Pairing(address: name, code: code).save() }
        resetMedia()
        service = api
        self.address = name
        folder = target
        online = true
        publish(next)
        status = "已连接"
    }

    func unpair() throws {
        guard !busy, downloads.isEmpty, pending.isEmpty else { throw Notice("请等当前操作完成") }
        let target = isTest ? testFolder : LocalHome.folder(nil)
        let local = try LocalHome.read(target)
        if !isTest { try Pairing.clear() }
        resetMedia()
        service = nil
        address = nil
        online = false
        folder = target
        publish(local)
        status = "仅本机"
    }

    func loadExample() async throws {
        guard example == nil else { return }
        guard let url = Bundle.main.url(forResource: "ExampleHome", withExtension: "json") else {
            throw Notice("示例资源缺失")
        }
        example = try JSONDecoder().decode(HomeState.self, from: Data(contentsOf: url))
    }

    func search(_ query: String, example: Bool) async throws -> [Hit] {
        if let service, online, waiting == 0, !example,
           let hits = try? await service.search(query) { return hits }
        return disk.search(query, in: example ? self.example ?? disk.home : disk.home)
    }

    private func attachment(_ id: String, ext: String, label: String = "") async throws -> URL {
        let local = id.hasPrefix("local_")
        let file = MediaCache.file(local ? localFiles : folder, id: id, ext: ext)
        if let task = downloads[file] { return try await task.value }
        let api = service
        let token = UUID()
        let task = Task<URL, Error> {
            defer {
                if transferID == token { transferLabel = ""; transferID = nil; transferFile = nil }
            }
            if ext == "splat" {
                transferID = token
                transferFile = file
                transferLabel = label + " · 等待响应"
                received = 0
                total = 0
            }
            if await Task.detached(priority: .utility, operation: { MediaCache.verified(file) }).value {
                return file
            }
            try Task.checkCancellation()
            guard !local, let api else { throw Notice("本机附件缺失或损坏") }
            return try await api.download(id, to: file) { [weak self] bytes, size, verified in
                Task { @MainActor in
                    guard let self, self.transferID == token else { return }
                    if self.total == 0 { self.transferLabel = label + (bytes > 0 ? " · 续传" : " · 下载") }
                    if !verified { self.legacyServer = true }
                    self.total = size
                    self.received = bytes
                    if bytes == size { self.transferLabel = label + " · 校验" }
                }
            }
        }
        downloads[file] = task
        defer { downloads[file] = nil }
        return try await task.value
    }

    func loadModels(_ rooms: [Room], verify: Bool = false) async throws {
        let origin = folder
        var list: [(String, String)] = []
        for room in rooms {
            if let id = room.splat { list.append((id, "splat")) }
            if let id = room.floorAO { list.append((id, "png")) }
            for f in room.furniture {
                for id in [f.model, f.generatedUsdz].compactMap({ $0 }) { list.append((id, "usdz")) }
            }
            let photos = [room.floorTexture].compactMap { $0 } + room.surfaces.compactMap(\.texture) + room.furniture.compactMap(\.frontTexture)
            list += photos.map { ($0, "jpg") }
        }
        var seen = Set<String>()
        var missing: [(String, String)] = []
        func publishFile(_ url: URL?, _ id: String, _ ext: String) {
            switch ext {
            case "splat": splats[id] = url
            case "usdz": models[id] = url
            case "png": floorAOs[id] = url
            default: textures[id] = url
            }
        }
        func remember(_ id: String) throws {
            var next = disk
            var index = next.downloadedSplats ?? [:]
            for room in disk.home.rooms where room.splat == id {
                index[room.id] = id
                fallbackRooms.remove(room.name)
            }
            if index != next.downloadedSplats {
                next.downloadedSplats = index
                try commit(next)
            }
        }
        // Finish the local pass even if the first remote file is unavailable.
        for (id, ext) in list.sorted(by: { $0.1 != "splat" && $1.1 == "splat" })
            where seen.insert(id + "." + ext).inserted {
            guard folder == origin else { return }
            let file = MediaCache.file(id.hasPrefix("local_") ? localFiles : origin, id: id, ext: ext)
            let existing = models[id] ?? floorAOs[id] ?? textures[id] ?? splats[id]
            if existing == file && !verify { continue }
            let valid = await Task.detached(priority: .utility) { MediaCache.verified(file) }.value
            guard folder == origin else { return }
            if valid {
                publishFile(file, id, ext)
                if ext == "splat" { try remember(id) }
            } else {
                var fallback: URL?
                if ext == "splat", let room = rooms.first(where: { $0.splat == id }),
                   let prior = disk.downloadedSplats?[room.id], prior != id {
                    let old = MediaCache.file(origin, id: prior, ext: ext)
                    let usable = await Task.detached(priority: .utility) { MediaCache.verified(old) }.value
                    guard folder == origin else { return }
                    if usable {
                        fallback = old
                        fallbackRooms.insert(room.name)
                    }
                }
                publishFile(fallback, id, ext)
                missing.append((id, ext))
            }
        }
        guard online else { return }
        let modelsToFetch = missing.filter { $0.1 == "splat" }
        var index = 0
        for (id, ext) in modelsToFetch + missing.filter({ $0.1 != "splat" }) {
            guard folder == origin, online else { return }
            if ext == "splat" { index += 1 }
            let name = rooms.first { $0.splat == id }?.name ?? ""
            let label = "\(name)实景 \(index)/\(modelsToFetch.count)"
            let url = try await attachment(id, ext: ext, label: label)
            guard folder == origin else { return }
            publishFile(url, id, ext)
            if ext == "splat" { try remember(id) }
        }
    }

    func saveLocal(_ source: URL, ext: String) async throws -> String {
        let id = "local_" + UUID().uuidString
        let target = MediaCache.file(localFiles, id: id, ext: ext)
        try await Task.detached(priority: .utility) {
            try FileManager.default.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            try FileManager.default.copyItem(at: source, to: target)
            let hash = try MediaCache.digest(target)
            try hash.write(to: target.appendingPathExtension("sha256"), atomically: true, encoding: .utf8)
        }.value
        return id
    }

    private func uploadLocal(_ id: String, ext: String) async throws -> String {
        guard id.hasPrefix("local_"), let service else { return id }
        if let remote = disk.uploads[id] { return remote }
        let file = try await attachment(id, ext: ext)
        let remote = try await service.upload(file, ext: ext)
        var next = disk
        next.uploads[id] = remote
        try commit(next)
        if ["jpg", "png", "usdz"].contains(ext) {
            let dest = MediaCache.file(folder, id: remote, ext: ext)
            try? FileManager.default.linkItem(at: file, to: dest)
            try? FileManager.default.linkItem(at: file.appendingPathExtension("sha256"), to: dest.appendingPathExtension("sha256"))
        }
        return remote
    }

    private func synchronize(_ api: Service) async throws {
        var remote = try await api.state()
        online = true
        var next = disk
        try next.merge(remote)
        try commit(next)
        for group in disk.groups.sorted() {
            status = "正在同步本机扫描"
            var batch = disk.waiting.filter { $0.group == group }
            for i in batch.indices { try await batch[i].resolveMedia(uploadLocal) }
            next = disk
            var submitted = next.submittedRooms ?? [:]
            for room in batch { submitted[room.id] = room }
            next.submittedRooms = submitted
            try commit(next)
            remote = try await api.post("rooms", ["revision": remote.revision, "rooms": batch.jsonObject()])
            next = disk
            let saved = remote.rooms.filter { $0.group == group }
            guard Set(saved.map(\.id)) == Set(batch.map(\.id)) else {
                throw Notice("服务端返回的扫描组不完整，已保留本机副本")
            }
            next.groups.remove(group)
            for room in batch { next.submittedRooms?[room.id] = nil }
            try next.merge(remote)
            try commit(next)
        }
        for (id, original) in disk.originals {
            guard let cloud = remote.rooms.first(where: { $0.id == id }),
                  var edited = disk.home.rooms.first(where: { $0.id == id }) else { throw Notice("房间已变更") }
            try await edited.resolveMedia(uploadLocal)
            // A newly trained model is independent of inventory edits.
            var base = original
            if edited.splat == original.splat {
                base.splat = cloud.splat
                edited.splat = cloud.splat
            }
            if cloud.syncContent != edited.syncContent {
                guard cloud == base else { throw Notice("两端都已编辑「\(original.name)」，本机修改已保留，未覆盖服务器") }
                remote = try await api.post("room", ["revision": remote.revision, "room": edited.jsonObject()])
            }
            next = disk
            next.originals[id] = nil
            try next.merge(remote)
            try commit(next)
        }
    }

    func refresh() async throws {
        guard !busy else { return }
        busy = true
        defer { busy = false }
        let prevSplats = Dictionary(uniqueKeysWithValues: disk.home.rooms.map { ($0.id, $0.splat) })
        status = paired ? "正在同步家庭数据…" : "正在校验本地文件…"
        do {
            if let service {
                if !online { try await loadModels(disk.home.rooms) }
                try await synchronize(service)
            }
            try await loadModels(disk.home.rooms, verify: true)
            if paired {
                var next = disk
                next.lastSync = Date()
                try commit(next)
                for r in disk.home.rooms {
                    if let sid = r.splat, prevSplats[r.id] != sid, splats[sid] != nil {
                        readySplatRoomID = r.id
                    }
                }
            }
            status = paired ? "同步完成" : "本机数据已就绪"
        } catch {
            online = false
            if (error as? URLError)?.code == .cancelled || error is CancellationError {
                status = "下载已暂停。刷新可继续。"
                return
            }
            status = "同步未完成，已保留本机数据。\(error.localizedDescription)"
            throw error
        }
    }

    func reconnect() async {
        guard paired, !busy, pending.isEmpty else { return }
        try? await refresh()
    }

    func handleDiscoveredStudios(_ studios: [DiscoveredStudio]) async {
        guard !isTest, paired, !online, !busy, pending.isEmpty, !studios.isEmpty else { return }
        await reconnect()
        guard !online, let saved = try? Pairing.read() else { return }
        for studio in studios where studio.address != saved.address {
            guard let api = try? Service(address: studio.address, code: saved.code),
                  (try? await api.state()) != nil else { continue }
            try? Pairing(address: studio.address, code: saved.code).save()
            resetMedia()
            service = api
            address = studio.address
            folder = LocalHome.folder(studio.address)
            online = true
            try? await refresh()
            return
        }
    }

    func pollForUpdates() async {
        guard !isTest, paired, online, !busy, pending.isEmpty, let service else { return }
        guard let remote = try? await service.state() else {
            online = false
            return
        }
        if remote.revision != disk.home.revision {
            try? await refresh()
        }
    }

    func update(_ action: String, _ fields: [String: Any], revision: Int) async throws {
        guard !busy, revision == disk.home.revision else { throw Notice("正在同步或数据已变化，请稍后再试") }
        if action == "room", let value = fields["room"] {
            let edited = try JSONDecoder().decode(Room.self, from: JSONSerialization.data(withJSONObject: value))
            var next = disk
            guard let i = next.home.rooms.firstIndex(where: { $0.id == edited.id }) else { throw Notice("未找到房间") }
            guard next.home.rooms[i].group == edited.group else { throw Notice("房间分组已变化，请重新打开") }
            if !next.groups.contains(edited.group), next.originals[edited.id] == nil {
                next.originals[edited.id] = next.home.rooms[i]
            }
            guard next.submittedRooms?[edited.id] == nil else {
                throw Notice("上次上传结果未确认，请先刷新再编辑")
            }
            next.home.rooms[i] = edited
            try commit(next)
            if paired { Task { await self.reconnect() } }
            return
        }
        let localPlan = disk.localPlans.first { $0.id == (fields["layoutId"] as? String) }
        if !canManage || (localPlan != nil && action == "archive") {
            var next = disk
            try next.edit(action, fields)
            try commit(next)
            return
        }
        guard let service else { throw Notice("请先连接同步服务") }
        busy = true
        defer { busy = false }
        var body = fields
        body["revision"] = revision
        if let plan = localPlan, action == "apply" {
            // Validate and save on the server first. Persist the returned plan ID
            // before applying so a failed second POST can be retried from the list.
            let saved: HomeState = try await service.post("layout", [
                "revision": revision, "roomId": plan.roomId,
                "title": plan.title, "poses": try plan.poses.jsonObject()
            ])
            guard let remote = saved.layouts.first, remote.roomId == plan.roomId,
                  remote.poses == plan.poses else { throw Notice("服务端返回的方案与本机不一致") }
            var staged = disk
            staged.localPlans.removeAll { $0.id == plan.id }
            try staged.merge(saved)
            try commit(staged)
            body = ["layoutId": remote.id, "revision": saved.revision]
        }
        let result: HomeState = try await service.post(action, body)
        var next = disk
        try next.merge(result)
        try commit(next)
    }

    func exportScan(_ room: Room) async throws -> URL {
        guard !busy else { throw Notice("正在同步，请稍后重试") }
        guard let id = room.frames else { throw Notice("未找到高清采集包") }
        busy = true
        defer { busy = false }
        // A synced room carries a server ID, but its original may still be on this phone.
        let original = disk.uploads.first { $0.value == id }?.key
        let url: URL
        if let original, let file = try? await attachment(original, ext: "zip") {
            url = file
        } else {
            url = try await attachment(id, ext: "zip")
        }
        return try await Task.detached(priority: .utility) {
            try ScanExport.write(url, name: room.name)
        }.value
    }

    func syncScan() async throws {
        guard !busy, !pending.isEmpty else { throw Notice("正在同步，请稍后重试保存") }
        busy = true
        defer { busy = false }
        var media: [URL: String] = [:]
        var tempFolders: [URL] = []
        defer { for url in tempFolders { try? FileManager.default.removeItem(at: url) } }
        func save(_ file: URL, _ ext: String) async throws -> String {
            if let existing = media[file] { return existing }
            let id = try await saveLocal(file, ext: ext)
            media[file] = id
            return id
        }
        var rooms: [Room] = []
        for scan in pending {
            var room = scan.room
            room.raw = try await save(scan.raw, "json")
            room.usdz = try await save(scan.usdz, "usdz")
            if let url = scan.structure { room.structure = try await save(url, "usdz") }

            // 在 iPhone 端本地生成 RGB-D v2 采集包
            let bakeFolder = FileManager.default.temporaryDirectory
                .appendingPathComponent("bake-" + UUID().uuidString)
            tempFolders.append(bakeFolder)
            let baseRoom = room
            let motion = scan.motion
            let keyframes = scan.keyframes
            let points = scan.points
            let baked = await Task.detached(priority: .userInitiated) {
                TextureBaker.bake(room: baseRoom, motion: motion, keyframes: keyframes, points: points, into: bakeFolder)
            }.value

            room.appearance = baked.appearance
            if let aoURL = baked.floorAOURL {
                let id = try await save(aoURL, "png")
                room.floorAO = id
            }
            if let floorURL = baked.floorTextureURL {
                let id = try await save(floorURL, "jpg")
                room.floorTexture = id
            }
            for i in room.surfaces.indices {
                let sid = room.surfaces[i].id
                if let url = baked.wallTextureURLs[sid] {
                    let id = try await save(url, "jpg")
                    room.surfaces[i].texture = id
                }
            }
            for i in room.furniture.indices {
                let fid = room.furniture[i].id
                if let asset = baked.furnitureAssets[fid] {
                    room.furniture[i].asset = asset
                    room.furniture[i].assetYaw = 0
                }
                if let url = baked.furniturePhotoURLs[fid] {
                    room.furniture[i].photo = try await save(url, "jpg")
                }
                if let url = baked.furnitureFrontTextureURLs[fid] {
                    let id = try await save(url, "jpg")
                    room.furniture[i].frontTexture = id
                }
            }
            if let zipURL = baked.framesArchiveURL {
                room.frames = try await save(zipURL, "zip")
            } else if !keyframes.isEmpty {
                throw CocoaError(.fileWriteUnknown)
            }
            rooms.append(room)
        }
        var next = disk
        next.home.rooms += rooms
        next.groups.formUnion(rooms.map(\.group))
        try commit(next)
        let folders = Set(pending.flatMap(\.keyframes).map { $0.file.deletingLastPathComponent() })
        for folder in folders { try? FileManager.default.removeItem(at: folder) }
        pending = []
        status = paired ? "已存入本机，等待同步" : "已存入本机"
    }
}
