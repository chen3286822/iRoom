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

    struct LegacyUnsupported: Error {}

    func mediaIds() async throws -> Set<String> {
        struct Response: Decodable { var ids: [String] }
        var req = request("media-ids")
        req.timeoutInterval = 15
        let pair = try await session.data(for: req)
        if let http = pair.1 as? HTTPURLResponse, http.statusCode == 404 {
            throw LegacyUnsupported()
        }
        let result: Response = try decoded(pair)
        return Set(result.ids)
    }

    func upload(_ file: URL, ext: String, id: String? = nil) async throws -> String {
        struct Media: Decodable { var id: String }
        var items = [URLQueryItem(name: "ext", value: ext)]
        if let id { items.append(URLQueryItem(name: "id", value: id)) }
        var req = request("media", query: items)
        req.httpMethod = "POST"
        if ext == "zip" || ext == "splat" { req.timeoutInterval = 600 }
        let media: Media = try await decoded(session.upload(for: req, fromFile: file))
        return media.id
    }

    func sync(rooms: [Room], layouts: [Layout], deletedRooms: [String: String]) async throws -> HomeState {
        try await post("sync", [
            "rooms": try rooms.jsonObject(),
            "layouts": try layouts.jsonObject(),
            "deletedRooms": deletedRooms
        ])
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
    let nodeId: String?
    let role: String?

    var roleLabel: String {
        role == "nas" ? "NAS" : "Studio"
    }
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

    private static func isPrivateLAN(_ ip: String) -> Bool {
        if ip.hasPrefix("192.168.") || ip.hasPrefix("10.") { return true }
        if ip.hasPrefix("172.") {
            let parts = ip.split(separator: ".")
            if parts.count >= 2, let second = Int(parts[1]), (16...31).contains(second) { return true }
        }
        return false
    }

    private static func ipv4Address(from addresses: [Data]?) -> String? {
        guard let addresses else { return nil }
        var candidates: [String] = []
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
                candidates.append(ip)
            }
        }
        return candidates.first(where: isPrivateLAN) ?? candidates.first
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
        let txtData = sender.txtRecordData()
        Task { @MainActor in
            guard port > 0, let ip = Self.ipv4Address(from: addrs) else { return }
            var nodeId: String? = nil
            var role: String? = nil
            if let txtData {
                let dict = NetService.dictionary(fromTXTRecord: txtData)
                if let d = dict["id"], let s = String(data: d, encoding: .utf8), !s.isEmpty { nodeId = s }
                if let d = dict["role"], let s = String(data: d, encoding: .utf8), !s.isEmpty { role = s }
            }
            let item = DiscoveredStudio(id: name, name: name, address: "http://\(ip):\(port)", nodeId: nodeId, role: role)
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

    @Published private(set) var pairedNodes: [PairedNode] = []
    @Published private(set) var activeNode: PairedNode?
    @Published private(set) var address: String?
    @Published private(set) var online = false
    @Published private(set) var busy = false
    @Published var status = ""
    @Published private(set) var waiting = 0
    @Published var received: Int64 = 0
    @Published var total: Int64 = 0
    @Published var transferLabel = ""
    private var disk = LocalHome()
    private var folder = LocalHome.unifiedFolder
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
    func canDelete(_ room: Room) -> Bool { !busy }
    private var localFiles: URL { (isTest ? testFolder : MediaCache.root).appendingPathComponent("captures") }
    var paired: Bool { service != nil }
    var hasPairedNodes: Bool { !pairedNodes.isEmpty }
    var transferring: Bool { !transferLabel.isEmpty }

    private let monitor = NWPathMonitor()
    private var retry: Task<Void, Never>?
    private var networkWasDown = false
    private var autoConnecting = false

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
            LocalHome.migrateLegacyFoldersIfNeeded()
            folder = LocalHome.unifiedFolder
            let store = try PairingStore.read()
            pairedNodes = store.nodes
            if let active = store.activeNode, let api = try? Service(address: active.address, code: active.code) {
                activeNode = active
                service = api
                address = active.address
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

    func pair(_ address: String, code: String, includeLocal: Bool = true) async throws {
        guard !busy, pending.isEmpty, downloads.isEmpty else { throw Notice("请等当前操作完成") }
        busy = true
        defer { busy = false }
        let name = address.trimmingCharacters(in: .whitespacesAndNewlines).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let api = try Service(address: name, code: code)
        let data = try await api.state()
        let nodeId = data.nodeId ?? MediaCache.fingerprint(Data(name.utf8))
        let nodeName = data.nodeName ?? URL(string: name)?.host ?? name
        let node = PairedNode(id: nodeId, name: nodeName, address: name, code: code,
                              role: data.role ?? "studio", lastConnected: Date())
        if !isTest {
            var store = (try? PairingStore.read()) ?? PairingStore()
            store.upsert(node, activate: true)
            try store.save()
            pairedNodes = store.nodes
        }
        activeNode = node
        service = api
        self.address = name
        online = true
        if isTest {
            folder = testFolder
        } else {
            folder = LocalHome.unifiedFolder
        }
        do {
            try await synchronize(api)
            var stamped = disk
            stamped.lastSync = Date()
            try commit(stamped)
            status = "已连接 \(node.name)"
        } catch {
            online = false
            status = "已记住 \(node.name)，但首次同步未完成：\(error.localizedDescription)"
            throw error
        }
    }

    func switchToNode(_ node: PairedNode) async throws {
        try await pair(node.address, code: node.code, includeLocal: true)
    }

    func forgetNode(_ id: String) throws {
        guard !busy, downloads.isEmpty, pending.isEmpty else { throw Notice("请等当前操作完成") }
        if !isTest {
            var store = (try? PairingStore.read()) ?? PairingStore()
            store.remove(id: id)
            try store.save()
            pairedNodes = store.nodes
            if activeNode?.id == id {
                if let next = store.activeNode, let api = try? Service(address: next.address, code: next.code) {
                    activeNode = next
                    service = api
                    address = next.address
                } else {
                    activeNode = nil
                    service = nil
                    address = nil
                }
                online = false
            }
        }
        status = paired ? "已切换设备，待连接" : "仅本机（所有房间已保留）"
    }

    func unpair() throws {
        guard !busy, downloads.isEmpty, pending.isEmpty else { throw Notice("请等当前操作完成") }
        if !isTest {
            var store = (try? PairingStore.read()) ?? PairingStore()
            store.activeId = nil
            try? store.save()
            pairedNodes = store.nodes
        }
        activeNode = nil
        service = nil
        address = nil
        online = false
        status = "已断开连接（本机房间与配对记录均已保留）"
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
            return try await api.download(id, to: file) { [weak owner = self] bytes, size, verified in
                Task { @MainActor in
                    guard let owner, owner.transferID == token else { return }
                    if owner.total == 0 { owner.transferLabel = label + (bytes > 0 ? " · 续传" : " · 下载") }
                    if !verified { owner.legacyServer = true }
                    owner.total = size
                    owner.received = bytes
                    if bytes == size { owner.transferLabel = label + " · 校验" }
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
        let dest = MediaCache.file(folder, id: remote, ext: ext)
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: dest.path) {
            do { try FileManager.default.linkItem(at: file, to: dest) }
            catch { try? FileManager.default.copyItem(at: file, to: dest) }
            let srcSha = file.appendingPathExtension("sha256")
            let dstSha = dest.appendingPathExtension("sha256")
            if !FileManager.default.fileExists(atPath: dstSha.path) {
                do { try FileManager.default.linkItem(at: srcSha, to: dstSha) }
                catch { try? FileManager.default.copyItem(at: srcSha, to: dstSha) }
            }
        }
        return remote
    }

    private func findLocalMediaFile(id: String, ext: String) -> (URL, String)? {
        let exts = ext == "splat" ? ["splat", "ply"] : [ext]
        for candidateExt in exts {
            let cached = MediaCache.file(folder, id: id, ext: candidateExt)
            if MediaCache.verified(cached) { return (cached, candidateExt) }
            if let originalLocalId = disk.uploads.first(where: { $0.value == id })?.key {
                let raw = MediaCache.file(localFiles, id: originalLocalId, ext: candidateExt)
                if MediaCache.verified(raw) { return (raw, candidateExt) }
            }
        }
        return nil
    }

    private func synchronize(_ api: Service) async throws {
        var remote = try await api.state()
        online = true
        let remoteMediaResult: Set<String>?
        do {
            remoteMediaResult = try await api.mediaIds()
        } catch is Service.LegacyUnsupported {
            remoteMediaResult = nil
        }
        if var remoteMedia = remoteMediaResult {
            // Modern bidirectional multi-node sync path (iPhone <-> Mac/Windows Studio <-> optional NAS)
            var currentRooms = disk.home.rooms
            var promoted = false
            for i in currentRooms.indices {
                if currentRooms[i].updatedAt == nil {
                    currentRooms[i].updatedAt = LocalHome.isoNow()
                }
                let before = currentRooms[i]
                try await currentRooms[i].resolveMedia { id, ext in
                    if id.hasPrefix("local_") {
                        let alreadyMapped = self.disk.uploads[id] != nil
                        let resolved = try await self.uploadLocal(id, ext: ext)
                        if !alreadyMapped { remoteMedia.insert(resolved) }
                        return resolved
                    }
                    return id
                }
                if currentRooms[i] != before { promoted = true }
            }
            if promoted {
                var staged = disk
                staged.home.rooms = currentRooms
                try commit(staged)
            }

            // Upload any canonical media (including scans and splats from another Studio) missing on this peer.
            var outgoingRooms: [Room] = []
            for room in disk.home.rooms {
                var copy = room
                try await copy.mapMedia { id, ext in
                    if remoteMedia.contains(id) { return id }
                    if let (file, actualExt) = self.findLocalMediaFile(id: id, ext: ext) {
                        self.status = "正在同步附件到 \(remote.nodeName ?? "Studio")…"
                        let uploaded = try await api.upload(file, ext: actualExt, id: id)
                        remoteMedia.insert(uploaded)
                        return uploaded
                    }
                    return nil
                }
                outgoingRooms.append(copy)
            }

            status = "正在双向同步家庭状态…"
            let merged = try await api.sync(
                rooms: outgoingRooms,
                layouts: disk.home.layouts,
                deletedRooms: disk.deletedRooms ?? [:]
            )
            var next = disk
            next.submittedRooms = nil
            next.originals = [:]
            next.mergeBidirectional(merged)
            try commit(next)

            if !isTest, var node = activeNode {
                node.name = merged.nodeName ?? node.name
                node.role = merged.role ?? node.role
                if let rid = merged.nodeId, !rid.isEmpty { node.id = rid }
                node.lastConnected = Date()
                var store = (try? PairingStore.read()) ?? PairingStore()
                store.upsert(node, activate: true)
                try? store.save()
                pairedNodes = store.nodes
                activeNode = node
            }
            return
        }

        // Legacy server fallback (servers without /api/media-ids and /api/sync)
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
        guard !isTest, !online, !busy, !autoConnecting, pending.isEmpty, !pairedNodes.isEmpty, !studios.isEmpty else { return }
        autoConnecting = true
        defer { autoConnecting = false }
        if paired {
            await reconnect()
            if online { return }
        }
        // Build prioritized candidates: exact nodeId match -> exact address match -> saved credentials fallback.
        var pairs: [(PairedNode, DiscoveredStudio)] = []
        for studio in studios {
            if let sid = studio.nodeId, let match = pairedNodes.first(where: { $0.id == sid }) {
                pairs.append((match, studio))
            }
        }
        for studio in studios {
            if let match = pairedNodes.first(where: { $0.address == studio.address }) {
                pairs.append((match, studio))
            }
        }
        for node in pairedNodes {
            for studio in studios {
                pairs.append((node, studio))
            }
        }
        var tried = Set<String>()
        for (node, studio) in pairs {
            let key = "\(studio.address)|\(node.code)"
            guard tried.insert(key).inserted else { continue }
            guard let api = try? Service(address: studio.address, code: node.code),
                  let remote = try? await api.state() else { continue }
            var updated = node
            if let remoteId = remote.nodeId, !remoteId.isEmpty { updated.id = remoteId }
            updated.name = remote.nodeName ?? studio.name
            updated.address = studio.address
            updated.role = remote.role ?? studio.role ?? node.role
            updated.lastConnected = Date()
            if var store = try? PairingStore.read() {
                store.upsert(updated, activate: true)
                try? store.save()
                pairedNodes = store.nodes
            }
            activeNode = updated
            service = api
            address = studio.address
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
            var edited = try JSONDecoder().decode(Room.self, from: JSONSerialization.data(withJSONObject: value))
            var next = disk
            guard let i = next.home.rooms.firstIndex(where: { $0.id == edited.id }) else { throw Notice("未找到房间") }
            guard next.home.rooms[i].group == edited.group else { throw Notice("房间分组已变化，请重新打开") }
            if !next.groups.contains(edited.group), next.originals[edited.id] == nil {
                next.originals[edited.id] = next.home.rooms[i]
            }
            guard next.submittedRooms?[edited.id] == nil else {
                throw Notice("上次上传结果未确认，请先刷新再编辑")
            }
            edited.updatedAt = LocalHome.isoNow()
            next.home.rooms[i] = edited
            try commit(next)
            if paired { Task { await self.reconnect() } }
            return
        }
        if action == "delete" || action == "rename" {
            var next = disk
            try next.edit(action, fields)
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
            room.updatedAt = LocalHome.isoNow()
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
