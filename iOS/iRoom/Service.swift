import SwiftUI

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
              !code.isEmpty else { throw Notice("请填写完整的 Mac 地址和配对码") }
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

    func download(_ id: String, to file: URL, progress: @escaping @Sendable (Int64, Int64) -> Void) async throws -> URL {
        try await MediaTransfer(file: file, progress: progress).start(request("media/\(id)"))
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

@MainActor
final class Household: ObservableObject {
    @Published private(set) var state: HomeState?
    @Published private(set) var example: HomeState?
    @Published private(set) var models: [String: URL] = [:]
    @Published private(set) var floorAOs: [String: URL] = [:]
    @Published private(set) var textures: [String: URL] = [:]
    @Published private(set) var splats: [String: URL] = [:]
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
    private var isTest: Bool { ProcessInfo.processInfo.environment["IROOM_TEST_URL"] != nil }
    private var localFiles: URL { MediaCache.root.appendingPathComponent("captures") }
    var paired: Bool { service != nil }
    var transferring: Bool { !transferLabel.isEmpty }

    init() {
        do {
            if isTest { return }
            if let saved = Pairing.read() {
                service = try Service(address: saved.address, code: saved.code)
                address = saved.address
                folder = LocalHome.folder(saved.address)
            }
            let stored = try LocalHome.read(folder)
            publish(stored)
            status = paired ? "正在连接，先使用本机数据" : "仅本机"
        } catch {
            status = "本机数据读取失败，原文件已保留"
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
        models = [:]
        floorAOs = [:]
        textures = [:]
        splats = [:]
        transferID = nil
        transferLabel = ""
    }

    func pair(_ address: String, code: String, includeLocal: Bool = false) async throws {
        guard !busy, pending.isEmpty, !transferring else { throw Notice("请等当前操作完成") }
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
        guard !busy, !transferring, pending.isEmpty else { throw Notice("请等当前操作完成") }
        let local = try LocalHome.read(LocalHome.folder(nil))
        try Pairing.clear()
        resetMedia()
        service = nil
        address = nil
        online = false
        folder = LocalHome.folder(nil)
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

    private func attachment(_ id: String, ext: String, verify: Bool) async throws -> URL {
        let local = id.hasPrefix("local_")
        let file = MediaCache.file(local ? localFiles : folder, id: id, ext: ext)
        if let task = downloads[file] { return try await task.value }
        let api = service
        let token = UUID()
        let task = Task<URL, Error> {
            defer {
                if transferID == token { transferLabel = ""; transferID = nil }
            }
            if ext == "splat" {
                transferID = token
                transferLabel = "校验实景模型"
                total = 0
            }
            if await Task.detached(priority: .utility, operation: { MediaCache.verified(file) }).value {
                return file
            }
            guard !local, let api else { throw Notice("本机附件缺失或损坏") }
            if ext == "splat" { transferLabel = "下载实景模型" }
            return try await api.download(id, to: file) { [weak self] bytes, size in
                Task { @MainActor in
                    guard let self, self.transferID == token else { return }
                    self.total = size
                    self.received = bytes
                    if bytes == size { self.transferLabel = "校验实景模型" }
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
        var firstError: Error?
        for (id, ext) in list where seen.insert(id).inserted {
            guard folder == origin else { return }
            let existing = models[id] ?? floorAOs[id] ?? textures[id] ?? splats[id]
            if existing != nil && !verify { continue }
            do {
                let url = try await attachment(id, ext: ext, verify: verify)
                guard folder == origin else { return }
                switch ext {
                case "splat": splats[id] = url
                case "usdz": models[id] = url
                case "png": floorAOs[id] = url
                default: textures[id] = url
                }
            } catch {
                if firstError == nil { firstError = error }
                if !online && !id.hasPrefix("local_") { continue }
            }
        }
        if let firstError { throw firstError }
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
        let file = try await attachment(id, ext: ext, verify: true)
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
            remote = try await api.post("rooms", ["revision": remote.revision, "rooms": batch.jsonObject()])
            next = disk
            try next.merge(remote)
            try commit(next)
        }
        for (id, original) in disk.originals {
            guard let cloud = remote.rooms.first(where: { $0.id == id }),
                  var edited = disk.home.rooms.first(where: { $0.id == id }) else { throw Notice("房间已变更") }
            try await edited.resolveMedia(uploadLocal)
            if cloud != edited {
                guard cloud == original else { throw Notice("两端都已编辑「\(original.name)」，本机修改已保留，未覆盖服务器") }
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
        status = paired ? "正在同步家庭数据…" : "正在校验本地文件…"
        do {
            if let service { try await synchronize(service) }
            try await loadModels(disk.home.rooms, verify: true)
            status = paired ? "同步完成" : "本机数据已就绪"
        } catch {
            online = false
            status = "同步未完成，已保留本机数据"
            throw error
        }
    }

    func reconnect() async {
        guard paired, !busy, pending.isEmpty else { return }
        try? await refresh()
    }

    func update(_ action: String, _ fields: [String: Any], revision: Int) async throws {
        guard !busy, revision == disk.home.revision else { throw Notice("正在同步或数据已变化，请稍后再试") }
        if action == "room", let value = fields["room"] {
            let edited = try JSONDecoder().decode(Room.self, from: JSONSerialization.data(withJSONObject: value))
            var next = disk
            guard let i = next.home.rooms.firstIndex(where: { $0.id == edited.id }) else { throw Notice("未找到房间") }
            if !next.groups.contains(edited.group), next.originals[edited.id] == nil {
                next.originals[edited.id] = next.home.rooms[i]
            }
            next.home.rooms[i] = edited
            try commit(next)
            if paired { await reconnect() }
            return
        }
        if !paired || !online || waiting > 0 {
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
        let result: HomeState = try await service.post(action, body)
        var next = disk
        try next.merge(result)
        try commit(next)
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

            // 在 iPhone 端本地生成 3DGS 标准数据包（transforms.json + LiDAR points3d.ply + 高清防抖关键帧）
            let bakeFolder = FileManager.default.temporaryDirectory
                .appendingPathComponent("bake-" + UUID().uuidString)
            tempFolders.append(bakeFolder)
            let baseRoom = room
            let keyframes = scan.keyframes
            let points = scan.points
            let baked = await Task.detached(priority: .userInitiated) {
                TextureBaker.bake(room: baseRoom, keyframes: keyframes, points: points, into: bakeFolder)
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
