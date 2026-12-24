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
        try await decoded(session.data(for: request("state")))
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

    func download(_ id: String, ext: String) async throws -> URL {
        let (file, response) = try await session.download(for: request("media/\(id)"))
        guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw Notice("无法下载附件") }
        let target = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + "." + ext)
        try FileManager.default.moveItem(at: file, to: target)
        return target
    }

    func model(_ id: String) async throws -> URL {
        try await download(id, ext: "usdz")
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

    func pair(_ address: String, code: String) async throws {
        let api = try Service(address: address, code: code)
        let data = try await api.state()
        service = api
        state = data
    }

    func unpair() {
        for url in models.values { try? FileManager.default.removeItem(at: url) }
        for url in floorAOs.values { try? FileManager.default.removeItem(at: url) }
        for url in textures.values { try? FileManager.default.removeItem(at: url) }
        for url in splats.values { try? FileManager.default.removeItem(at: url) }
        models = [:]
        floorAOs = [:]
        textures = [:]
        splats = [:]
        example = nil
        service = nil
        state = nil
    }

    func refresh() async throws {
        guard let service else { return }
        let data = try await service.state()
        if data.revision >= state?.revision ?? 0 { state = data }
    }

    func loadExample() async throws {
        guard let service, example == nil else { return }
        example = try await service.example()
    }

    func loadModels(_ rooms: [Room]) async throws {
        guard let service else { return }
        for f in rooms.flatMap(\.furniture) {
            for id in [f.model, f.generatedUsdz].compactMap({ $0 }) where models[id] == nil {
                try Task.checkCancellation()
                models[id] = try await service.model(id)
            }
        }
        for id in rooms.compactMap(\.floorAO) where floorAOs[id] == nil {
            try Task.checkCancellation()
            floorAOs[id] = try await service.download(id, ext: "png")
        }
        let texIDs = rooms.flatMap { r in
            [r.floorTexture].compactMap({ $0 })
                + r.surfaces.compactMap(\.texture)
                + r.furniture.compactMap(\.frontTexture)
        }
        for id in texIDs where textures[id] == nil {
            try Task.checkCancellation()
            textures[id] = try await service.download(id, ext: "jpg")
        }
        for id in rooms.compactMap(\.splat) where splats[id] == nil {
            try Task.checkCancellation()
            splats[id] = try await service.download(id, ext: "splat")
        }
    }

    func update(_ action: String, _ fields: [String: Any], revision: Int) async throws {
        guard let service else { throw Notice("请先配对") }
        var body = fields
        body["revision"] = revision
        let result: HomeState = try await service.post(action, body)
        if result.revision >= state?.revision ?? 0 { state = result }
    }

    func exportScan(_ room: Room) async throws -> URL {
        guard let id = room.frames, let service else { throw Notice("未找到高清采集包") }
        let url = try await service.download(id, ext: "zip")
        defer { try? FileManager.default.removeItem(at: url) }
        return try await Task.detached(priority: .utility) {
            try ScanExport.write(url, name: room.name)
        }.value
    }

    func syncScan() async throws {
        guard let service, let state, !pending.isEmpty else { return }
        var media: [URL: String] = [:]
        var tempFolders: [URL] = []
        func save(_ file: URL, _ ext: String) async throws -> String {
            if let existing = media[file] { return existing }
            let id = try await service.upload(file, ext: ext)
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
                floorAOs[id] = aoURL
            }
            if let floorURL = baked.floorTextureURL {
                let id = try await save(floorURL, "jpg")
                room.floorTexture = id
                textures[id] = floorURL
            }
            for i in room.surfaces.indices {
                let sid = room.surfaces[i].id
                if let url = baked.wallTextureURLs[sid] {
                    let id = try await save(url, "jpg")
                    room.surfaces[i].texture = id
                    textures[id] = url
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
                    textures[id] = url
                }
            }
            if let zipURL = baked.framesArchiveURL {
                room.frames = try await save(zipURL, "zip")
            } else if !keyframes.isEmpty {
                throw CocoaError(.fileWriteUnknown)
            }
            rooms.append(room)
        }
        try await update("rooms", ["rooms": rooms.jsonObject()], revision: state.revision)
        // 清理已上传的关键帧临时目录（不影响系统相册；将已烘焙的贴图和 AO 保留在临时缓存供即刻漫游）。
        let kfFolders = Set(pending.flatMap(\.keyframes).map { $0.file.deletingLastPathComponent() })
        for folder in kfFolders { try? FileManager.default.removeItem(at: folder) }
        // 刷新状态前先确保本地 textures/floorAOs 字典里的 URL 仍然存在。
        for url in media.keys where !url.lastPathComponent.hasPrefix("wall-")
            && !url.lastPathComponent.hasPrefix("front-")
            && url.lastPathComponent != "floorTexture.jpg"
            && url.lastPathComponent != "floorAO.png" {
            try? FileManager.default.removeItem(at: url)
        }
        pending = []
    }
}
