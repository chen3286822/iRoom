import Foundation
import Security

struct Pairing: Codable {
    let address: String
    let code: String

    private static var query: [String: Any] {
        [kSecClass as String: kSecClassGenericPassword,
         kSecAttrService as String: "local.iroom.Twin.sync",
         kSecAttrAccount as String: "active"]
    }

    static func read() -> Pairing? {
        var q = query
        q[kSecReturnData as String] = true
        var value: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &value) == errSecSuccess,
              let data = value as? Data else { return nil }
        return try? JSONDecoder().decode(Self.self, from: data)
    }

    func save() throws {
        let fields: [String: Any] = [
            kSecValueData as String: try JSONEncoder().encode(self),
            kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        ]
        var result = SecItemUpdate(Self.query as CFDictionary, fields as CFDictionary)
        if result == errSecItemNotFound {
            result = SecItemAdd(Self.query.merging(fields) { _, value in value } as CFDictionary, nil)
        }
        guard result == errSecSuccess else { throw Notice("无法将配对信息存入钥匙串") }
    }

    static func clear() throws {
        let status = SecItemDelete(query as CFDictionary)
        guard status == errSecSuccess || status == errSecItemNotFound else { throw Notice("无法清除配对") }
    }
}

struct LocalHome: Codable {
    var home = HomeState(revision: 0, home: "我的家", floor: "一层", rooms: [], layouts: [], ai: false)
    var groups = Set<String>()
    var uploads = [String: String]()
    var originals = [String: Room]()
    var localPlans = [Layout]()

    static func folder(_ address: String?) -> URL {
        MediaCache.root.appendingPathComponent(address.map { MediaCache.fingerprint(Data($0.utf8)) } ?? "local")
    }

    static func read(_ folder: URL) throws -> LocalHome {
        let file = folder.appendingPathComponent("home.json")
        if !FileManager.default.fileExists(atPath: file.path) { return LocalHome() }
        return try JSONDecoder().decode(Self.self, from: Data(contentsOf: file))
    }

    func write(_ folder: URL) throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try JSONEncoder().encode(self).write(to: folder.appendingPathComponent("home.json"), options: .atomic)
    }

    var waiting: [Room] { home.rooms.filter { groups.contains($0.group) } }

    mutating func merge(_ remote: HomeState) throws {
        var combined = remote
        for group in groups {
            let batch = waiting.filter { $0.group == group }
            let matches = remote.rooms.filter { $0.group == group }
            if matches.isEmpty {
                combined.rooms.append(contentsOf: batch)
            } else {
                // An interrupted POST may already have committed this scan.
                guard batch.count == matches.count, batch.allSatisfy({ local in
                    matches.contains { $0.id == local.id && $0.raw == local.raw.flatMap { uploads[$0] } }
                }) else { throw Notice("同一组扫描已在另一端变更，本机副本已保留") }
                groups.remove(group)
            }
        }
        for id in originals.keys {
            guard let local = home.rooms.first(where: { $0.id == id }),
                  let i = combined.rooms.firstIndex(where: { $0.id == id }) else {
                throw Notice("离线编辑的房间已被移除，本机修改已保留")
            }
            if combined.rooms[i] == local { originals[id] = nil }
            else { combined.rooms[i] = local }
        }
        combined.layouts.insert(contentsOf: localPlans.filter { p in combined.rooms.contains { $0.id == p.roomId } }, at: 0)
        home = combined
    }

    func search(_ query: String, in data: HomeState) -> [Hit] {
        let cleaned = query.replacingOccurrences(of: "^(请问|帮我|我想|找一下|找|我的)+|(?:放在|放|在)?(?:哪里|哪儿|哪)(?:呢|了|啊)?[？?]?$",
                                                 with: "", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return [] }
        var hits = [Hit]()
        for room in data.rooms {
            for f in room.furniture {
                let base = [data.home, data.floor, room.name, f.name]
                func append(_ id: String, _ path: [String], _ labels: [String]) {
                    if labels.contains(where: { $0.localizedCaseInsensitiveContains(cleaned) }) {
                        hits.append(Hit(id: id, path: path.joined(separator: " › "), roomId: room.id, furnitureId: f.id))
                    }
                }
                append(f.id, base, [f.name] + f.aliases + f.attributes)
                for c in f.containers {
                    append(c.id, base + [c.name], [c.name])
                    for item in c.items {
                        append(item.id, base + [c.name, item.name], [item.name] + item.aliases)
                    }
                }
            }
        }
        return hits
    }
}

extension Room {
    // Only attachment fields are remapped. Never replace arbitrary strings in user data.
    mutating func resolveMedia(_ resolve: (String, String) async throws -> String) async throws {
        if let raw { self.raw = try await resolve(raw, "json") }
        if let usdz { self.usdz = try await resolve(usdz, "usdz") }
        if let structure { self.structure = try await resolve(structure, "usdz") }
        if let frames { self.frames = try await resolve(frames, "zip") }
        if let floorAO { self.floorAO = try await resolve(floorAO, "png") }
        if let floorTexture { self.floorTexture = try await resolve(floorTexture, "jpg") }
        for i in surfaces.indices {
            if let id = surfaces[i].texture { surfaces[i].texture = try await resolve(id, "jpg") }
        }
        for i in furniture.indices {
            if let id = furniture[i].photo { furniture[i].photo = try await resolve(id, "jpg") }
            if let id = furniture[i].frontTexture { furniture[i].frontTexture = try await resolve(id, "jpg") }
            if let id = furniture[i].model { furniture[i].model = try await resolve(id, "usdz") }
        }
    }
}
