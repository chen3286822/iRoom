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

    static func read() throws -> Pairing? {
        var q = query
        q[kSecReturnData as String] = true
        var value: CFTypeRef?
        let result = SecItemCopyMatching(q as CFDictionary, &value)
        if result == errSecItemNotFound { return nil }
        guard result == errSecSuccess, let data = value as? Data else {
            throw Notice("无法读取配对信息，请解锁后重试")
        }
        return try JSONDecoder().decode(Self.self, from: data)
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
    var lastSync: Date?
    var downloadedSplats: [String: String]?
    var groups = Set<String>()
    var uploads = [String: String]()
    var submittedRooms: [String: Room]?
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
                for room in batch { submittedRooms?[room.id] = nil }
                combined.rooms.append(contentsOf: batch)
            } else {
                // An interrupted POST may already have committed this scan.
                guard batch.count == matches.count, batch.allSatisfy({ local in
                    guard var sent = submittedRooms?[local.id],
                          let received = matches.first(where: { $0.id == local.id }) else { return false }
                    sent.splat = received.splat
                    return sent.syncContent == received.syncContent
                }) else { throw Notice("同一组扫描已在另一端变更，本机副本已保留") }
                for room in batch { submittedRooms?[room.id] = nil }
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

    mutating func edit(_ action: String, _ fields: [String: Any]) throws {
        if ["layout", "archive", "apply"].contains(action) {
            try editLayout(action, fields)
            return
        }
        guard action == "delete", let id = fields["roomId"] as? String,
              let room = home.rooms.first(where: { $0.id == id }), groups.contains(room.group) else {
            throw Notice("此操作需要连接服务并完成同步")
        }
        guard submittedRooms?[id] == nil else { throw Notice("上次上传结果未确认，请先刷新再删除") }
        home.rooms.removeAll { $0.id == id }
        home.layouts.removeAll { $0.roomId == id }
        localPlans.removeAll { $0.roomId == id }
        if !home.rooms.contains(where: { $0.group == room.group }) { groups.remove(room.group) }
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
                    let fullPath = path.joined(separator: " › ")
                    if labels.contains(where: { $0.localizedCaseInsensitiveContains(cleaned) })
                        || fullPath.localizedCaseInsensitiveContains(cleaned) {
                        hits.append(Hit(id: id, path: fullPath, roomId: room.id, furnitureId: f.id))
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
    // The server stamps confirmedAt and normalizes names and material colors on POST.
    var syncContent: Room {
        var copy = self
        copy.name = name.trimmingCharacters(in: .whitespacesAndNewlines)
        copy.appearance?.floor?.tint = appearance?.floor?.tint?.lowercased()
        copy.appearance?.wall?.tint = appearance?.wall?.tint?.lowercased()
        copy.appearance?.ceiling?.tint = appearance?.ceiling?.tint?.lowercased()
        for i in furniture.indices {
            copy.furniture[i].name = furniture[i].name.trimmingCharacters(in: .whitespacesAndNewlines)
            for c in furniture[i].containers.indices {
                let container = furniture[i].containers[c]
                copy.furniture[i].containers[c].name = container.name.trimmingCharacters(in: .whitespacesAndNewlines)
                for j in container.items.indices {
                    var item = container.items[j]
                    item.name = item.name.trimmingCharacters(in: .whitespacesAndNewlines)
                    item.confirmedAt = nil
                    copy.furniture[i].containers[c].items[j] = item
                }
            }
        }
        return copy
    }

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
            for c in furniture[i].containers.indices {
                for j in furniture[i].containers[c].items.indices {
                    if let id = furniture[i].containers[c].items[j].photo {
                        furniture[i].containers[c].items[j].photo = try await resolve(id, "jpg")
                    }
                }
            }
            if let id = furniture[i].model { furniture[i].model = try await resolve(id, "usdz") }
        }
    }
}
