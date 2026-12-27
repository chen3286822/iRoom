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

struct PairedNode: Codable, Identifiable, Equatable {
    var id: String
    var name: String
    var address: String
    var code: String
    var role: String?
    var lastConnected: Date?

    var roleLabel: String {
        role == "nas" ? "NAS" : "Studio"
    }
}

struct PairingStore: Codable {
    var nodes: [PairedNode] = []
    var activeId: String?

    var activeNode: PairedNode? {
        guard let activeId else { return nil }
        return nodes.first(where: { $0.id == activeId })
    }

    private static var query: [String: Any] {
        [kSecClass as String: kSecClassGenericPassword,
         kSecAttrService as String: "local.iroom.Twin.sync",
         kSecAttrAccount as String: "nodes"]
    }

    static func read() throws -> PairingStore {
        var q = query
        q[kSecReturnData as String] = true
        var value: CFTypeRef?
        let result = SecItemCopyMatching(q as CFDictionary, &value)
        if result == errSecSuccess, let data = value as? Data {
            return try JSONDecoder().decode(Self.self, from: data)
        }
        if result != errSecItemNotFound {
            throw Notice("无法读取已配对设备，请解锁后重试")
        }
        // Migrate legacy single Pairing if present.
        if let legacy = try Pairing.read() {
            let host = URL(string: legacy.address)?.host ?? legacy.address
            let node = PairedNode(
                id: MediaCache.fingerprint(Data(legacy.address.utf8)),
                name: host,
                address: legacy.address,
                code: legacy.code,
                role: "studio",
                lastConnected: Date()
            )
            let store = PairingStore(nodes: [node], activeId: node.id)
            try? store.save()
            return store
        }
        return PairingStore()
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
        guard result == errSecSuccess else { throw Notice("无法将配对设备存入钥匙串") }
    }

    mutating func upsert(_ node: PairedNode, activate: Bool = true) {
        if let idx = nodes.firstIndex(where: { $0.id == node.id }) {
            nodes[idx] = node
        } else if let idx = nodes.firstIndex(where: { $0.address == node.address }) {
            nodes[idx] = node
        } else {
            nodes.insert(node, at: 0)
        }
        if activate { activeId = node.id }
    }

    mutating func remove(id: String) {
        nodes.removeAll { $0.id == id }
        if activeId == id { activeId = nodes.first?.id }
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
    var deletedRooms: [String: String]?

    static var unifiedFolder: URL {
        MediaCache.root.appendingPathComponent("home", isDirectory: true)
    }

    static func folder(_ address: String?) -> URL {
        unifiedFolder
    }

    static func isoNow() -> String {
        let fmt = ISO8601DateFormatter()
        fmt.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return fmt.string(from: Date())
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

    /// Non-destructively merges any legacy per-address or `local` home folders into the single unified `home` folder.
    static func migrateLegacyFoldersIfNeeded() {
        let fm = FileManager.default
        let target = unifiedFolder
        let marker = target.appendingPathComponent(".migrated_v2")
        if fm.fileExists(atPath: marker.path) { return }
        guard let entries = try? fm.contentsOfDirectory(at: MediaCache.root, includingPropertiesForKeys: [.isDirectoryKey], options: .skipsHiddenFiles) else {
            try? fm.createDirectory(at: target, withIntermediateDirectories: true)
            try? Data("ok".utf8).write(to: marker, options: .atomic)
            return
        }
        var legacySources: [(URL, LocalHome)] = []
        for entry in entries {
            let name = entry.lastPathComponent
            if name == "home" || name == "captures" { continue }
            guard (try? entry.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else { continue }
            let jsonURL = entry.appendingPathComponent("home.json")
            guard fm.fileExists(atPath: jsonURL.path),
                  let decoded = try? read(entry) else { continue }
            legacySources.append((entry, decoded))
        }
        try? fm.createDirectory(at: target, withIntermediateDirectories: true)
        if !legacySources.isEmpty {
            var unified = (try? read(target)) ?? LocalHome()
            // Sort newest first so the most recently synced legacy home wins timestamp ties.
            legacySources.sort { ($0.1.lastSync ?? .distantPast) > ($1.1.lastSync ?? .distantPast) }
            for (srcFolder, srcHome) in legacySources {
                unified.absorbLocal(srcHome)
                // Copy/hardlink cached media files into unified folder without touching legacy folders.
                if let files = try? fm.contentsOfDirectory(at: srcFolder, includingPropertiesForKeys: [.isRegularFileKey]) {
                    for file in files where file.lastPathComponent != "home.json" {
                        let dest = target.appendingPathComponent(file.lastPathComponent)
                        if fm.fileExists(atPath: dest.path) { continue }
                        do {
                            try fm.linkItem(at: file, to: dest)
                        } catch {
                            try? fm.copyItem(at: file, to: dest)
                        }
                    }
                }
            }
            try? unified.write(target)
        }
        try? Data("ok".utf8).write(to: marker, options: .atomic)
    }

    static func mergeRoom(_ local: Room, _ incoming: Room) -> Room {
        let locTs = local.updatedAt ?? ""
        let incTs = incoming.updatedAt ?? ""
        var merged = incTs > locTs ? incoming : local
        let other = incTs > locTs ? local : incoming

        if merged.raw == nil, let raw = other.raw { merged.raw = raw }
        if merged.usdz == nil, let usdz = other.usdz { merged.usdz = usdz }
        if merged.structure == nil, let structure = other.structure { merged.structure = structure }
        if merged.floorAO == nil, let floorAO = other.floorAO { merged.floorAO = floorAO }
        if merged.floorTexture == nil, let floorTexture = other.floorTexture { merged.floorTexture = floorTexture }
        if merged.frames == nil, let frames = other.frames {
            merged.frames = frames
        }

        let locSplat = local.splat
        let incSplat = incoming.splat
        let locSts = local.splatUpdatedAt ?? ""
        let incSts = incoming.splatUpdatedAt ?? ""
        if let ls = locSplat, let isplat = incSplat {
            if incSts > locSts {
                merged.splat = isplat
                merged.splatUpdatedAt = incoming.splatUpdatedAt
            } else {
                merged.splat = ls
                merged.splatUpdatedAt = local.splatUpdatedAt
            }
        } else if let isplat = incSplat {
            merged.splat = isplat
            merged.splatUpdatedAt = incoming.splatUpdatedAt
        } else if let ls = locSplat {
            merged.splat = ls
            merged.splatUpdatedAt = local.splatUpdatedAt
        }
        return merged
    }

    mutating func absorbLocal(_ other: LocalHome) {
        var mergedDeleted = deletedRooms ?? [:]
        for (rid, ts) in other.deletedRooms ?? [:] {
            if ts > (mergedDeleted[rid] ?? "") { mergedDeleted[rid] = ts }
        }
        deletedRooms = mergedDeleted.isEmpty ? nil : mergedDeleted

        var byId: [String: Room] = [:]
        var order: [String] = []
        for room in home.rooms where mergedDeleted[room.id] == nil {
            byId[room.id] = room
            order.append(room.id)
        }
        for room in other.home.rooms where mergedDeleted[room.id] == nil {
            if let existing = byId[room.id] {
                byId[room.id] = Self.mergeRoom(existing, room)
            } else {
                byId[room.id] = room
                order.append(room.id)
            }
        }
        home.rooms = order.compactMap { byId[$0] }

        var layoutsById: [String: Layout] = [:]
        var layoutOrder: [String] = []
        let validIds = Set(order)
        for plan in home.layouts + other.home.layouts where validIds.contains(plan.roomId) {
            if var cur = layoutsById[plan.id] {
                cur.applied = cur.applied || plan.applied
                cur.archived = cur.archived || plan.archived
                layoutsById[plan.id] = cur
            } else {
                layoutsById[plan.id] = plan
                layoutOrder.append(plan.id)
            }
        }
        home.layouts = layoutOrder.compactMap { layoutsById[$0] }

        groups.formUnion(other.groups.filter { g in home.rooms.contains { $0.group == g } })
        for (k, v) in other.uploads where uploads[k] == nil { uploads[k] = v }
        for (k, v) in other.originals where originals[k] == nil && validIds.contains(k) { originals[k] = v }
        for plan in other.localPlans where validIds.contains(plan.roomId) && !localPlans.contains(where: { $0.id == plan.id }) {
            localPlans.append(plan)
        }
        if let ds = other.downloadedSplats {
            var mergedSplats = downloadedSplats ?? [:]
            for (k, v) in ds where mergedSplats[k] == nil { mergedSplats[k] = v }
            downloadedSplats = mergedSplats
        }
        if let otherDate = other.lastSync, (lastSync == nil || otherDate > lastSync!) {
            lastSync = otherDate
        }
    }

    mutating func mergeBidirectional(_ remote: HomeState) {
        var mergedDeleted = deletedRooms ?? [:]
        for (rid, ts) in remote.deletedRooms ?? [:] {
            if ts > (mergedDeleted[rid] ?? "") { mergedDeleted[rid] = ts }
        }
        deletedRooms = mergedDeleted.isEmpty ? nil : mergedDeleted

        var byId: [String: Room] = [:]
        var order: [String] = []
        for room in home.rooms where mergedDeleted[room.id] == nil {
            byId[room.id] = room
            order.append(room.id)
        }
        for room in remote.rooms where mergedDeleted[room.id] == nil {
            if let existing = byId[room.id] {
                byId[room.id] = Self.mergeRoom(existing, room)
            } else {
                byId[room.id] = room
                order.append(room.id)
            }
        }
        let finalRooms = order.compactMap { byId[$0] }
        let validIds = Set(order)

        var layoutsById: [String: Layout] = [:]
        var layoutOrder: [String] = []
        for plan in remote.layouts + home.layouts + localPlans where validIds.contains(plan.roomId) {
            if var cur = layoutsById[plan.id] {
                cur.applied = cur.applied || plan.applied
                cur.archived = cur.archived || plan.archived
                layoutsById[plan.id] = cur
            } else {
                layoutsById[plan.id] = plan
                layoutOrder.append(plan.id)
            }
        }
        let remoteLayoutIds = Set(remote.layouts.map(\.id))
        localPlans.removeAll { !validIds.contains($0.roomId) || remoteLayoutIds.contains($0.id) }
        groups = groups.filter { g in
            finalRooms.contains { r in r.group == g && !remote.rooms.contains(where: { $0.id == r.id }) }
        }
        for rid in Array(originals.keys) where !validIds.contains(rid) {
            originals[rid] = nil
        }

        home = HomeState(
            revision: remote.revision,
            home: remote.home,
            floor: remote.floor,
            rooms: finalRooms,
            layouts: layoutOrder.compactMap { layoutsById[$0] },
            ai: remote.ai,
            provider: remote.provider,
            gen3d: remote.gen3d,
            gen3dProvider: remote.gen3dProvider,
            isExample: remote.isExample,
            nodeId: remote.nodeId,
            nodeName: remote.nodeName,
            role: remote.role,
            deletedRooms: deletedRooms
        )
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
        if action == "rename" {
            guard let id = fields["roomId"] as? String,
                  let rawName = fields["name"] as? String,
                  let i = home.rooms.firstIndex(where: { $0.id == id }) else {
                throw Notice("未找到房间")
            }
            let trimmed = rawName.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, trimmed.count <= 120 else {
                throw Notice("房间名称不能为空或超过 120 字")
            }
            guard submittedRooms?[id] == nil else {
                throw Notice("上次上传结果未确认，请先刷新再编辑")
            }
            if !groups.contains(home.rooms[i].group), originals[id] == nil {
                originals[id] = home.rooms[i]
            }
            home.rooms[i].name = trimmed
            home.rooms[i].updatedAt = Self.isoNow()
            return
        }
        guard action == "delete", let id = fields["roomId"] as? String,
              let room = home.rooms.first(where: { $0.id == id }) else {
            throw Notice("此操作需要连接服务并完成同步")
        }
        guard submittedRooms?[id] == nil else { throw Notice("上次上传结果未确认，请先刷新再删除") }
        home.rooms.removeAll { $0.id == id }
        home.layouts.removeAll { $0.roomId == id }
        localPlans.removeAll { $0.roomId == id }
        originals[id] = nil
        var tombstones = deletedRooms ?? [:]
        tombstones[id] = Self.isoNow()
        deletedRooms = tombstones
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
        copy.updatedAt = nil
        copy.splatUpdatedAt = nil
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
        if let splat { self.splat = try await resolve(splat, "splat") }
        if let floorAO { self.floorAO = try await resolve(floorAO, "png") }
        if let floorTexture { self.floorTexture = try await resolve(floorTexture, "jpg") }
        for i in surfaces.indices {
            if let id = surfaces[i].texture { surfaces[i].texture = try await resolve(id, "jpg") }
        }
        for i in furniture.indices {
            if let id = furniture[i].photo { furniture[i].photo = try await resolve(id, "jpg") }
            if let id = furniture[i].frontTexture { furniture[i].frontTexture = try await resolve(id, "jpg") }
            if let id = furniture[i].model { furniture[i].model = try await resolve(id, "usdz") }
            if let id = furniture[i].generatedModel { furniture[i].generatedModel = try await resolve(id, "glb") }
            if let id = furniture[i].generatedUsdz { furniture[i].generatedUsdz = try await resolve(id, "usdz") }
            for c in furniture[i].containers.indices {
                for j in furniture[i].containers[c].items.indices {
                    if let id = furniture[i].containers[c].items[j].photo {
                        furniture[i].containers[c].items[j].photo = try await resolve(id, "jpg")
                    }
                }
            }
        }
    }

    /// Maps each attachment field; returning `nil` omits a missing attachment from an outgoing peer sync payload.
    mutating func mapMedia(_ map: (String, String) async throws -> String?) async throws {
        if let raw { self.raw = try await map(raw, "json") }
        if let usdz { self.usdz = try await map(usdz, "usdz") }
        if let structure { self.structure = try await map(structure, "usdz") }
        if let frames { self.frames = try await map(frames, "zip") }
        if let splat {
            let mapped = try await map(splat, "splat")
            self.splat = mapped
            if mapped == nil { self.splatUpdatedAt = nil }
        }
        if let floorAO { self.floorAO = try await map(floorAO, "png") }
        if let floorTexture { self.floorTexture = try await map(floorTexture, "jpg") }
        for i in surfaces.indices {
            if let id = surfaces[i].texture { surfaces[i].texture = try await map(id, "jpg") }
        }
        for i in furniture.indices {
            if let id = furniture[i].photo { furniture[i].photo = try await map(id, "jpg") }
            if let id = furniture[i].frontTexture { furniture[i].frontTexture = try await map(id, "jpg") }
            if let id = furniture[i].model { furniture[i].model = try await map(id, "usdz") }
            if let id = furniture[i].generatedModel { furniture[i].generatedModel = try await map(id, "glb") }
            if let id = furniture[i].generatedUsdz { furniture[i].generatedUsdz = try await map(id, "usdz") }
            for c in furniture[i].containers.indices {
                for j in furniture[i].containers[c].items.indices {
                    if let id = furniture[i].containers[c].items[j].photo {
                        furniture[i].containers[c].items[j].photo = try await map(id, "jpg")
                    }
                }
            }
        }
    }
}
