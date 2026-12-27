import Foundation

struct Notice: LocalizedError {
    var errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

enum MediaCache {
    static var root: URL = FileManager.default.temporaryDirectory
    static func fingerprint(_ data: Data) -> String {
        var h: UInt64 = 1469598103934665603
        for b in data { h = (h ^ UInt64(b)) &* 1099511628211 }
        return String(format: "%016llx", h)
    }
}

extension LocalHome {
    mutating func editLayout(_ action: String, _ fields: [String: Any]) throws {}
}

private func check(_ cond: Bool, _ msg: String) {
    if !cond {
        fputs("FAIL: \(msg)\n", stderr)
        exit(1)
    }
}

private func makeRoom(
    id: String,
    name: String,
    frames: String? = nil,
    splat: String? = nil,
    updatedAt: String? = nil,
    splatUpdatedAt: String? = nil
) -> Room {
    Room(
        id: id,
        name: name,
        group: "g1",
        polygon: [Point(x: 0, z: 0), Point(x: 2, z: 0), Point(x: 2, z: 2), Point(x: 0, z: 2)],
        surfaces: [],
        furniture: [],
        usdz: nil,
        raw: nil,
        structure: nil,
        frames: frames,
        splat: splat,
        appearance: nil,
        floorAO: nil,
        floorTexture: nil,
        updatedAt: updatedAt,
        splatUpdatedAt: splatUpdatedAt
    )
}

@main
struct CheckLocalHome {
    static func main() {
        // 1. PairingStore activeNode respects explicit disconnect (activeId == nil)
        var store = PairingStore()
        let macNode = PairedNode(id: "mac-1", name: "MacBook", address: "http://192.168.1.10:8765", code: "111111", role: "studio", lastConnected: Date())
        let winNode = PairedNode(id: "win-1", name: "RTX3070", address: "http://192.168.1.20:8765", code: "222222", role: "studio", lastConnected: Date())
        store.upsert(macNode, activate: true)
        store.upsert(winNode, activate: true)
        check(store.nodes.count == 2, "Should remember both Studio nodes")
        check(store.activeNode?.id == "win-1", "Active node should be win-1")
        store.activeId = nil
        check(store.activeNode == nil, "Explicit unpair (activeId == nil) must stay disconnected")
        store.upsert(macNode, activate: true)
        check(store.activeNode?.id == "mac-1", "Re-activating mac-1 works")
        store.remove(id: "mac-1")
        check(store.activeNode?.id == "win-1", "Removing active node falls back to remaining node")

        // 2. Independent merge of room edits (updatedAt) vs splat reconstruction (splatUpdatedAt)
        let localEdited = makeRoom(
            id: "kitchen",
            name: "新厨房名称",
            frames: "frames-1",
            splat: "splat-v1",
            updatedAt: "2026-12-26T12:00:00.000Z",
            splatUpdatedAt: "2026-12-26T10:00:00.000Z"
        )
        let remoteRebuilt = makeRoom(
            id: "kitchen",
            name: "旧厨房名称",
            frames: nil,
            splat: "splat-v2",
            updatedAt: "2026-12-26T09:00:00.000Z",
            splatUpdatedAt: "2026-12-26T13:00:00.000Z"
        )
        let merged = LocalHome.mergeRoom(localEdited, remoteRebuilt)
        check(merged.name == "新厨房名称", "Newer updatedAt must win room metadata")
        check(merged.splat == "splat-v2", "Newer splatUpdatedAt must win independently")
        check(merged.frames == "frames-1", "Existing frames must never be dropped by nil peer")

        // 3. Bidirectional merge + tombstone deletion prevents resurrection
        var local = LocalHome()
        local.home.rooms = [
            makeRoom(id: "kitchen", name: "厨房", frames: "f1", splat: "s1", updatedAt: "2026-12-26T10:00:00.000Z", splatUpdatedAt: "2026-12-26T10:00:00.000Z"),
            makeRoom(id: "study", name: "书房", frames: "f2", splat: nil, updatedAt: "2026-12-26T10:00:00.000Z")
        ]
        try! local.edit("rename", ["roomId": "kitchen", "name": "  厨房主区  "])
        check(local.home.rooms[0].name == "厨房主区", "Rename updates room name and trims whitespace")
        check((local.home.rooms[0].updatedAt ?? "") > "2026-12-26T10:00:00.000Z", "Rename bumps updatedAt for bidirectional sync")

        try! local.edit("delete", ["roomId": "study"])
        check(local.home.rooms.count == 1, "Deleted room removed locally")
        check(local.deletedRooms?["study"] != nil, "Tombstone recorded for deleted room")

        let staleRemote = HomeState(
            revision: 5,
            home: "我的家",
            floor: "一层",
            rooms: [
                makeRoom(id: "kitchen", name: "厨房", frames: "f1", splat: "s2", updatedAt: "2026-12-26T09:00:00.000Z", splatUpdatedAt: "2026-12-26T11:00:00.000Z"),
                makeRoom(id: "study", name: "书房", frames: "f2", splat: nil, updatedAt: "2026-12-26T09:00:00.000Z")
            ],
            layouts: [],
            ai: false,
            nodeId: "win-1",
            nodeName: "RTX3070",
            role: "studio",
            deletedRooms: nil
        )
        local.mergeBidirectional(staleRemote)
        check(local.home.rooms.count == 1, "Tombstone must prevent stale remote from resurrecting study")
        check(local.home.rooms[0].id == "kitchen" && local.home.rooms[0].splat == "s2", "Kitchen splat upgraded to s2")

        // 4. Non-destructive legacy folder migration keeps legacy dirs intact and prefers newer lastSync
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("iroom-localhome-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmp) }
        MediaCache.root = tmp
        let oldDir = tmp.appendingPathComponent("legacy_old")
        let newDir = tmp.appendingPathComponent("legacy_new")
        var oldHome = LocalHome()
        oldHome.lastSync = Date(timeIntervalSince1970: 1000)
        oldHome.home.rooms = [makeRoom(id: "r1", name: "旧客厅", frames: "f_old", splat: "s_old")]
        try! oldHome.write(oldDir)
        try! Data("old-splat".utf8).write(to: oldDir.appendingPathComponent("s_old.splat"))

        var newHome = LocalHome()
        newHome.lastSync = Date(timeIntervalSince1970: 2000)
        newHome.home.rooms = [makeRoom(id: "r1", name: "新客厅", frames: "f_new"), makeRoom(id: "r2", name: "厨房", splat: "s2")]
        try! newHome.write(newDir)
        try! Data("new-splat".utf8).write(to: newDir.appendingPathComponent("s2.splat"))

        LocalHome.migrateLegacyFoldersIfNeeded()
        let unified = try! LocalHome.read(LocalHome.unifiedFolder)
        check(unified.home.rooms.count == 2, "Unified home merges rooms from all legacy folders")
        let r1 = unified.home.rooms.first(where: { $0.id == "r1" })!
        check(r1.name == "新客厅", "Newer legacy folder must win timestamp tie")
        check(r1.splat == "s_old", "Unified merge preserves splat from older legacy folder when newer lacks it")
        check(FileManager.default.fileExists(atPath: oldDir.appendingPathComponent("home.json").path), "Legacy folders must not be deleted")
        check(FileManager.default.fileExists(atPath: LocalHome.unifiedFolder.appendingPathComponent("s2.splat").path), "Cached media copied/linked into unified folder")

        print("CheckLocalHome OK")
    }
}
