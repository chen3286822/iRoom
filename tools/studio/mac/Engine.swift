import Foundation

struct RoomChoice: Decodable, Identifiable, Equatable {
    let id: String
    let name: String
    let frames: String?
    let splat: String?
}

struct StudioEvent: Decodable {
    let stage: String
    var message: String?
    var name: String?
    var rooms: [RoomChoice]?
    var all_rooms: [RoomChoice]?
    var syncedRooms: Int?
    var revision: Int?
    var path: String?
    var frames: Int?
    var steps: Int?
    var iteration: Int?
    var count: Int?
    var received: Int?
    var total: Int?
    var code: String?
    var port: Int?
    var addresses: [String]?
    var node_id: String?
    var role: String?
    var detail: String?
    var progress: Double?
    var media: String?
    var uploaded: Int?
    var downloaded: Int?
    var peer_node: String?
    var peer_role: String?

    enum CodingKeys: String, CodingKey {
        case stage, message, name, rooms, all_rooms, revision, path, frames, steps, iteration
        case count, received, total, code, port, addresses, node_id, role
        case detail, progress, media, uploaded, downloaded, peer_node, peer_role
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        stage = try c.decode(String.self, forKey: .stage)
        message = try c.decodeIfPresent(String.self, forKey: .message)
        name = try c.decodeIfPresent(String.self, forKey: .name)
        if let list = try? c.decodeIfPresent([RoomChoice].self, forKey: .rooms) {
            rooms = list
        } else if let num = try? c.decodeIfPresent(Int.self, forKey: .rooms) {
            syncedRooms = num
        }
        all_rooms = try c.decodeIfPresent([RoomChoice].self, forKey: .all_rooms)
        revision = try c.decodeIfPresent(Int.self, forKey: .revision)
        path = try c.decodeIfPresent(String.self, forKey: .path)
        frames = try c.decodeIfPresent(Int.self, forKey: .frames)
        steps = try c.decodeIfPresent(Int.self, forKey: .steps)
        iteration = try c.decodeIfPresent(Int.self, forKey: .iteration)
        count = try c.decodeIfPresent(Int.self, forKey: .count)
        received = try c.decodeIfPresent(Int.self, forKey: .received)
        total = try c.decodeIfPresent(Int.self, forKey: .total)
        code = try c.decodeIfPresent(String.self, forKey: .code)
        port = try c.decodeIfPresent(Int.self, forKey: .port)
        addresses = try c.decodeIfPresent([String].self, forKey: .addresses)
        node_id = try c.decodeIfPresent(String.self, forKey: .node_id)
        role = try c.decodeIfPresent(String.self, forKey: .role)
        detail = try c.decodeIfPresent(String.self, forKey: .detail)
        progress = try c.decodeIfPresent(Double.self, forKey: .progress)
        media = try c.decodeIfPresent(String.self, forKey: .media)
        uploaded = try c.decodeIfPresent(Int.self, forKey: .uploaded)
        downloaded = try c.decodeIfPresent(Int.self, forKey: .downloaded)
        peer_node = try c.decodeIfPresent(String.self, forKey: .peer_node)
        peer_role = try c.decodeIfPresent(String.self, forKey: .peer_role)
    }
}

// One private stdin pipe per operation. Closing it cancels training or sharing.
final class Engine {
    private let process = Process()
    private let input = Pipe()
    private let output = Pipe()
    private var closed = false

    init(_ request: [String: Any], event: @escaping (StudioEvent) -> Void,
         finished: @escaping (String?) -> Void) throws {
        var packet = try JSONSerialization.data(withJSONObject: request)
        packet.append(10)
        process.executableURL = Bundle.main.resourceURL!.appendingPathComponent("StudioCore/StudioCore")
        process.standardInput = input
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        try process.run()
        try input.fileHandleForWriting.write(contentsOf: packet)
        DispatchQueue.global(qos: .userInitiated).async { [output, process] in
            var pending = Data()
            var failure: String?
            while true {
                let bytes = output.fileHandleForReading.availableData
                if bytes.isEmpty { break }
                pending.append(bytes)
                while let end = pending.firstIndex(of: 10) {
                    let line = pending[..<end]
                    if let item = try? JSONDecoder().decode(StudioEvent.self, from: line) {
                        if item.stage == "error" { failure = item.message ?? "重建核心返回错误" }
                        else { DispatchQueue.main.async { event(item) } }
                    }
                    pending.removeSubrange(...end)
                }
            }
            process.waitUntilExit()
            let reason = failure ?? (process.terminationStatus == 0 ? nil : "重建核心意外退出，请检查任务目录。")
            DispatchQueue.main.async { finished(reason) }
        }
    }

    func stop() {
        guard !closed else { return }
        closed = true
        try? input.fileHandleForWriting.close()
    }

    deinit { stop() }
}
