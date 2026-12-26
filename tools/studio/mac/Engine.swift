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
