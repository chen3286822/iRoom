import CryptoKit
import SwiftUI

enum ScanExport {
    // IRSCAN v2: 8-byte signature, little-endian length, SHA-256, NAS payload.
    static func write(_ source: URL, name: String) throws -> URL {
        let fm = FileManager.default
        let docs = URL.documentsDirectory
        let stem = String(name.filter { $0.isLetter || $0.isNumber }.prefix(32))
        let file = (stem.isEmpty ? "iRoom" : stem) + "-" + String(UUID().uuidString.prefix(8)) + ".iroomscan"
        let dest = docs.appendingPathComponent(String(file))
        let temp = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: temp) }
        try Data(count: 48).write(to: temp)
        let input = try FileHandle(forReadingFrom: source)
        defer { try? input.close() }
        let output = try FileHandle(forWritingTo: temp)
        defer { try? output.close() }
        try output.seek(toOffset: 48)
        var hash = SHA256()
        var size: UInt64 = 0
        while let data = try input.read(upToCount: 1024 * 1024), !data.isEmpty {
            if size == 0 && !(data.starts(with: [0x50, 0x4b, 3, 4]) &&
                data.dropFirst(30).starts(with: "capture.json".utf8)) {
                throw Notice("此房间没有支持导出的高清采集包")
            }
            size += UInt64(data.count)
            guard size <= 1_073_741_824 else { throw Notice("采集包超过 1 GiB") }
            hash.update(data: data)
            try output.write(contentsOf: data)
        }
        guard size > 0 else { throw Notice("采集包为空") }
        var header = Data("IRSCAN\u{2}\n".utf8)
        var length = size.littleEndian
        withUnsafeBytes(of: &length) { header.append(contentsOf: $0) }
        header.append(contentsOf: hash.finalize())
        try output.seek(toOffset: 0)
        try output.write(contentsOf: header)
        try output.synchronize()
        try output.close()
        var location = temp
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try location.setResourceValues(values)
        try fm.moveItem(at: temp, to: dest)
        return dest
    }
}

struct ScanExportView: View {
    @EnvironmentObject private var house: Household
    @Environment(\.dismiss) private var dismiss
    let room: Room
    @State private var writing = false
    @State private var error: String?
    @State private var exported: URL?

    var body: some View {
        NavigationStack {
            Form {
                Section(room.name) {
                    if let exported {
                        Text("在电脑的 iRoom Studio 中打开「连接iPhone」，用数据线连接并信任电脑，再点「读取手机扫描」。")
                        ShareLink(item: exported) { Label("分享扫描文件", systemImage: "square.and.arrow.up") }
                    } else {
                        Text("导出副本包含房间照片、点云和相机位置。已信任的电脑可通过文件共享读取。")
                        Text("如果原件不在手机上，需要先从家庭服务下载。")
                        if writing { ProgressView("正在导出…") }
                        else { Button("导出扫描副本") { save() } }
                    }
                }
                Section("共享文稿") {
                    Text("传输完成后可在「文件」App 的「我的 iPhone」中删除 iRoom 里的 .iroomscan 副本，不会影响原始扫描。")
                    if let exported {
                        Button("删除本次导出副本", role: .destructive) {
                            do { try FileManager.default.removeItem(at: exported); self.exported = nil }
                            catch { self.error = error.localizedDescription }
                        }
                    }
                }
            }
            .navigationTitle("导出到电脑")
            .toolbar { Button("完成") { dismiss() }.disabled(writing) }
            .interactiveDismissDisabled(writing)
            .notice($error)
        }
    }

    private func save() {
        writing = true
        Task {
            defer { writing = false }
            do { exported = try await house.exportScan(room) }
            catch { self.error = error.localizedDescription }
        }
    }
}
