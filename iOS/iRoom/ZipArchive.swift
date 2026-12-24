import Foundation

/// 轻量级纯 Swift ZIP（STORE + IEEE CRC-32）归档写入器。
/// JPEG 本身已压缩，使用 STORE 既快又零额外依赖，可直接被 Python `zipfile` 与系统解压工具读取。
enum ZipArchive {
    private static let crcTable: [UInt32] = (0..<256).map { i in
        var c = UInt32(i)
        for _ in 0..<8 {
            c = (c & 1) != 0 ? (0xEDB8_8320 ^ (c >> 1)) : (c >> 1)
        }
        return c
    }

    static func crc32(_ data: Data) -> UInt32 {
        var crc: UInt32 = 0xFFFF_FFFF
        data.withUnsafeBytes { raw in
            for byte in raw {
                crc = crcTable[Int((crc ^ UInt32(byte)) & 0xFF)] ^ (crc >> 8)
            }
        }
        return crc ^ 0xFFFF_FFFF
    }

    static func write(entries: [(name: String, data: Data)], photos: [(name: String, file: URL)], to destination: URL) throws {
        let temp = destination.deletingLastPathComponent().appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: temp) }
        try Data().write(to: temp)
        let stream = try FileHandle(forWritingTo: temp)
        defer { try? stream.close() }
        let count = entries.count + photos.count
        var offset: UInt32 = 0
        var out = Data()
        var central = Data()
        for i in 0..<count {
            let entry: (name: String, data: Data)
            if i < entries.count {
                entry = entries[i]
            } else {
                let photo = photos[i - entries.count]
                entry = (photo.name, try Data(contentsOf: photo.file))
            }
            out.removeAll(keepingCapacity: true)
            let nameData = Data(entry.name.utf8)
            let crc = crc32(entry.data)
            let size = UInt32(entry.data.count)
            let localOffset = offset

            // Local file header
            appendU32(&out, 0x0403_4B50)
            appendU16(&out, 20)
            appendU16(&out, 0)
            appendU16(&out, 0) // STORE
            appendU16(&out, 0)
            appendU16(&out, 0)
            appendU32(&out, crc)
            appendU32(&out, size)
            appendU32(&out, size)
            appendU16(&out, UInt16(nameData.count))
            appendU16(&out, 0)
            out.append(nameData)
            try stream.write(contentsOf: out)
            try stream.write(contentsOf: entry.data)
            offset += UInt32(out.count) + size

            // Central directory header
            appendU32(&central, 0x0201_4B50)
            appendU16(&central, 20)
            appendU16(&central, 20)
            appendU16(&central, 0)
            appendU16(&central, 0) // STORE
            appendU16(&central, 0)
            appendU16(&central, 0)
            appendU32(&central, crc)
            appendU32(&central, size)
            appendU32(&central, size)
            appendU16(&central, UInt16(nameData.count))
            appendU16(&central, 0)
            appendU16(&central, 0)
            appendU16(&central, 0)
            appendU16(&central, 0)
            appendU32(&central, 0)
            appendU32(&central, localOffset)
            central.append(nameData)
        }

        out.removeAll(keepingCapacity: true)
        let centralOffset = offset
        let centralSize = UInt32(central.count)
        out.append(central)

        // End of central directory record
        appendU32(&out, 0x0605_4B50)
        appendU16(&out, 0)
        appendU16(&out, 0)
        appendU16(&out, UInt16(count))
        appendU16(&out, UInt16(count))
        appendU32(&out, centralSize)
        appendU32(&out, centralOffset)
        appendU16(&out, 0)

        try stream.write(contentsOf: out)
        try stream.close()
        if FileManager.default.fileExists(atPath: destination.path) {
            _ = try FileManager.default.replaceItemAt(destination, withItemAt: temp)
        } else {
            try FileManager.default.moveItem(at: temp, to: destination)
        }
    }

    private static func appendU16(_ data: inout Data, _ v: UInt16) {
        var le = v.littleEndian
        Swift.withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func appendU32(_ data: inout Data, _ v: UInt32) {
        var le = v.littleEndian
        Swift.withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }
}
