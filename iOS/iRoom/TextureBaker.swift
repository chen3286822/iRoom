import CoreGraphics
import CoreImage
import Foundation
import simd
import UIKit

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

struct BakedRoomAssets {
    var appearance: RoomAppearance
    var floorAOURL: URL?
    var floorTextureURL: URL?
    var wallTextureURLs: [String: URL] = [:]
    var furniturePhotoURLs: [String: URL] = [:]
    var furnitureFrontTextureURLs: [String: URL] = [:]
    var furnitureAssets: [String: String] = [:]
    var framesArchiveURL: URL?
}

/// 在 iPhone 端本地完成路径 B①（AR 关键帧多视角实拍纹理投影）+ AO 烘焙 + 家具裁图 + ZIP 打包。
/// 全程仅使用 App 私有临时目录，不写入系统相册。
enum TextureBaker {
    private struct RGBABuffer {
        let width: Int
        let height: Int
        let pixels: [UInt8]

        @inline(__always)
        func sampleBilinear(u: Double, v: Double) -> (r: Double, g: Double, b: Double)? {
            guard u >= 0, v >= 0, u <= Double(width - 1), v <= Double(height - 1) else { return nil }
            let x0 = Int(u), y0 = Int(v)
            let x1 = min(x0 + 1, width - 1), y1 = min(y0 + 1, height - 1)
            let fx = u - Double(x0), fy = v - Double(y0)
            let i00 = (y0 * width + x0) * 4
            let i10 = (y0 * width + x1) * 4
            let i01 = (y1 * width + x0) * 4
            let i11 = (y1 * width + x1) * 4
            let w00 = (1 - fx) * (1 - fy)
            let w10 = fx * (1 - fy)
            let w01 = (1 - fx) * fy
            let w11 = fx * fy
            return (
                Double(pixels[i00]) * w00 + Double(pixels[i10]) * w10 + Double(pixels[i01]) * w01 + Double(pixels[i11]) * w11,
                Double(pixels[i00 + 1]) * w00 + Double(pixels[i10 + 1]) * w10 + Double(pixels[i01 + 1]) * w01 + Double(pixels[i11 + 1]) * w11,
                Double(pixels[i00 + 2]) * w00 + Double(pixels[i10 + 2]) * w10 + Double(pixels[i01 + 2]) * w01 + Double(pixels[i11 + 2]) * w11
            )
        }
    }

    private struct CamFrame {
        let index: Int
        let id: String
        let record: KeyframeRecord
        let pos: SIMD3<Double>
        // Column-major 4x4 elements (camera -> world)
        let m: [Double]
        let fx: Double
        let fy: Double
        let cx: Double
        let cy: Double
        let width: Double
        let height: Double

        init(index: Int, record: KeyframeRecord) {
            self.index = index
            self.id = String(format: "kf_%03d", index)
            self.record = record
            self.m = record.pose
            self.pos = SIMD3(record.pose[12], record.pose[13], record.pose[14])
            self.fx = record.intrinsics[0]
            self.fy = record.intrinsics[4]
            self.cx = record.intrinsics[6]
            self.cy = record.intrinsics[7]
            self.width = record.width
            self.height = record.height
        }

        @inline(__always)
        func project(_ wp: SIMD3<Double>) -> (u: Double, v: Double, depth: Double)? {
            let dx = wp.x - m[12], dy = wp.y - m[13], dz = wp.z - m[14]
            let cx = m[0] * dx + m[1] * dy + m[2] * dz
            let cy = m[4] * dx + m[5] * dy + m[6] * dz
            let cz = m[8] * dx + m[9] * dy + m[10] * dz
            if cz >= -0.22 { return nil }
            let depth = -cz
            let u = fx * (cx / depth) + self.cx
            let v = fy * (-cy / depth) + self.cy
            return (u, v, depth)
        }
    }

    private final class FrameCache {
        private var store: [Int: RGBABuffer] = [:]
        private var order: [Int] = []
        private let limit = 16

        func buffer(for frame: CamFrame) -> RGBABuffer? {
            if let hit = store[frame.index] { return hit }
            guard let img = UIImage(contentsOfFile: frame.record.file.path)?.cgImage else { return nil }
            let w = img.width, h = img.height
            var pixels = [UInt8](repeating: 0, count: w * h * 4)
            let cs = CGColorSpaceCreateDeviceRGB()
            guard let ctx = CGContext(
                data: &pixels, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
            ) else { return nil }
            ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
            let buf = RGBABuffer(width: w, height: h, pixels: pixels)
            store[frame.index] = buf
            order.append(frame.index)
            if order.count > limit {
                let oldest = order.removeFirst()
                store.removeValue(forKey: oldest)
            }
            return buf
        }
    }

    static func bake(room: Room, keyframes: [KeyframeRecord], points: [CloudPoint] = [], into folder: URL) -> BakedRoomAssets {
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let cams = keyframes.enumerated().map { CamFrame(index: $0.offset, record: $0.element) }
        let cache = FrameCache()

        // 1. 计算房间地板高度和中心
        let floorY = Double(room.floorHeight)
        let centerX = room.polygon.map(\.x).reduce(0, +) / Double(max(1, room.polygon.count))
        let centerZ = room.polygon.map(\.z).reduce(0, +) / Double(max(1, room.polygon.count))
        let roomCenter = SIMD3<Double>(centerX, floorY + 1.0, centerZ)

        // 2. 从关键帧采样真实墙地色温，计算 appearance
        let appearance = estimateAppearance(room: room, cams: cams, cache: cache)
        var result = BakedRoomAssets(appearance: appearance)

        // 3. 烘焙任意多边形接触阴影 floorAO.png
        if let aoData = bakeFloorAO(room: room, floorY: floorY) {
            let aoURL = folder.appendingPathComponent("floorAO.png")
            if (try? aoData.write(to: aoURL, options: .atomic)) != nil {
                result.floorAOURL = aoURL
            }
        }

        // 4. 自动匹配模型库资源（吊柜和厨房橱柜不套木纹餐边柜）
        for f in room.furniture where f.model == nil && f.generatedModel == nil && f.sampleAsset == nil && f.asset == nil {
            if let asset = matchFurnitureAsset(f, roomName: room.name, floorY: floorY) {
                result.furnitureAssets[f.id] = asset
            }
        }

        if !cams.isEmpty {
            // 5. 仅裁剪单件家具高清参考照（已下线模糊重影的平面贴皮，视觉层将由真 3DGS 替代）
            for f in room.furniture {
                if let crop = cropFurniturePhoto(furniture: f, cams: cams) {
                    let url = folder.appendingPathComponent("photo-\(f.id).jpg")
                    if (try? crop.write(to: url, options: .atomic)) != nil {
                        result.furniturePhotoURLs[f.id] = url
                    }
                }
            }

            // 6. 构建标准 3DGS / Brush 初始彩色点云 points3d.ply
            var initPoints = points
            if initPoints.count < 4000 {
                // 若 ARKit 未返回足够 LiDAR 点云，补采样 RoomPlan 墙地/柜体表面真实颜色点，防止训练原地塌缩
                initPoints += buildSurfaceSeedPoints(room: room, floorY: floorY, roomCenter: roomCenter,
                                                     appearance: appearance, cams: cams, cache: cache)
            }
            let plyData = encodeBinaryPLY(initPoints)

            // 7. 打包标准 Brush / Nerfstudio 3DGS 数据包 frames.zip：
            //    transforms.json + points3d.ply + images/frame_XXXX.jpg + 兼容 frames.json
            var entries: [(name: String, data: Data)] = []
            var photos: [(name: String, file: URL)] = []
            var nsFrames: [[String: Any]] = []
            var legacyRows: [[String: Any]] = []
            for cam in cams {
                let relPath = String(format: "images/frame_%04d.jpg", cam.index)
                photos.append((name: relPath, file: cam.record.file))
                let m = cam.record.pose
                let rowMajor: [[Double]] = [
                    [m[0], m[4], m[8], m[12]],
                    [m[1], m[5], m[9], m[13]],
                    [m[2], m[6], m[10], m[14]],
                    [m[3], m[7], m[11], m[15]]
                ]
                nsFrames.append([
                    "file_path": relPath,
                    "transform_matrix": rowMajor,
                    "fl_x": cam.fx,
                    "fl_y": cam.fy,
                    "cx": cam.cx,
                    "cy": cam.cy,
                    "w": Int(cam.width.rounded()),
                    "h": Int(cam.height.rounded())
                ])
                legacyRows.append([
                    "photo": relPath,
                    "pose": cam.record.pose,
                    "intrinsics": cam.record.intrinsics,
                    "width": cam.record.width,
                    "height": cam.record.height
                ])
            }
            if !photos.isEmpty, let first = cams.first {
                if !initPoints.isEmpty {
                    entries.insert((name: "points3d.ply", data: plyData), at: 0)
                }
                var transforms: [String: Any] = [
                    "camera_model": "OPENCV",
                    "fl_x": first.fx,
                    "fl_y": first.fy,
                    "cx": first.cx,
                    "cy": first.cy,
                    "w": Int(first.width.rounded()),
                    "h": Int(first.height.rounded()),
                    "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
                    "frames": nsFrames
                ]
                if !initPoints.isEmpty {
                    transforms["ply_file_path"] = "points3d.ply"
                }
                if let tData = try? JSONSerialization.data(withJSONObject: transforms, options: [.prettyPrinted]) {
                    entries.insert((name: "transforms.json", data: tData), at: 0)
                }
                if let mData = try? JSONSerialization.data(withJSONObject: ["frames": legacyRows]) {
                    entries.insert((name: "frames.json", data: mData), at: 0)
                }
                let zipURL = folder.appendingPathComponent("frames.zip")
                if (try? ZipArchive.write(entries: entries, photos: photos, to: zipURL)) != nil {
                    result.framesArchiveURL = zipURL
                }
            }
        }

        return result
    }

    private static func encodeBinaryPLY(_ points: [CloudPoint]) -> Data {
        let header = "ply\nformat binary_little_endian 1.0\nelement vertex \(points.count)\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        var data = Data(header.utf8)
        data.reserveCapacity(data.count + points.count * 15)
        for p in points {
            var x = p.x.bitPattern.littleEndian
            var y = p.y.bitPattern.littleEndian
            var z = p.z.bitPattern.littleEndian
            Swift.withUnsafeBytes(of: &x) { data.append(contentsOf: $0) }
            Swift.withUnsafeBytes(of: &y) { data.append(contentsOf: $0) }
            Swift.withUnsafeBytes(of: &z) { data.append(contentsOf: $0) }
            data.append(p.r)
            data.append(p.g)
            data.append(p.b)
        }
        return data
    }

    private static func buildSurfaceSeedPoints(
        room: Room, floorY: Double, roomCenter: SIMD3<Double>,
        appearance: RoomAppearance, cams: [CamFrame], cache: FrameCache
    ) -> [CloudPoint] {
        var out: [CloudPoint] = []
        let wallFallback = parseHexRGB(appearance.wall?.tint) ?? (230, 228, 224)
        let floorFallback = parseHexRGB(appearance.floor?.tint) ?? (205, 205, 202)
        let sampleCams = stride(from: 0, to: cams.count, by: max(1, cams.count / 12)).map { cams[$0] }
        let loaded = sampleCams.compactMap { cam -> (CamFrame, RGBABuffer, Double, Double)? in
            guard let buf = cache.buffer(for: cam) else { return nil }
            return (cam, buf, Double(buf.width) / cam.width, Double(buf.height) / cam.height)
        }
        func sampleRGB(_ wp: SIMD3<Double>, normal: SIMD3<Double>, fallback: (Double, Double, Double)) -> (UInt8, UInt8, UInt8) {
            var bestCos = 0.25
            var best: (Double, Double, Double)?
            for (cam, buf, sx, sy) in loaded {
                let toCam = cam.pos - wp
                let dist = simd_length(toCam)
                guard dist > 0.2, dist < 9.0 else { continue }
                let cosA = simd_dot(normal, toCam / dist)
                guard cosA > bestCos, let p = cam.project(wp),
                      let rgb = buf.sampleBilinear(u: p.u * sx, v: p.v * sy) else { continue }
                bestCos = cosA
                best = rgb
            }
            let c = best ?? fallback
            return (
                UInt8(max(0, min(255, Int(c.0)))),
                UInt8(max(0, min(255, Int(c.1)))),
                UInt8(max(0, min(255, Int(c.2))))
            )
        }
        // 墙面种子点
        for s in room.surfaces where s.kind == "wall" {
            let sign = inwardZSign(surface: s, roomCenter: roomCenter)
            let normal = rotateYaw(pose: s.pose, lx: 0, ly: 0, lz: sign)
            let cols = max(6, Int((s.size.width / 0.14).rounded()))
            let rows = max(6, Int((s.size.height / 0.14).rounded()))
            for r in 0..<rows {
                let ly = ((Double(r) + 0.5) / Double(rows) - 0.5) * s.size.height
                for c in 0..<cols {
                    let lx = ((Double(c) + 0.5) / Double(cols) - 0.5) * s.size.width
                    let wp = localToWorld(pose: s.pose, lx: lx, ly: ly, lz: sign * 0.02)
                    let rgb = sampleRGB(wp, normal: normal, fallback: wallFallback)
                    out.append(CloudPoint(x: Float(wp.x), y: Float(wp.y), z: Float(wp.z), r: rgb.0, g: rgb.1, b: rgb.2))
                }
            }
        }
        // 地板与天花种子点
        let xs = room.polygon.map(\.x), zs = room.polygon.map(\.z)
        if let minX = xs.min(), let maxX = xs.max(), let minZ = zs.min(), let maxZ = zs.max() {
            let ceilY = Double(room.surfaces.filter { $0.kind == "wall" }.map { $0.pose.y + $0.size.height / 2 }.max() ?? (floorY + 2.6))
            for gz in stride(from: minZ + 0.1, through: maxZ - 0.1, by: 0.18) {
                for gx in stride(from: minX + 0.1, through: maxX - 0.1, by: 0.18) {
                    guard polygonContains(room.polygon, x: gx, z: gz) else { continue }
                    let fp = SIMD3(gx, floorY, gz)
                    let frgb = sampleRGB(fp, normal: SIMD3(0, 1, 0), fallback: floorFallback)
                    out.append(CloudPoint(x: Float(gx), y: Float(floorY), z: Float(gz), r: frgb.0, g: frgb.1, b: frgb.2))
                    let cp = SIMD3(gx, ceilY, gz)
                    let crgb = sampleRGB(cp, normal: SIMD3(0, -1, 0), fallback: (242, 240, 236))
                    out.append(CloudPoint(x: Float(gx), y: Float(ceilY), z: Float(gz), r: crgb.0, g: crgb.1, b: crgb.2))
                }
            }
        }
        return out
    }

    private static func polygonContains(_ poly: [Point], x: Double, z: Double) -> Bool {
        guard poly.count >= 3 else { return false }
        var inside = false
        var j = poly.count - 1
        for i in 0..<poly.count {
            let a = poly[i], b = poly[j]
            if (a.z > z) != (b.z > z), x < (b.x - a.x) * (z - a.z) / (b.z - a.z + 1e-12) + a.x {
                inside.toggle()
            }
            j = i
        }
        return inside
    }

    // MARK: - 坐标变换辅助

    private static func rotateYaw(pose: Pose, lx: Double, ly: Double, lz: Double) -> SIMD3<Double> {
        let c = cos(pose.yaw), s = sin(pose.yaw)
        return SIMD3(lx * c + lz * s, ly, -lx * s + lz * c)
    }

    private static func localToWorld(pose: Pose, lx: Double, ly: Double, lz: Double) -> SIMD3<Double> {
        let r = rotateYaw(pose: pose, lx: lx, ly: ly, lz: lz)
        return SIMD3(pose.x + r.x, pose.y + r.y, pose.z + r.z)
    }

    static func inwardZSign(surface: Surface, roomCenter: SIMD3<Double>) -> Double {
        let nPos = rotateYaw(pose: surface.pose, lx: 0, ly: 0, lz: 1)
        let toCenter = SIMD3(roomCenter.x - surface.pose.x, 0, roomCenter.z - surface.pose.z)
        return simd_dot(nPos, toCenter) >= 0 ? 1.0 : -1.0
    }

    static func inwardZSignFurniture(_ f: Furniture, roomCenter: SIMD3<Double>) -> Double {
        let nPos = rotateYaw(pose: f.pose, lx: 0, ly: 0, lz: 1)
        let toCenter = SIMD3(roomCenter.x - f.pose.x, 0, roomCenter.z - f.pose.z)
        return simd_dot(nPos, toCenter) >= 0 ? 1.0 : -1.0
    }

    // MARK: - 家具资源匹配（与服务端保持一致）

    private static func matchFurnitureAsset(_ f: Furniture, roomName: String, floorY: Double) -> String? {
        let cat = f.category.lowercased()
        let text = ([f.name] + f.aliases + f.attributes).joined(separator: " ").lowercased()
        let h = f.size.height
        let footprintMax = max(f.size.width, f.size.depth)
        let isWallMounted = (f.pose.y - h / 2.0) > floorY + 0.45
        func has(_ words: String...) -> Bool { words.contains { text.contains($0) } }

        switch cat {
        case "sofa": return "sofa"
        case "bed": return "bed"
        case "television": return "tv"
        case "refrigerator": return "fridge"
        case "washerdryer": return "washer"
        case "stove": return "stove"
        case "oven": return "oven"
        case "dishwasher": return "dishwasher"
        case "toilet": return "toilet"
        case "bathtub": return "tub"
        case "sink":
            if has("双台盆", "双人", "double") || footprintMax >= 1.15 { return "double" }
            if roomName.contains("厨") || has("厨房", "洗菜") { return "kitchen" }
            return "sink"
        case "table":
            if has("茶几", "coffee", "矮桌") || h <= 0.54 { return "coffee" }
            if has("书桌", "写字台", "电脑桌", "办公桌", "梳妆", "desk") || roomName.contains("书房") { return "desk" }
            return "dining"
        case "chair":
            if has("办公", "工学", "电脑椅", "转椅", "office") || roomName.contains("书房") { return "office" }
            if has("休闲", "扶手", "单人沙发", "阅读椅", "lounge", "arm") { return "lounge" }
            return "chair"
        case "storage":
            if has("衣柜", "衣橱", "wardrobe", "高柜", "储物柜") && h >= 1.6 && !isWallMounted { return "wardrobe" }
            if has("书架", "书柜", "置物架", "货架", "shelf") { return "shelf" }
            if isWallMounted { return nil }
            if roomName.contains("厨") && !has("餐边", "酒柜", "buffet") { return nil }
            if has("浴柜", "镜柜", "浴室柜", "vanity") || roomName.contains(where: { "卫厕浴".contains($0) }) { return "vanity" }
            if has("电视柜", "视听柜", "地柜", "console") || (h <= 0.58 && footprintMax >= 1.2) { return "console" }
            if has("床头柜", "床边柜", "小抽屉", "nightstand") || (footprintMax <= 0.65 && h <= 0.72) { return "drawer" }
            if h >= 1.75 { return "wardrobe" }
            return "buffet"
        default:
            return nil
        }
    }

    // MARK: - 颜色采样

    private static func parseHexRGB(_ hex: String?) -> (Double, Double, Double)? {
        guard let raw = hex?.trimmingCharacters(in: .whitespacesAndNewlines),
              raw.hasPrefix("#"), raw.count == 7,
              let v = UInt32(raw.dropFirst(), radix: 16) else { return nil }
        return (Double((v >> 16) & 0xFF), Double((v >> 8) & 0xFF), Double(v & 0xFF))
    }

    private static func normalizeTint(r: Double, g: Double, b: Double, targetLuma: Double) -> String {
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
        if luma < 8 {
            let v = Int(targetLuma)
            return String(format: "#%02x%02x%02x", v, v, v)
        }
        let scale = max(0.7, min(2.2, targetLuma / luma))
        let avg = (r + g + b) * scale / 3.0
        func ch(_ c: Double) -> Int {
            let mixed = avg + (c * scale - avg) * 0.55
            return max(130, min(250, Int(mixed.rounded())))
        }
        return String(format: "#%02x%02x%02x", ch(r), ch(g), ch(b))
    }

    private static func avgRegion(_ buf: RGBABuffer, top: Double, bottom: Double, left: Double = 0.15, right: Double = 0.85) -> (Double, Double, Double) {
        let y0 = max(0, Int(Double(buf.height) * top))
        let y1 = min(buf.height, max(y0 + 1, Int(Double(buf.height) * bottom)))
        let x0 = max(0, Int(Double(buf.width) * left))
        let x1 = min(buf.width, max(x0 + 1, Int(Double(buf.width) * right)))
        let stepY = max(1, (y1 - y0) / 18)
        let stepX = max(1, (x1 - x0) / 18)
        var samples: [(Double, Double, Double, Double)] = []
        var y = y0
        while y < y1 {
            var x = x0
            while x < x1 {
                let i = (y * buf.width + x) * 4
                let r = Double(buf.pixels[i]), g = Double(buf.pixels[i + 1]), b = Double(buf.pixels[i + 2])
                let l = 0.2126 * r + 0.7152 * g + 0.0722 * b
                samples.append((l, r, g, b))
                x += stepX
            }
            y += stepY
        }
        samples.sort { $0.0 < $1.0 }
        let trim = samples.count / 6
        let core = samples.count > trim * 2 ? Array(samples[trim..<(samples.count - trim)]) : samples
        let n = Double(max(1, core.count))
        return (
            core.reduce(0) { $0 + $1.1 } / n,
            core.reduce(0) { $0 + $1.2 } / n,
            core.reduce(0) { $0 + $1.3 } / n
        )
    }

    private static func estimateAppearance(room: Room, cams: [CamFrame], cache: FrameCache) -> RoomAppearance {
        let wet = room.name.contains(where: { "厨卫厕浴".contains($0) })
        var floorMat = wet ? "stoneFloor" : "oakFloor"
        var floorTint = wet ? "#d8d8d4" : "#ead7bf"
        var wallTint = "#f2ede4"
        let ceilTint = "#faf9f6"
        var source = "heuristic"

        if !cams.isEmpty {
            let pick = [cams.count / 4, cams.count / 2, (cams.count * 3) / 4]
            var fr = 0.0, fg = 0.0, fb = 0.0, wr = 0.0, wg = 0.0, wb = 0.0, count = 0.0
            for idx in Set(pick) where idx >= 0 && idx < cams.count {
                guard let buf = cache.buffer(for: cams[idx]) else { continue }
                let f = avgRegion(buf, top: 0.72, bottom: 0.96)
                let w = avgRegion(buf, top: 0.22, bottom: 0.58)
                fr += f.0; fg += f.1; fb += f.2
                wr += w.0; wg += w.1; wb += w.2
                count += 1
            }
            if count > 0 {
                fr /= count; fg /= count; fb /= count
                wr /= count; wg /= count; wb /= count
                let warmth = fr - fb
                floorMat = (wet || warmth < -2) ? "stoneFloor" : "oakFloor"
                floorTint = normalizeTint(r: fr, g: fg, b: fb, targetLuma: floorMat == "oakFloor" ? 212 : 218)
                wallTint = normalizeTint(r: wr, g: wg, b: wb, targetLuma: 236)
                source = "auto"
            }
        }
        return RoomAppearance(
            floor: SurfaceMaterial(material: floorMat, tint: floorTint),
            wall: SurfaceMaterial(material: "plasterWall", tint: wallTint),
            ceiling: SurfaceMaterial(material: "plasterWall", tint: ceilTint),
            source: source,
            updatedAt: ISO8601DateFormatter().string(from: Date())
        )
    }

    // MARK: - 多视角实拍纹理投影（Path B①）

    private static func projectPlaneTexture(
        widthPx: Int,
        heightPx: Int,
        worldPoint: (Double, Double) -> SIMD3<Double>,
        worldNormal: SIMD3<Double>,
        fallbackRGB: (Double, Double, Double),
        cams: [CamFrame],
        cache: FrameCache,
        maxViews: Int,
        minCosAngle: Double = 0.30
    ) -> Data? {
        // 先用低成本 4x3 网格筛选最佳视角，只解码少量关键帧，省内存且极快。
        var scored: [(score: Double, cam: CamFrame)] = []
        for cam in cams {
            var hits = 0
            var cosSum = 0.0
            var distSum = 0.0
            for gy in 0..<3 {
                let rowFrac = (Double(gy) + 0.5) / 3.0
                for gx in 0..<4 {
                    let u = (Double(gx) + 0.5) / 4.0
                    let wp = worldPoint(u, rowFrac)
                    let toCam = cam.pos - wp
                    let dist = simd_length(toCam)
                    guard dist > 0.25, dist < 9.0 else { continue }
                    let cosA = simd_dot(worldNormal, toCam / dist)
                    guard cosA > minCosAngle else { continue }
                    guard let proj = cam.project(wp),
                          proj.u >= 0, proj.u < cam.width,
                          proj.v >= 0, proj.v < cam.height else { continue }
                    hits += 1
                    cosSum += cosA
                    distSum += dist
                }
            }
            if hits > 0 {
                let avgCos = cosSum / Double(hits)
                let avgDist = distSum / Double(hits)
                let score = Double(hits) * avgCos * (1.0 / (0.6 + avgDist * 0.25))
                scored.append((score, cam))
            }
        }
        guard !scored.isEmpty else { return nil }
        scored.sort { $0.score > $1.score }
        // 按时间分散选取，避免 5 张全来自同一秒的相邻帧
        var chosen: [CamFrame] = []
        for item in scored {
            if chosen.count >= maxViews { break }
            if chosen.allSatisfy({ abs($0.index - item.cam.index) >= 2 }) {
                chosen.append(item.cam)
            }
        }
        if chosen.count < maxViews {
            for item in scored where !chosen.contains(where: { $0.index == item.cam.index }) {
                chosen.append(item.cam)
                if chosen.count >= maxViews { break }
            }
        }

        let loaded: [(cam: CamFrame, buf: RGBABuffer, sx: Double, sy: Double)] = chosen.compactMap { cam in
            guard let buf = cache.buffer(for: cam) else { return nil }
            return (cam, buf, Double(buf.width) / cam.width, Double(buf.height) / cam.height)
        }
        guard !loaded.isEmpty else { return nil }

        var pixels = [UInt8](repeating: 255, count: widthPx * heightPx * 4)
        var covered = 0
        let total = widthPx * heightPx

        for py in 0..<heightPx {
            let rowFrac = (Double(py) + 0.5) / Double(heightPx)
            for px in 0..<widthPx {
                let u = (Double(px) + 0.5) / Double(widthPx)
                let wp = worldPoint(u, rowFrac)
                var wSum = 0.0, rSum = 0.0, gSum = 0.0, bSum = 0.0
                for item in loaded {
                    let toCam = item.cam.pos - wp
                    let dist = simd_length(toCam)
                    guard dist > 0.22, dist < 10.0 else { continue }
                    let cosA = simd_dot(worldNormal, toCam / dist)
                    guard cosA > minCosAngle else { continue }
                    guard let proj = item.cam.project(wp) else { continue }
                    let nu = proj.u / item.cam.width
                    let nv = proj.v / item.cam.height
                    guard nu > 0.01, nu < 0.99, nv > 0.01, nv < 0.99 else { continue }
                    guard let rgb = item.buf.sampleBilinear(u: proj.u * item.sx, v: proj.v * item.sy) else { continue }
                    // 边缘羽化 + 正视权重 + 近距清晰权重
                    let edge = min(min(nu, 1 - nu), min(nv, 1 - nv))
                    let edgeW = min(1.0, edge / 0.12)
                    let w = cosA * cosA * edgeW * (1.0 / (0.5 + dist * 0.35))
                    wSum += w
                    rSum += rgb.0 * w
                    gSum += rgb.1 * w
                    bSum += rgb.2 * w
                }
                let outIdx = (py * widthPx + px) * 4
                if wSum > 0.0001 {
                    covered += 1
                    pixels[outIdx] = UInt8(max(0, min(255, Int((rSum / wSum).rounded()))))
                    pixels[outIdx + 1] = UInt8(max(0, min(255, Int((gSum / wSum).rounded()))))
                    pixels[outIdx + 2] = UInt8(max(0, min(255, Int((bSum / wSum).rounded()))))
                } else {
                    pixels[outIdx] = UInt8(max(0, min(255, Int(fallbackRGB.0))))
                    pixels[outIdx + 1] = UInt8(max(0, min(255, Int(fallbackRGB.1))))
                    pixels[outIdx + 2] = UInt8(max(0, min(255, Int(fallbackRGB.2))))
                }
            }
        }

        // 覆盖率过低说明几乎没拍到这个面，放弃贴图避免花屏
        guard Double(covered) / Double(total) >= 0.18 else { return nil }

        let cs = CGColorSpaceCreateDeviceRGB()
        guard let provider = CGDataProvider(data: Data(pixels) as CFData),
              let cg = CGImage(
                width: widthPx, height: heightPx, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: widthPx * 4, space: cs,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
              ) else { return nil }
        return UIImage(cgImage: cg).jpegData(compressionQuality: 0.80)
    }

    // MARK: - 家具参考照裁剪

    private static func cropFurniturePhoto(furniture: Furniture, cams: [CamFrame]) -> Data? {
        let hx = furniture.size.width / 2, hy = furniture.size.height / 2, hz = furniture.size.depth / 2
        let corners: [SIMD3<Double>] = [-1, 1].flatMap { sx in
            [-1, 1].flatMap { sy in
                [-1, 1].map { sz in
                    localToWorld(pose: furniture.pose, lx: sx * hx, ly: sy * hy, lz: sz * hz)
                }
            }
        }
        var best: (score: Double, cam: CamFrame, box: CGRect)?
        for cam in cams {
            var us: [Double] = [], vs: [Double] = [], depths: [Double] = []
            var ok = true
            for pt in corners {
                guard let proj = cam.project(pt) else { ok = false; break }
                us.append(proj.u); vs.append(proj.v); depths.append(proj.depth)
            }
            guard ok, let rawMinU = us.min(), let rawMaxU = us.max(),
                  let rawMinV = vs.min(), let rawMaxV = vs.max() else { continue }
            let u0 = max(0, rawMinU), u1 = min(cam.width, rawMaxU)
            let v0 = max(0, rawMinV), v1 = min(cam.height, rawMaxV)
            let bw = u1 - u0, bh = v1 - v0
            guard bw >= cam.width * 0.08, bh >= cam.height * 0.08 else { continue }
            let rawArea = max(1, (rawMaxU - rawMinU) * (rawMaxV - rawMinV))
            let vis = (bw * bh) / rawArea
            guard vis >= 0.55 else { continue }
            let centerDist = hypot(((u0 + u1) / 2 / cam.width) - 0.5, ((v0 + v1) / 2 / cam.height) - 0.5)
            let areaFrac = (bw * bh) / (cam.width * cam.height)
            let ideal = 1.0 - min(1.0, abs(areaFrac - 0.35) / 0.45)
            let avgDepth = depths.reduce(0, +) / Double(depths.count)
            let score = vis * 2.0 + ideal * 1.4 - centerDist * 1.2 - min(1.0, avgDepth / 8.0) * 0.4
            if best == nil || score > best!.score {
                best = (score, cam, CGRect(x: u0, y: v0, width: bw, height: bh))
            }
        }
        guard let pick = best, let cg = UIImage(contentsOfFile: pick.cam.record.file.path)?.cgImage else { return nil }
        let sx = Double(cg.width) / pick.cam.width
        let sy = Double(cg.height) / pick.cam.height
        let padX = pick.box.width * 0.16 * sx
        let padY = pick.box.height * 0.16 * sy
        let cropRect = CGRect(
            x: max(0, pick.box.minX * sx - padX),
            y: max(0, pick.box.minY * sy - padY),
            width: min(Double(cg.width), pick.box.maxX * sx + padX) - max(0, pick.box.minX * sx - padX),
            height: min(Double(cg.height), pick.box.maxY * sy + padY) - max(0, pick.box.minY * sy - padY)
        ).integral
        guard cropRect.width >= 48, cropRect.height >= 48, let cropped = cg.cropping(to: cropRect) else { return nil }
        return UIImage(cgImage: cropped).jpegData(compressionQuality: 0.85)
    }

    // MARK: - 任意多边形接触阴影 AO 烘焙

    private static func bakeFloorAO(room: Room, floorY: Double, resolution: Int = 256) -> Data? {
        guard room.polygon.count >= 3 else { return nil }
        let xs = room.polygon.map(\.x), zs = room.polygon.map(\.z)
        guard let minX = xs.min(), let maxX = xs.max(), let minZ = zs.min(), let maxZ = zs.max() else { return nil }
        let spanX = max(0.1, maxX - minX), spanZ = max(0.1, maxZ - minZ)
        let res = CGFloat(resolution)
        func toPx(_ x: Double, _ z: Double) -> CGPoint {
            CGPoint(x: CGFloat((x - minX) / spanX) * (res - 1), y: CGFloat((z - minZ) / spanZ) * (res - 1))
        }

        let gray = CGColorSpaceCreateDeviceGray()
        guard let ctx = CGContext(data: nil, width: resolution, height: resolution, bitsPerComponent: 8, bytesPerRow: resolution, space: gray, bitmapInfo: 0) else { return nil }
        ctx.setFillColor(gray: 0, alpha: 1)
        ctx.fill(CGRect(x: 0, y: 0, width: res, height: res))

        // 墙角 AO 描边
        ctx.beginPath()
        ctx.move(to: toPx(room.polygon[0].x, room.polygon[0].z))
        for p in room.polygon.dropFirst() { ctx.addLine(to: toPx(p.x, p.z)) }
        ctx.closePath()
        ctx.setStrokeColor(gray: 0.53, alpha: 1)
        ctx.setLineWidth(max(4, res / 28))
        ctx.strokePath()

        // 落地家具接触阴影
        for f in room.furniture {
            if f.pose.y - f.size.height / 2 > floorY + 0.14 { continue }
            let hx = f.size.width * 0.56, hz = f.size.depth * 0.56
            let c = cos(f.pose.yaw), s = sin(f.pose.yaw)
            let pts: [(Double, Double)] = [(-1, -1), (1, -1), (1, 1), (-1, 1)].map { ax, az in
                (f.pose.x + ax * hx * c + az * hz * s, f.pose.z + az * hz * c - ax * hx * s)
            }
            ctx.beginPath()
            ctx.move(to: toPx(pts[0].0, pts[0].1))
            for pt in pts.dropFirst() { ctx.addLine(to: toPx(pt.0, pt.1)) }
            ctx.closePath()
            let strength = CGFloat(max(95.0, min(195.0, 110.0 + f.size.height * 38.0)) / 255.0)
            ctx.setFillColor(gray: strength, alpha: 1)
            ctx.fillPath()
        }

        guard let occImg = ctx.makeImage() else { return nil }
        let ciContext = CIContext(options: nil)
        let baseCI = CIImage(cgImage: occImg)
        let tight = baseCI.applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: res * 0.025])
            .cropped(to: baseCI.extent)
        let wide = baseCI.applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: res * 0.075])
            .cropped(to: baseCI.extent)
        guard let tightCG = ciContext.createCGImage(tight, from: baseCI.extent),
              let wideCG = ciContext.createCGImage(wide, from: baseCI.extent) else { return nil }

        func grayBytes(_ cg: CGImage) -> [UInt8]? {
            var buf = [UInt8](repeating: 0, count: resolution * resolution)
            guard let g = CGContext(data: &buf, width: resolution, height: resolution, bitsPerComponent: 8, bytesPerRow: resolution, space: gray, bitmapInfo: 0) else { return nil }
            g.draw(cg, in: CGRect(x: 0, y: 0, width: res, height: res))
            return buf
        }
        guard let tb = grayBytes(tightCG), let wb = grayBytes(wideCG) else { return nil }

        let windows = room.surfaces.filter { $0.kind == "window" }.map { toPx($0.pose.x, $0.pose.z) }
        let radSq = Double(res * 0.55) * Double(res * 0.55)
        var rgba = [UInt8](repeating: 0, count: resolution * resolution * 4)
        for y in 0..<resolution {
            for x in 0..<resolution {
                let i = y * resolution + x
                var alpha = min(185.0, Double(tb[i]) * 0.58 + Double(wb[i]) * 0.42)
                if !windows.isEmpty && alpha > 0 {
                    let minD2 = windows.map { let dx = Double(x) - Double($0.x); let dy = Double(y) - Double($0.y); return dx * dx + dy * dy }.min() ?? radSq
                    if minD2 < radSq { alpha *= (0.68 + 0.32 * (minD2 / radSq)) }
                }
                rgba[i * 4] = 24
                rgba[i * 4 + 1] = 21
                rgba[i * 4 + 2] = 18
                rgba[i * 4 + 3] = UInt8(max(0, min(255, Int(alpha))))
            }
        }
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let outCG = CGImage(
                width: resolution, height: resolution, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: resolution * 4, space: cs,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
              ) else { return nil }
        return UIImage(cgImage: outCG).pngData()
    }
}
