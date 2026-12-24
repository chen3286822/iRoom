#if !targetEnvironment(simulator)
import ARKit
import SwiftUI

// Own the two planes. Never retain an ARFrame or the camera's buffer pool.
struct DepthSample {
    let width: Int
    let height: Int
    let source: String
    let meters: [Float]
    let confidence: [UInt8]

    init?(_ frame: ARFrame) {
        guard let depth = frame.sceneDepth ?? frame.smoothedSceneDepth,
              let quality = depth.confidenceMap else { return nil }
        source = frame.sceneDepth == nil ? "smoothedSceneDepth" : "sceneDepth"
        let map = depth.depthMap
        width = CVPixelBufferGetWidth(map)
        height = CVPixelBufferGetHeight(map)
        guard CVPixelBufferGetWidth(quality) == width, CVPixelBufferGetHeight(quality) == height,
              CVPixelBufferGetPixelFormatType(map) == kCVPixelFormatType_DepthFloat32,
              CVPixelBufferGetPixelFormatType(quality) == kCVPixelFormatType_OneComponent8,
              let z: [Float] = Self.copyRows(map), let c: [UInt8] = Self.copyRows(quality)
        else { return nil }
        meters = z
        confidence = c
    }

    private static func copyRows<T>(_ buffer: CVPixelBuffer) -> [T]? {
        guard CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        var output = [T]()
        output.reserveCapacity(w * h)
        for y in 0..<h {
            let row = base.advanced(by: y * CVPixelBufferGetBytesPerRow(buffer))
            output.append(contentsOf: UnsafeBufferPointer(start: row.assumingMemoryBound(to: T.self), count: w))
        }
        return output
    }

    var payload: Data {
        // iPhone uses little-endian IEEE Float32.
        var result = meters.withUnsafeBytes { Data($0) }
        result.append(contentsOf: confidence)
        return result
    }
}

struct CoverageMask {
    let image: CGImage
    let projection: CGAffineTransform
    let hint: String
}

struct CoverageOverlay: View {
    let mask: CoverageMask
    var body: some View {
        Canvas { context, size in
            context.scaleBy(x: size.width, y: size.height)
            context.concatenate(mask.projection)
            context.draw(Image(decorative: mask.image, scale: 1), in: CGRect(x: 0, y: 0, width: 1, height: 1))
        }
        .clipped().allowsHitTesting(false).accessibilityHidden(true)
    }
}

struct SurfaceCoverage {
    private struct Cell {
        var firstDirection: SIMD3<Float>?
        var complete = false
    }
    private var cells = [SIMD3<Int32>: Cell]()
    private let maxCells = 180_000

    // Local luma differences on the original sensor image. A sharp background
    // cannot supply texture evidence for a different cell in the foreground.
    private func detail(_ luma: UnsafePointer<UInt8>, stride: Int, x: Int, y: Int) -> Bool {
        var contrast = 0
        for dy in Swift.stride(from: -6, through: 6, by: 2) {
            for dx in Swift.stride(from: -6, through: 6, by: 2) {
                let i = (y + dy) * stride + x + dx
                let v = Int(luma[i])
                contrast += abs(2 * v - Int(luma[i-1]) - Int(luma[i+1]))
                contrast += abs(2 * v - Int(luma[i-stride]) - Int(luma[i+stride]))
            }
        }
        return contrast >= 490
    }

    mutating func render(frame: ARFrame, depth: DepthSample, savedWidth: Int?,
                         orientation: UIInterfaceOrientation, viewport: CGSize) -> CoverageMask? {
        guard viewport.width > 0, viewport.height > 0 else { return nil }
        let buffer = frame.capturedImage
        guard CVPixelBufferGetPlaneCount(buffer) >= 1,
              CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let luma = CVPixelBufferGetBaseAddressOfPlane(buffer, 0)?.assumingMemoryBound(to: UInt8.self) else { return nil }
        let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        let iw = CVPixelBufferGetWidthOfPlane(buffer, 0), ih = CVPixelBufferGetHeightOfPlane(buffer, 0)
        let k = frame.camera.intrinsics, pose = frame.camera.transform
        let w = depth.width / 3, h = depth.height / 3
        guard w > 0, h > 0 else { return nil }
        // Premultiplied RGBA. Green is deliberately the least intrusive.
        let colors: [[UInt8]] = [[43, 46, 50, 65], [105, 13, 20, 112], [105, 44, 4, 110],
                                 [93, 76, 7, 98], [4, 45, 27, 50]]
        let hints = ["深度不可靠，请换角度", "缓慢移动，补拍红色区域", "靠近橙色区域并稳住手机",
                     "向侧面移动，补拍黄色区域", "中央区域已采集，可继续移动"]
        var rgba = [UInt8]()
        rgba.reserveCapacity(w * h * 4)
        var counts = [Int](repeating: 0, count: colors.count)
        for y in 0..<h {
            for x in 0..<w {
                let px = (2*x+1) * depth.width / (2*w)
                let py = (2*y+1) * depth.height / (2*h)
                let i = py * depth.width + px
                let z = depth.meters[i]
                var state = 0
                if depth.confidence[i] == 2, z.isFinite, z >= 0.25, z <= 6.5 {
                    let u = (Float(px) + 0.5) * Float(iw) / Float(depth.width)
                    let v = (Float(py) + 0.5) * Float(ih) / Float(depth.height)
                    let ray = SIMD4<Float>((u-k.columns.2.x)/k.columns.0.x,
                                           (k.columns.2.y-v)/k.columns.1.y, -1, 0)
                    let d = pose * ray
                    let p = (pose.columns.3 + d * z) * 16
                    let key = SIMD3<Int32>(Int32(floor(p.x)), Int32(floor(p.y)), Int32(floor(p.z)))
                    var cell = cells[key] ?? Cell()
                    if let width = savedWidth, !cell.complete, cells[key] != nil || cells.count < maxCells {
                        let density = k.columns.0.x * Float(width) / Float(iw) / z
                        if density >= 650, u >= 8, v >= 8, u < Float(iw-8), v < Float(ih-8),
                           detail(luma, stride: stride, x: Int(u), y: Int(v)) {
                            let center = (SIMD3<Float>(key) + 0.5) / 16
                            let eye = pose.columns.3
                            let direction = simd_normalize(center - SIMD3<Float>(eye.x, eye.y, eye.z))
                            if let first = cell.firstDirection {
                                cell.complete = simd_dot(first, direction) < 0.982
                            } else {
                                cell.firstDirection = direction
                            }
                        }
                        cells[key] = cell
                    }
                    if cells[key] == nil { state = 1 }
                    else if cell.complete { state = 4 }
                    else { state = cell.firstDirection == nil ? 2 : 3 }
                }
                rgba.append(contentsOf: colors[state])
                if abs(2*x-w) < w/3 && abs(2*y-h) < h/3 { counts[state] += 1 }
            }
        }
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let image = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: 4*w, space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { return nil }
        let dominant = counts.indices.max { counts[$0] < counts[$1] } ?? 0
        return CoverageMask(image: image, projection: frame.displayTransform(for: orientation, viewportSize: viewport),
                            hint: hints[dominant])
    }
}
#endif
