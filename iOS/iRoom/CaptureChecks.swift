import Foundation
import simd

// Shared by the device capture path and Mac fault-injection tests.
enum CaptureChecks {
    static func calibrated(_ pose: simd_float4x4, _ k: simd_float3x3, width: Int, height: Int) -> Bool {
        for i in 0..<4 {
            for j in 0..<4 where !pose[i][j].isFinite { return false }
        }
        for i in 0..<3 {
            for j in 0..<3 where !k[i][j].isFinite { return false }
        }
        return pose[0].w == 0 && pose[1].w == 0 && pose[2].w == 0 && abs(pose[3].w - 1) <= 1e-6
            && k[0].x > 0 && k[1].y > 0 && k[2].z == 1
            && k[2].x >= 0 && k[2].x < Float(width) && k[2].y >= 0 && k[2].y < Float(height)
    }

    static func stillRejection(tracking: Bool, timestamp: Double, preview: Double,
                               exposure: Double, bias: Double, width: Int, height: Int,
                               resolution: CGSize, previewPixels: Int) -> String? {
        guard tracking else { return "tracking" }
        guard timestamp.isFinite, timestamp >= preview, timestamp - preview < 2 else { return "timestamp" }
        guard exposure.isFinite, exposure > 0 else { return "exposure" }
        guard bias.isFinite else { return "bias" }
        guard width > 0, height > 0, width <= 8192, height <= 8192,
              width * height <= 32_000_000, width * height > previewPixels else { return "pixels" }
        guard resolution.width == CGFloat(width), resolution.height == CGFloat(height) else { return "resolution" }
        return nil
    }

    static func fits(used: Int, adding: Int, stillUsed: Int? = nil) -> Bool {
        guard adding >= 0, used >= 0, adding <= 1000 * 1024 * 1024 - used else { return false }
        guard let stillUsed else { return true }
        return stillUsed >= 0 && adding <= 400 * 1024 * 1024 - stillUsed
    }

    // Each index has a unique path inside a per-room directory.
    static func writePair(depth: Data, image: Data, to photo: URL) throws {
        let bin = photo.deletingPathExtension().appendingPathExtension("bin")
        try depth.write(to: bin, options: .atomic)
        do {
            try image.write(to: photo, options: .atomic)
        } catch {
            try? FileManager.default.removeItem(at: bin)
            throw error
        }
    }
}
