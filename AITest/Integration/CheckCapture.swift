import Foundation
import simd

@main
enum CheckCapture {
    static func main() throws {
        var pose = matrix_identity_float4x4
        var k = matrix_identity_float3x3
        func calibrated() -> Bool { CaptureChecks.calibrated(pose, k, width: 1920, height: 1440) }
        precondition(calibrated())
        pose[3].w = 1.0000002
        precondition(calibrated())
        pose[0].w = 0.001
        precondition(!calibrated())
        pose = matrix_identity_float4x4
        pose[3].x = .nan
        precondition(!calibrated())
        pose = matrix_identity_float4x4
        k[2].x = 1920
        precondition(!calibrated())
        k[2].x = 960
        k[0].x = 0
        precondition(!calibrated())
        k[0].x = .infinity
        precondition(!calibrated())

        func rejection(_ stamp: Double = 10, normal: Bool = true, duration: Double = 0.01,
                       bias: Double = 0, width: Int = 4032, calibratedWidth: Int = 4032) -> String? {
            CaptureChecks.stillRejection(tracking: normal, timestamp: stamp, preview: 10,
                exposure: duration, bias: bias, width: width, height: 3024,
                resolution: CGSize(width: Double(calibratedWidth), height: 3024), previewPixels: 1920 * 1440)
        }
        precondition(rejection() == nil && rejection(10.3) == nil)
        precondition(rejection(normal: false) == "tracking")
        for stamp in [10 - 4.1e-8, 12, .nan, .infinity] {
            precondition(rejection(stamp) == "timestamp")
        }
        precondition(rejection(duration: 0) == "exposure")
        precondition(rejection(bias: .nan) == "bias")
        precondition(rejection(width: 800) == "pixels")
        precondition(rejection(calibratedWidth: 1920) == "resolution")
        let mb = 1024 * 1024
        precondition(CaptureChecks.fits(used: 999 * mb, adding: mb, stillUsed: 399 * mb))
        precondition(!CaptureChecks.fits(used: 999 * mb, adding: mb + 1))
        precondition(!CaptureChecks.fits(used: 400 * mb, adding: 1, stillUsed: 400 * mb))

        let fm = FileManager.default
        let root = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
        let photo = root.appendingPathComponent("frame.jpg")
        let depth = root.appendingPathComponent("frame.bin")
        // Force the second atomic write to fail after the depth write.
        try fm.createDirectory(at: photo, withIntermediateDirectories: false)
        try Data([1]).write(to: photo.appendingPathComponent("block"))
        do {
            try CaptureChecks.writePair(depth: Data([7]), image: Data([8]), to: photo)
            fatalError("Expected JPEG write failure")
        } catch { precondition(!fm.fileExists(atPath: depth.path)) }
        try fm.removeItem(at: photo)
        try CaptureChecks.writePair(depth: Data([7]), image: Data([8]), to: photo)
        let written = try Data(contentsOf: depth)
        precondition(written == Data([7]))

        let output = root.appendingPathComponent("result.zip")
        let inputs = [("images/test.jpg", photo), ("depth/test.bin", depth)]
        let entries = [("capture.json", Data("{}".utf8))]
        for existing in [false, true] {
            if existing { try ZipArchive.write(entries: entries, photos: inputs, to: output) }
            let previous = try? Data(contentsOf: output)
            let before = try Set(fm.contentsOfDirectory(atPath: root.path))
            do {
                try ZipArchive.write(entries: entries, photos: inputs + [("missing", root.appendingPathComponent("missing"))], to: output)
                fatalError("Expected missing file failure")
            } catch {
                let after = try Set(fm.contentsOfDirectory(atPath: root.path))
                precondition(before == after && (try? Data(contentsOf: output)) == previous)
            }
        }
    }
}
