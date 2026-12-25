import simd

@main
struct CheckCoverage {
    static func main() {
        var grid = CoverageGrid(limit: 2)
        let wall = SIMD3<Float>(0.03125, 0.03125, -0.96875)
        func sample(_ x: Float, _ density: Float? = 900, _ sharp: Bool = true,
                    _ point: SIMD3<Float>? = nil) -> CoverageGrid.State {
            grid.sample(point: point ?? wall, eye: [x + wall.x, wall.y, wall.z + 1],
                        savedDensity: density, detail: sharp)
        }
        precondition(sample(0, nil) == .missing)
        precondition(sample(0, 649) == .detail)
        precondition(sample(0.4, 900, false) == .detail)
        for _ in 0..<150 { precondition(sample(0) == .parallax) }
        precondition(sample(0.4, nil) == .parallax)
        precondition(sample(0.4, 400) == .parallax)
        precondition(sample(-0.12) == .parallax)
        precondition(sample(0.12) == .complete)
        let foreground = wall + [0, 0, 0.4]
        precondition(sample(0, nil, true, foreground) == .missing)
        precondition(sample(0, 900, false, foreground) == .detail)
        precondition(sample(0, nil) == .complete)
        precondition(sample(0, 900, true, wall + [1, 0, 0]) == .missing)
        grid = CoverageGrid()
        precondition(sample(0, nil) == .missing)
        precondition(sample(0) == .parallax && sample(0.25) == .complete)
        precondition(sample(0, nil, true, [.nan, 0, 0]) == .unknown)
        // Same surface at 1 m, initially centered, then 25 cm lateral translation.
        // Padded rows catch accidental use of the image width as the row stride.
        grid = CoverageGrid()
        let texture = (0..<(640 * 64)).map { UInt8(($0 % 2) * 180) }
        func observe(_ shift: Float, _ px: Int, z: Float = 1, confidence: UInt8 = 2,
                     saved: Int? = 601, pixels: [UInt8] = texture) -> CoverageGrid.State {
            var k = matrix_identity_float3x3
            k[0].x = 800
            k[1].y = 800
            k[2] = [300.5, 32.5, 1]
            var pose = matrix_identity_float4x4
            pose[3] = [shift + 0.03125, 0.03125, 0.03125, 1]
            return pixels.withUnsafeBufferPointer {
                grid.observe(px: px, py: 32, depthWidth: 601, depthHeight: 64, z: z,
                             confidence: confidence, k: k, pose: pose, savedWidth: saved,
                             luma: $0.baseAddress!, stride: 640, iw: 601, ih: 64)
            }
        }
        let flat = [UInt8](repeating: 80, count: texture.count)
        precondition(observe(0, 300, saved: nil) == .missing)
        precondition(observe(0, 300, pixels: flat) == .detail)
        precondition(observe(0, 300, saved: 400) == .detail)
        precondition(observe(0, 300) == .parallax)
        precondition(observe(0.25, 100, saved: nil) == .parallax)
        precondition(observe(0.25, 100) == .complete)
        for z: Float in [0, 0.24, 6.51, .nan, .infinity] {
            precondition(observe(0, 300, z: z, saved: nil) == .unknown)
        }
        for c: UInt8 in [0, 1, 3] {
            precondition(observe(0, 300, confidence: c, saved: nil) == .unknown)
        }
        precondition(observe(0, 300, z: 0.5, saved: nil) == .missing)
        precondition(observe(0, 300, saved: nil) == .complete)
        grid = CoverageGrid()
        precondition(observe(0, 300, saved: nil) == .missing)
        print("Coverage grid checks passed")
    }
}
