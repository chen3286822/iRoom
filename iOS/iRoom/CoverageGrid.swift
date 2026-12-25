import simd

// View directions are measured from the camera to a fixed cell center.
// Looking around from one spot must not generate parallax.
struct CoverageGrid {
    enum State: Int { case unknown, missing, detail, parallax, complete }

    private struct Cell {
        var a: SIMD3<Float>?
        var b: SIMD3<Float>?
        var complete = false

        mutating func accept(_ direction: SIMD3<Float>) {
            guard let a else { a = direction; return }
            let da = simd_dot(a, direction)
            let db = b.map { simd_dot($0, direction) } ?? 1
            if min(da, db) < 0.982 {
                complete = true
            } else if let b {
                // Retain the widest observed pair, including a left/right sweep
                // whose endpoints are each close to the initial middle view.
                if min(da, db) < simd_dot(a, b) {
                    if da < db { self.b = direction } else { self.a = direction }
                }
            } else {
                b = direction
            }
        }
    }

    private var cells = [SIMD3<Int32>: Cell]()
    private let limit: Int
    init(limit: Int = 180_000) { self.limit = limit }

    // Local luma differences on the original sensor image. A sharp background
    // cannot supply texture evidence for a different cell in the foreground.
    private static func detail(_ luma: UnsafePointer<UInt8>, stride: Int, x: Int, y: Int) -> Bool {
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

    // Validate the current depth sample before consulting any previously completed cell.
    mutating func observe(px: Int, py: Int, depthWidth: Int, depthHeight: Int,
                          z: Float, confidence: UInt8, k: simd_float3x3, pose: simd_float4x4,
                          savedWidth: Int?, luma: UnsafePointer<UInt8>, stride: Int, iw: Int, ih: Int) -> State {
        guard confidence == 2, z.isFinite, z >= 0.25, z <= 6.5 else { return .unknown }
        let u = (Float(px) + 0.5) * Float(iw) / Float(depthWidth)
        let v = (Float(py) + 0.5) * Float(ih) / Float(depthHeight)
        let ray = SIMD4<Float>((u-k.columns.2.x)/k.columns.0.x,
                               (k.columns.2.y-v)/k.columns.1.y, -1, 0)
        let eye = pose.columns.3
        let p = eye + (pose * ray) * z
        let density = savedWidth.map { k.columns.0.x * Float($0) / Float(iw) / z }
        return sample(point: [p.x, p.y, p.z], eye: [eye.x, eye.y, eye.z], savedDensity: density,
                      detail: u >= 8 && v >= 8 && u < Float(iw-8) && v < Float(ih-8)
                          && Self.detail(luma, stride: stride, x: Int(u), y: Int(v)))
    }

    mutating func sample(point: SIMD3<Float>, eye: SIMD3<Float>, savedDensity: Float?,
                         detail: @autoclosure () -> Bool) -> State {
        let p = point * 16
        guard abs(p.x) < 2e9, abs(p.y) < 2e9, abs(p.z) < 2e9 else { return .unknown }
        let key = SIMD3<Int32>(p.rounded(.down))
        let prior = cells[key]
        if prior?.complete == true { return .complete }
        guard let density = savedDensity else {
            guard let prior else { return .missing }
            return prior.a == nil ? .detail : .parallax
        }
        guard prior != nil || cells.count < limit else { return .missing }
        var cell = prior ?? Cell()
        if density >= 650, detail() {
            let center = (SIMD3<Float>(key) + 0.5) / 16
            cell.accept(simd_normalize(center - eye))
        }
        cells[key] = cell
        return cell.complete ? .complete : cell.a == nil ? .detail : .parallax
    }
}
