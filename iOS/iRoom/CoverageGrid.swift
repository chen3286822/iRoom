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
