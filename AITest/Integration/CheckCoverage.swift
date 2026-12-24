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
        print("Coverage grid checks passed")
    }
}
