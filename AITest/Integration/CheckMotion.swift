import Foundation

// Run with ScanMotion.swift on macOS before the device test.
@main
enum CheckMotion {
    static func main() {
        var data = ScanMotion()
        for i in 0..<260 {
            let time = Double(i) / 100
            data.gyro.append(time, 1, -2, 3)
            data.accel.append(time + 0.006, 1, -2, 3)
        }
        precondition(data.gyro.bytes.count == 260 * 20)
        precondition(data.gyro.bytes.prefix(12) == Data([0,0,0,0,0,0,0,0,0,0,128,63]))
        precondition(data.windows(0.104, 0.01) == ["gyro": [7, 15], "accel": [6, 14]])
        precondition(data.windows(0.154, 0.01) == ["gyro": [12, 20], "accel": [11, 19]])
        precondition(data.gyro.window(at: 0, exposure: 0.01).isEmpty)
        precondition(data.accel.window(at: 2.59, exposure: 0.02).isEmpty)
        var gap = MotionChannel()
        for t in [0.0, 0.01, 0.02, 0.08, 0.09, 0.09, 0.07, .nan] {
            gap.append(t, 0, 0, 0)
        }
        precondition(gap.times.count == 5)
        precondition(gap.window(at: 0.045, exposure: 0.01).isEmpty)
        print("Motion packing and window checks passed")
    }
}
