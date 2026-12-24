import Foundation
#if os(iOS)
import CoreMotion
#endif

// Each channel keeps its own measured sample times. No assumed constant cadence.
struct MotionChannel {
    private(set) var bytes = Data()
    private(set) var times = [Double]()
    static let limit = 300_000

    mutating func append(_ t: Double, _ x: Double, _ y: Double, _ z: Double) {
        guard times.count < Self.limit, t.isFinite, t >= 0, t > (times.last ?? -1),
              Float(x).isFinite, Float(y).isFinite, Float(z).isFinite else { return }
        times.append(t)
        withUnsafeBytes(of: t.bitPattern.littleEndian) { bytes.append(contentsOf: $0) }
        for v in [x, y, z] {
            withUnsafeBytes(of: Float(v).bitPattern.littleEndian) { bytes.append(contentsOf: $0) }
        }
    }

    // ARFrame does not specify a rolling-shutter row or exposure phase. Bracket
    // both possible sides of its timestamp and never extrapolate across a gap.
    func window(at t: Double, exposure: Double) -> [Int] {
        guard exposure > 0, exposure.isFinite else { return [] }
        let radius = exposure + 0.02
        var low = 0, high = times.count
        while low < high {
            let mid = (low + high) / 2
            if times[mid] <= t - radius { low = mid + 1 } else { high = mid }
        }
        guard low > 0 else { return [] }
        let first = low - 1
        var last = first
        while times[last] < t + radius {
            guard last + 1 < times.count, times[last+1] - times[last] <= 0.04 else { return [] }
            last += 1
        }
        return [first, last + 1]
    }
}

struct ScanMotion {
    var gyro = MotionChannel()
    var accel = MotionChannel()

    func windows(_ t: Double, _ exposure: Double) -> [String: [Int]] {
        ["gyro": gyro.window(at: t, exposure: exposure),
         "accel": accel.window(at: t, exposure: exposure)]
    }
}

#if os(iOS)
// One recorder per room. Closing a recorder seals its data even if Core Motion
// delivers a late callback. Only the two tiny appends run under the lock.
final class MotionRecorder: @unchecked Sendable {
    private let manager = CMMotionManager()
    private let queue = OperationQueue()
    private let lock = NSLock()
    private var samples = ScanMotion()
    private var closed = false

    func start() {
        queue.maxConcurrentOperationCount = 1
        queue.qualityOfService = .userInitiated
        if manager.isGyroAvailable {
            manager.gyroUpdateInterval = 0.01
            manager.startGyroUpdates(to: queue) { [weak self] data, _ in
                guard let self, let data else { return }
                let r = data.rotationRate
                self.lock.lock()
                defer { self.lock.unlock() }
                if !self.closed { self.samples.gyro.append(data.timestamp, r.x, r.y, r.z) }
            }
        }
        if manager.isAccelerometerAvailable {
            manager.accelerometerUpdateInterval = 0.01
            manager.startAccelerometerUpdates(to: queue) { [weak self] data, _ in
                guard let self, let data else { return }
                let a = data.acceleration
                self.lock.lock()
                defer { self.lock.unlock() }
                if !self.closed { self.samples.accel.append(data.timestamp, a.x, a.y, a.z) }
            }
        }
    }

    func status(at time: Double) -> String {
        lock.lock()
        defer { lock.unlock() }
        if samples.gyro.times.count >= MotionChannel.limit || samples.accel.times.count >= MotionChannel.limit {
            return "IMU 已满"
        }
        guard let g = samples.gyro.times.last, let a = samples.accel.times.last,
              abs(time - g) < 0.15, abs(time - a) < 0.15 else { return "IMU 缺样" }
        return "IMU 记录中"
    }

    @discardableResult
    func stop() -> ScanMotion {
        manager.stopGyroUpdates()
        manager.stopAccelerometerUpdates()
        lock.lock()
        defer { lock.unlock() }
        closed = true
        return samples
    }
}
#endif
