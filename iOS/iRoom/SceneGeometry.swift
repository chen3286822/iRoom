import CoreGraphics
import Foundation
import simd

extension Pose {
    var scenePosition: SIMD3<Float> { [Float(x), Float(y), Float(z)] }
    var sceneOrientation: simd_quatf { simd_quatf(angle: Float(yaw), axis: [0, 1, 0]) }
}

extension Size3 {
    var sceneSize: SIMD3<Float> { [Float(width), Float(height), Float(depth)] }

    func fitModel(center: SIMD3<Float>, extents: SIMD3<Float>) -> (scale: SIMD3<Float>, offset: SIMD3<Float>)? {
        let scale = sceneSize / extents
        let offset = -center * scale
        guard (0..<3).allSatisfy({ scale[$0].isFinite && scale[$0] > 0 && offset[$0].isFinite }) else {
            return nil
        }
        return (scale, offset)
    }
}

extension Room {
    // polygon 仅包含 x、z。取墙底中位数，保留扫描坐标系中的真实楼面高度。
    var floorHeight: Float {
        let levels = surfaces.filter { $0.kind == "wall" }
            .map { $0.pose.y - $0.size.height / 2 }.sorted()
        if !levels.isEmpty { return Float(levels[levels.count / 2]) }
        return Float(furniture.map { $0.pose.y - $0.size.height / 2 }.min() ?? 0)
    }

    // 耳切法兼容凹形房间；在 x-z 平面按顺时针排列，使三角形正面朝上。
    var floorTriangles: [UInt32] {
        func cross(_ i: Int, _ j: Int, _ k: Int) -> Double {
            let a = polygon[i], b = polygon[j], c = polygon[k]
            return (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x)
        }

        var ring = Array(polygon.indices)
        let area = ring.dropFirst().reduce(0.0) { $0 + cross(0, $1 - 1, $1) }
        if area > 0 { ring.reverse() }
        var triangles = [UInt32]()
        let epsilon = 1e-8
        while ring.count >= 3 {
            let count = ring.count
            for i in ring.indices {
                let a = ring[(i + count - 1) % count], b = ring[i], c = ring[(i + 1) % count]
                let turn = cross(a, b, c)
                if abs(turn) <= epsilon {
                    ring.remove(at: i)
                    break
                }
                guard turn < 0 else { continue }
                let blocked = ring.contains { p in
                    p != a && p != b && p != c && cross(a, b, p) <= epsilon &&
                        cross(b, c, p) <= epsilon && cross(c, a, p) <= epsilon
                }
                if !blocked {
                    triangles += [UInt32(a), UInt32(b), UInt32(c)]
                    ring.remove(at: i)
                    break
                }
            }
            if ring.count == count { return [] }
        }
        return triangles
    }
}

extension Surface {
    // 在墙的局部 x-y 平面裁出门窗和通道，兼容同一面墙上多个开口。
    func wallPanels(excluding apertures: [Surface]) -> [CGRect] {
        var panels = [CGRect(x: -size.width / 2, y: -size.height / 2,
                             width: size.width, height: size.height)]
        for aperture in apertures {
            let delta = sceneOffset(of: aperture.pose)
            guard abs(delta.z) < max(0.12, size.depth / 2),
                  abs(cos(aperture.pose.yaw - pose.yaw)) > 0.99 else { continue }
            let hole = CGRect(x: delta.x - aperture.size.width / 2,
                              y: delta.y - aperture.size.height / 2,
                              width: aperture.size.width, height: aperture.size.height)
            panels = panels.flatMap { panel -> [CGRect] in
                let cut = panel.intersection(hole)
                guard !cut.isEmpty else { return [panel] }
                return [
                    CGRect(x: panel.minX, y: panel.minY, width: cut.minX - panel.minX, height: panel.height),
                    CGRect(x: cut.maxX, y: panel.minY, width: panel.maxX - cut.maxX, height: panel.height),
                    CGRect(x: cut.minX, y: panel.minY, width: cut.width, height: cut.minY - panel.minY),
                    CGRect(x: cut.minX, y: cut.maxY, width: cut.width, height: panel.maxY - cut.maxY)
                ].filter { $0.width > 0.001 && $0.height > 0.001 }
            }
        }
        return panels
    }

    private func sceneOffset(of other: Pose) -> SIMD3<Double> {
        let x = other.x - pose.x, z = other.z - pose.z
        return [x * cos(pose.yaw) - z * sin(pose.yaw), other.y - pose.y,
                x * sin(pose.yaw) + z * cos(pose.yaw)]
    }
}
