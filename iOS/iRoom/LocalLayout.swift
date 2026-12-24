import Foundation

// Local footprint checks. The server additionally checks circulation before
// applying any local draft to an already synchronized room.
private struct Footprint {
    let center: Point
    let u: Point
    let v: Point
    let width: Double
    let depth: Double

    init(_ pose: Pose, _ size: Size3, clearance: Double = 0) {
        center = Point(x: pose.x, z: pose.z)
        u = Point(x: cos(pose.yaw), z: -sin(pose.yaw))
        v = Point(x: sin(pose.yaw), z: cos(pose.yaw))
        width = size.width / 2 + (clearance > 0 ? 0.1 : 0)
        depth = size.depth / 2 + clearance
    }

    var corners: [Point] {
        let a = SplitGeometry.mul(u, width)
        let b = SplitGeometry.mul(v, depth)
        let left = SplitGeometry.sub(center, a)
        let right = SplitGeometry.add(center, a)
        return [SplitGeometry.sub(left, b), SplitGeometry.sub(right, b),
                SplitGeometry.add(right, b), SplitGeometry.add(left, b)]
    }

    func radius(_ axis: Point) -> Double {
        width * abs(SplitGeometry.dot(u, axis)) + depth * abs(SplitGeometry.dot(v, axis))
    }

    func overlaps(_ other: Footprint) -> Bool {
        let delta = SplitGeometry.sub(center, other.center)
        return [u, v, other.u, other.v].allSatisfy { axis in
            abs(SplitGeometry.dot(delta, axis)) < radius(axis) + other.radius(axis) - 1e-6
        }
    }

    // Clip a boundary segment to the open rectangle. This catches concave
    // boundaries that cut the interior although all four corners are inside.
    func cuts(_ start: Point, _ end: Point) -> Bool {
        var low = 0.0, high = 1.0
        for (axis, extent) in [(u, width), (v, depth)] {
            let p = SplitGeometry.dot(SplitGeometry.sub(start, center), axis)
            let d = SplitGeometry.dot(SplitGeometry.sub(end, start), axis)
            let limit = extent - 1e-6
            if abs(d) < 1e-9 {
                if abs(p) >= limit { return false }
            } else {
                let a = (-limit - p) / d
                let b = (limit - p) / d
                low = max(low, min(a, b))
                high = min(high, max(a, b))
                if low >= high { return false }
            }
        }
        return true
    }
}

extension Room {
    func checkLayout(_ poses: [String: Pose]) throws {
        let ids = Set(furniture.map(\.id))
        guard !poses.isEmpty, ids.count == furniture.count, Set(poses.keys).isSubset(of: ids),
              polygon.count >= 3, SplitGeometry.area(polygon) > 0 else {
            throw Notice("请检查房间边界与家具编号，至少移动一件家具")
        }
        let margins = ["door": 0.85, "opening": 0.75, "window": 0.30]
        let obstacles = surfaces.map { Footprint($0.pose, $0.size, clearance: margins[$0.kind] ?? 0) }
        let boxes = furniture.map { Footprint(poses[$0.id] ?? $0.pose, $0.size) }
        for i in furniture.indices {
            let item = furniture[i]
            guard let pose = poses[item.id] else { continue }
            guard item.movable, pose.y == item.pose.y,
                  [pose.x, pose.y, pose.z, pose.yaw].allSatisfy({ $0.isFinite }) else {
                throw Notice("不能移动固定家具或改变家具高度")
            }
            let box = boxes[i]
            guard box.corners.allSatisfy({ SplitGeometry.inside($0, polygon) }),
                  !polygon.indices.contains(where: { box.cuts(polygon[$0], polygon[($0+1) % polygon.count]) }),
                  !obstacles.contains(where: { box.overlaps($0) }) else {
                throw Notice("「\(item.name)」超出房间或挡住墙、门窗和开口")
            }
            guard !boxes.indices.contains(where: { $0 != i && boxes[$0].overlaps(box) }) else {
                throw Notice("「\(item.name)」与其他家具重叠")
            }
        }
    }
}

extension LocalHome {
    mutating func editLayout(_ action: String, _ fields: [String: Any]) throws {
        if action == "layout", let id = fields["roomId"] as? String,
           let room = home.rooms.first(where: { $0.id == id }), let raw = fields["poses"] {
            let poses = try JSONDecoder().decode([String: Pose].self, from: JSONSerialization.data(withJSONObject: raw))
            try room.checkLayout(poses)
            let draft = Layout(id: "draft_" + UUID().uuidString, roomId: id, title: "本机手调方案",
                               poses: poses, archived: false, applied: false)
            localPlans.insert(draft, at: 0)
            home.layouts.insert(draft, at: 0)
            return
        }
        guard let id = fields["layoutId"] as? String,
              let plan = localPlans.first(where: { $0.id == id && !$0.archived }) else {
            throw Notice("此方案需要联网后操作")
        }
        if action == "archive" {
            localPlans.removeAll { $0.id == id }
            home.layouts.removeAll { $0.id == id }
            return
        }
        guard action == "apply", let i = home.rooms.firstIndex(where: { $0.id == plan.roomId }),
              groups.contains(home.rooms[i].group), submittedRooms?[plan.roomId] == nil else {
            throw Notice("已同步的房间请联网后应用。本机草稿已保留。")
        }
        try home.rooms[i].checkLayout(plan.poses)
        var undo: [String: Pose] = [:]
        for j in home.rooms[i].furniture.indices {
            let item = home.rooms[i].furniture[j]
            if let pose = plan.poses[item.id] {
                undo[item.id] = item.pose
                home.rooms[i].furniture[j].pose = pose
            }
        }
        let previous = Layout(id: "draft_" + UUID().uuidString, roomId: plan.roomId,
                              title: "应用前的布局", poses: undo, archived: false, applied: false)
        localPlans.removeAll { $0.roomId == plan.roomId }
        home.layouts.removeAll { $0.roomId == plan.roomId }
        localPlans.insert(previous, at: 0)
        home.layouts.insert(previous, at: 0)
    }
}
