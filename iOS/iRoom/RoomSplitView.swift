import SwiftUI

struct SplitCandidate: Identifiable, Equatable {
    let id = UUID()
    let a: Point
    let b: Point
    let label: String
    let score: Double
}

struct SplitPreview {
    let polyA: [Point]
    let polyB: [Point]
    let chordStart: Point
    let chordEnd: Point
    let areaA: Double
    let areaB: Double
    let countA: Int
    let countB: Int
}

enum SplitGeometry {
    private static let eps = 1e-7

    static func sub(_ a: Point, _ b: Point) -> Point { Point(x: a.x - b.x, z: a.z - b.z) }
    static func add(_ a: Point, _ b: Point) -> Point { Point(x: a.x + b.x, z: a.z + b.z) }
    static func mul(_ a: Point, _ k: Double) -> Point { Point(x: a.x * k, z: a.z * k) }
    static func dot(_ a: Point, _ b: Point) -> Double { a.x * b.x + a.z * b.z }
    static func cross(_ a: Point, _ b: Point) -> Double { a.x * b.z - a.z * b.x }
    static func dist(_ a: Point, _ b: Point) -> Double { hypot(a.x - b.x, a.z - b.z) }

    static func signedArea(_ poly: [Point]) -> Double {
        guard poly.count >= 3 else { return 0 }
        var s = 0.0
        for i in poly.indices {
            s += cross(poly[i], poly[(i + 1) % poly.count])
        }
        return s / 2
    }

    static func area(_ poly: [Point]) -> Double { abs(signedArea(poly)) }

    static func normalizeCCW(_ raw: [Point]) -> [Point] {
        var poly: [Point] = []
        for p in raw {
            if let last = poly.last, dist(last, p) <= 1e-4 { continue }
            poly.append(p)
        }
        if poly.count > 1, dist(poly.first!, poly.last!) <= 1e-4 { poly.removeLast() }
        if signedArea(poly) < 0 { poly.reverse() }
        return poly
    }

    static func centroid(_ poly: [Point]) -> Point {
        guard !poly.isEmpty else { return Point(x: 0, z: 0) }
        let twice = signedArea(poly) * 2
        if abs(twice) <= eps {
            return Point(
                x: poly.map(\.x).reduce(0, +) / Double(poly.count),
                z: poly.map(\.z).reduce(0, +) / Double(poly.count)
            )
        }
        var cx = 0.0, cz = 0.0
        for i in poly.indices {
            let a = poly[i], b = poly[(i + 1) % poly.count]
            let c = cross(a, b)
            cx += (a.x + b.x) * c
            cz += (a.z + b.z) * c
        }
        return Point(x: cx / (3 * twice), z: cz / (3 * twice))
    }

    static func pointToSegmentDist(_ p: Point, _ a: Point, _ b: Point) -> Double {
        let ab = sub(b, a)
        let denom = dot(ab, ab)
        guard denom > eps else { return dist(p, a) }
        let t = min(1, max(0, dot(sub(p, a), ab) / denom))
        return dist(p, add(a, mul(ab, t)))
    }

    static func inside(_ p: Point, _ poly: [Point], includeBoundary: Bool = true) -> Bool {
        var hit = false
        for i in poly.indices {
            let a = poly[i], b = poly[(i + 1) % poly.count]
            if p.x >= min(a.x, b.x) - eps && p.x <= max(a.x, b.x) + eps &&
                p.z >= min(a.z, b.z) - eps && p.z <= max(a.z, b.z) + eps &&
                abs(cross(sub(p, a), sub(b, a))) <= 1e-6 {
                return includeBoundary
            }
            if (a.z > p.z) != (b.z > p.z) {
                if p.x < a.x + (b.x - a.x) * (p.z - a.z) / (b.z - a.z) {
                    hit.toggle()
                }
            }
        }
        return hit
    }

    private struct HitPoint {
        let t: Double
        let point: Point
        let edge: Int
        let s: Double
    }

    private static func cleanRing(_ raw: [Point]) -> [Point] {
        var ring: [Point] = []
        for p in raw {
            if let last = ring.last, dist(last, p) <= 1e-4 { continue }
            ring.append(p)
        }
        if ring.count > 1, dist(ring.first!, ring.last!) <= 1e-4 { ring.removeLast() }
        var changed = true
        while changed && ring.count >= 3 {
            changed = false
            for i in ring.indices {
                let n = ring.count
                let a = ring[(i - 1 + n) % n], b = ring[i], c = ring[(i + 1) % n]
                let ab = sub(b, a), bc = sub(c, b)
                let scale = max(1.0, hypot(ab.x, ab.z) * hypot(bc.x, bc.z))
                if abs(cross(ab, bc)) <= 1e-5 * scale && dot(ab, bc) >= 0 {
                    ring.remove(at: i)
                    changed = true
                    break
                }
            }
        }
        return ring
    }

    private static func findChord(_ poly: [Point], a: Point, b: Point) -> (HitPoint, HitPoint)? {
        let length = dist(a, b)
        guard length >= 0.2 else { return nil }
        let d = mul(sub(b, a), 1 / length)
        var hits: [HitPoint] = []
        for i in poly.indices {
            let p = poly[i], q = poly[(i + 1) % poly.count]
            let pq = sub(q, p)
            let denom = cross(d, pq)
            if abs(denom) <= 1e-8 { continue }
            let pa = sub(p, a)
            let t = cross(pa, pq) / denom
            let s = cross(pa, d) / denom
            if s >= -1e-5 && s <= 1.0 + 1e-5 {
                let cs = min(1.0, max(0.0, s))
                hits.append(HitPoint(t: t, point: add(p, mul(pq, cs)), edge: i, s: cs))
            }
        }
        hits.sort { $0.t < $1.t }
        var unique: [HitPoint] = []
        for h in hits {
            if let last = unique.last, abs(h.t - last.t) <= 1e-4 { continue }
            unique.append(h)
        }
        guard unique.count >= 2 else { return nil }
        let midT = length / 2
        var best: (hasOverlap: Bool, negDistMid: Double, overlap: Double, u: HitPoint, v: HitPoint)?
        for i in 0..<(unique.count - 1) {
            let u = unique[i], v = unique[i + 1]
            guard v.t - u.t >= 0.2 else { continue }
            let mid = add(a, mul(d, (u.t + v.t) / 2))
            guard inside(mid, poly, includeBoundary: false) else { continue }
            let overlap = max(0, min(v.t, length) - max(u.t, 0))
            let distMid = (u.t <= midT && midT <= v.t) ? 0 : min(abs(midT - u.t), abs(midT - v.t))
            let cand = (overlap > 0, -distMid, overlap, u, v)
            if let current = best {
                if cand.0 != current.0 ? cand.0 : (cand.1 != current.1 ? cand.1 > current.1 : cand.2 > current.2) {
                    best = cand
                }
            } else {
                best = cand
            }
        }
        return best.map { ($0.u, $0.v) }
    }

    private static func splitRing(_ poly: [Point], _ u: HitPoint, _ v: HitPoint) -> ([Point], [Point])? {
        var points: [(tag: String, pt: Point)] = []
        for idx in poly.indices {
            points.append(("p", poly[idx]))
            var onEdge: [(s: Double, tag: String, pt: Point)] = []
            for (tag, hit) in [("u", u), ("v", v)] where hit.edge == idx {
                let next = poly[(idx + 1) % poly.count]
                if dist(hit.point, poly[idx]) <= 1e-4 {
                    onEdge.append((0, tag, poly[idx]))
                } else if dist(hit.point, next) <= 1e-4 {
                    onEdge.append((1, tag, next))
                } else {
                    onEdge.append((hit.s, tag, hit.point))
                }
            }
            onEdge.sort { $0.s < $1.s }
            for item in onEdge { points.append((item.tag, item.pt)) }
        }
        guard var uPos = points.firstIndex(where: { $0.tag == "u" }),
              var vPos = points.firstIndex(where: { $0.tag == "v" }),
              uPos != vPos else { return nil }
        if uPos > vPos { swap(&uPos, &vPos) }
        let pts = points.map(\.pt)
        let first = cleanRing(Array(pts[uPos...vPos]))
        let second = cleanRing(Array(pts[vPos...]) + Array(pts[...uPos]))
        guard first.count >= 3, second.count >= 3 else { return nil }
        return (first, second)
    }

    static func preview(room: Room, a: Point, b: Point) -> SplitPreview? {
        let poly = normalizeCCW(room.polygon)
        guard poly.count >= 3, let (u, v) = findChord(poly, a: a, b: b),
              let (raw1, raw2) = splitRing(poly, u, v) else { return nil }
        let p1 = normalizeCCW(raw1)
        let p2 = normalizeCCW(raw2)
        let a1 = area(p1), a2 = area(p2)
        guard a1 >= 0.25, a2 >= 0.25 else { return nil }
        let lineVec = sub(b, a)
        let c1 = centroid(p1)
        let side1 = cross(lineVec, sub(c1, a))
        let polyA = side1 >= 0 ? p1 : p2
        let polyB = side1 >= 0 ? p2 : p1
        let areaA = side1 >= 0 ? a1 : a2
        let areaB = side1 >= 0 ? a2 : a1

        var countA = 0, countB = 0
        for item in room.furniture {
            let p = Point(x: item.pose.x, z: item.pose.z)
            let inA = inside(p, polyA, includeBoundary: false)
            let inB = inside(p, polyB, includeBoundary: false)
            if inA && !inB {
                countA += 1
            } else if inB && !inA {
                countB += 1
            } else if cross(lineVec, sub(p, a)) >= 0 {
                countA += 1
            } else {
                countB += 1
            }
        }
        return SplitPreview(
            polyA: polyA, polyB: polyB,
            chordStart: u.point, chordEnd: v.point,
            areaA: areaA, areaB: areaB,
            countA: countA, countB: countB
        )
    }

    private static func segmentsCross(_ a: Point, _ b: Point, _ c: Point, _ d: Point) -> Bool {
        let ab = sub(b, a), cd = sub(d, c)
        let s = cross(ab, sub(c, a)), t = cross(ab, sub(d, a))
        let u = cross(cd, sub(a, c)), v = cross(cd, sub(b, c))
        return min(s, t) < -1e-6 && max(s, t) > 1e-6 && min(u, v) < -1e-6 && max(u, v) > 1e-6
    }

    /// 自动识别房间内适合切分的候选线（内部门洞/开口 & 凹转角窄口）。
    static func autoSuggestions(for room: Room) -> [SplitCandidate] {
        let poly = normalizeCCW(room.polygon)
        guard poly.count >= 4 else { return [] }
        let totalArea = area(poly)
        guard totalArea >= 2.0 else { return [] }
        let minSide = max(0.8, totalArea * 0.10)
        var candidates: [SplitCandidate] = []

        // 1. 沿房间内部门洞 / 开口方向切分
        for surface in room.surfaces where surface.kind == "door" || surface.kind == "opening" {
            let center = Point(x: surface.pose.x, z: surface.pose.z)
            let axis = Point(x: cos(surface.pose.yaw), z: -sin(surface.pose.yaw))
            let a = sub(center, mul(axis, max(0.5, surface.size.width)))
            let b = add(center, mul(axis, max(0.5, surface.size.width)))
            guard let prev = preview(room: room, a: a, b: b),
                  prev.areaA >= minSide, prev.areaB >= minSide else { continue }
            // 排除贴在最外墙上的普通入户门（切分弦如果本身就几乎全是外边界，chord 无法通过 preview）。
            let chordLen = dist(prev.chordStart, prev.chordEnd)
            let kindName = surface.kind == "door" ? "按门洞切分" : "按开口切分"
            let ratio = chordLen / max(0.5, sqrt(min(prev.areaA, prev.areaB)))
            let balance = 1 - abs(prev.areaA - prev.areaB) / totalArea
            let score = 3.0 + balance * 0.8 - ratio * 0.6
            candidates.append(SplitCandidate(
                a: prev.chordStart, b: prev.chordEnd,
                label: "\(kindName) · \(String(format: "%.1fm", chordLen))",
                score: score
            ))
        }

        // 2. 识别凹多边形的窄口连接弦（两非相邻顶点，至少一端是凹角）
        let n = poly.count
        func isReflex(_ i: Int) -> Bool {
            let prev = poly[(i - 1 + n) % n], curr = poly[i], next = poly[(i + 1) % n]
            return cross(sub(curr, prev), sub(next, curr)) < -1e-5
        }
        let reflex = (0..<n).map { isReflex($0) }
        for i in 0..<(n - 2) {
            for j in (i + 2)..<n {
                if i == 0 && j == n - 1 { continue }
                guard reflex[i] || reflex[j] else { continue }
                let a = poly[i], b = poly[j]
                let chordLen = dist(a, b)
                guard chordLen >= 0.45 else { continue }
                // 检查弦是否严格留在多边形内且不穿过其他边
                let mid = mul(add(a, b), 0.5)
                guard inside(mid, poly, includeBoundary: false) else { continue }
                var crosses = false
                for e in 0..<n {
                    let c = poly[e], d = poly[(e + 1) % n]
                    if segmentsCross(a, b, c, d) { crosses = true; break }
                }
                guard !crosses else { continue }
                guard let prev = preview(room: room, a: a, b: b),
                      prev.areaA >= minSide, prev.areaB >= minSide else { continue }
                let neckRatio = chordLen / max(0.5, sqrt(min(prev.areaA, prev.areaB)))
                guard neckRatio < 1.15 else { continue }
                let balance = 1 - abs(prev.areaA - prev.areaB) / totalArea
                let bothReflexBonus = (reflex[i] && reflex[j]) ? 0.5 : 0
                let score = 1.6 + balance * 0.7 + bothReflexBonus - neckRatio * 0.9
                candidates.append(SplitCandidate(
                    a: a, b: b,
                    label: "按转角窄口 · \(String(format: "%.1fm", chordLen))",
                    score: score
                ))
            }
        }

        // 去重并排序
        candidates.sort { $0.score > $1.score }
        var kept: [SplitCandidate] = []
        for cand in candidates {
            let mid = mul(add(cand.a, cand.b), 0.5)
            let dir = sub(cand.b, cand.a)
            let len = max(eps, hypot(dir.x, dir.z))
            let duplicate = kept.contains { other in
                let oMid = mul(add(other.a, other.b), 0.5)
                let oDir = sub(other.b, other.a)
                let oLen = max(eps, hypot(oDir.x, oDir.z))
                let parallel = abs(dot(dir, oDir) / (len * oLen)) > 0.92
                return parallel && dist(mid, oMid) < 0.5
            }
            if !duplicate {
                kept.append(cand)
                if kept.count == 5 { break }
            }
        }
        return kept
    }
}

struct SplitRoomView: View {
    @EnvironmentObject private var house: Household
    @Environment(\.dismiss) private var dismiss
    let room: Room
    let revision: Int
    let onSplit: (String) -> Void

    @State private var suggestions: [SplitCandidate] = []
    @State private var selectedSuggestion: UUID?
    @State private var pointA: Point
    @State private var pointB: Point
    @State private var nameA: String
    @State private var nameB: String
    @State private var draggingEnd: String?
    @State private var busy = false
    @State private var error: String?

    init(room: Room, revision: Int, onSplit: @escaping (String) -> Void) {
        self.room = room
        self.revision = revision
        self.onSplit = onSplit
        let xs = room.polygon.map(\.x)
        let zs = room.polygon.map(\.z)
        let midX = ((xs.min() ?? 0) + (xs.max() ?? 1)) / 2
        let minZ = zs.min() ?? 0
        let maxZ = zs.max() ?? 1
        let auto = SplitGeometry.autoSuggestions(for: room)
        _suggestions = State(initialValue: auto)
        if let first = auto.first {
            _selectedSuggestion = State(initialValue: first.id)
            _pointA = State(initialValue: first.a)
            _pointB = State(initialValue: first.b)
        } else {
            _selectedSuggestion = State(initialValue: nil)
            _pointA = State(initialValue: Point(x: midX, z: minZ - 0.1))
            _pointB = State(initialValue: Point(x: midX, z: maxZ + 0.1))
        }
        _nameA = State(initialValue: room.name)
        _nameB = State(initialValue: "\(room.name) 2")
    }

    private var preview: SplitPreview? {
        SplitGeometry.preview(room: room, a: pointA, b: pointB)
    }

    private var canSubmit: Bool {
        preview != nil &&
            !nameA.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty &&
            !nameB.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty &&
            !busy
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    // 自动建议区
                    if !suggestions.isEmpty {
                        VStack(alignment: .leading, spacing: 6) {
                            Label("自动识别到 \(suggestions.count) 处切分建议", systemImage: "sparkles")
                                .font(.subheadline.weight(.medium))
                                .foregroundStyle(.tint)
                            ScrollView(.horizontal, showsIndicators: false) {
                                HStack(spacing: 8) {
                                    ForEach(suggestions) { s in
                                        Button {
                                            selectedSuggestion = s.id
                                            pointA = s.a
                                            pointB = s.b
                                        } label: {
                                            Text(s.label).font(.caption.weight(.medium))
                                        }
                                        .buttonStyle(.bordered)
                                        .buttonBorderShape(.capsule)
                                        .tint(selectedSuggestion == s.id ? Color.accentColor : Color.secondary)
                                    }
                                }
                            }
                        }
                    } else {
                        Label("未自动检测到明显门洞窄口，可直接拖动端点手动切分", systemImage: "hand.draw")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }

                    // 交互式 2D 切分画布
                    GeometryReader { proxy in
                        let size = proxy.size
                        let t = makeTransform(in: size)
                        ZStack {
                            Color(uiColor: SceneContent.background)
                            Canvas { context, _ in
                                drawBaseRoom(in: &context, t: t)
                                if let prev = preview {
                                    fillPoly(prev.polyA, color: Color.teal.opacity(0.24), stroke: Color.teal, in: &context, t: t)
                                    fillPoly(prev.polyB, color: Color.orange.opacity(0.24), stroke: Color.orange, in: &context, t: t)
                                    drawFurniture(in: &context, t: t)
                                    drawZoneLabel("\(nameA)\n\(String(format: "%.1f㎡", prev.areaA)) · \(prev.countA)件",
                                                  at: SplitGeometry.centroid(prev.polyA), color: Color(uiColor: SceneContent.ink), in: &context, t: t)
                                    drawZoneLabel("\(nameB)\n\(String(format: "%.1f㎡", prev.areaB)) · \(prev.countB)件",
                                                  at: SplitGeometry.centroid(prev.polyB), color: Color(red: 0.65, green: 0.30, blue: 0.08), in: &context, t: t)
                                } else {
                                    drawFurniture(in: &context, t: t)
                                }
                                // 其他候选虚线
                                for s in suggestions where s.id != selectedSuggestion {
                                    var dash = Path()
                                    dash.move(to: t.toScreen(s.a))
                                    dash.addLine(to: t.toScreen(s.b))
                                    context.stroke(dash, with: .color(Color.gray.opacity(0.45)),
                                                   style: StrokeStyle(lineWidth: 2, dash: [5, 5]))
                                }
                                // 当前切分线
                                var line = Path()
                                line.move(to: t.toScreen(pointA))
                                line.addLine(to: t.toScreen(pointB))
                                context.stroke(line, with: .color(Color(red: 0.85, green: 0.25, blue: 0.22)),
                                               style: StrokeStyle(lineWidth: 3, lineCap: .round, dash: [8, 4]))
                            }

                            // 可拖动的 A/B 手柄
                            handle(label: "A", point: pointA, t: t, bounds: size) { newPt in
                                selectedSuggestion = nil
                                pointA = newPt
                            }
                            handle(label: "B", point: pointB, t: t, bounds: size) { newPt in
                                selectedSuggestion = nil
                                pointB = newPt
                            }
                        }
                        .clipShape(RoundedRectangle(cornerRadius: 18))
                        .overlay(RoundedRectangle(cornerRadius: 18).stroke(Color.primary.opacity(0.08)))
                    }
                    .frame(height: 320)

                    Text("拖动红色 A / B 端点调整切分线，跨线的墙体会自动断开，切分线上的门洞会在两侧房间保留。")
                        .font(.caption)
                        .foregroundStyle(.secondary)

                    if let prev = preview {
                        HStack(spacing: 12) {
                            zoneCard(title: "分区 A", color: .teal, name: $nameA,
                                     detail: "\(String(format: "%.1f ㎡", prev.areaA)) · \(prev.countA) 件家具")
                            zoneCard(title: "分区 B", color: .orange, name: $nameB,
                                     detail: "\(String(format: "%.1f ㎡", prev.areaB)) · \(prev.countB) 件家具")
                        }
                    } else {
                        Text("当前切分线未将房间分成两个有效区域，请拖动 A / B 穿过房间两侧边界。")
                            .font(.footnote)
                            .foregroundStyle(.orange)
                    }

                    Button {
                        submit()
                    } label: {
                        if busy {
                            ProgressView().frame(maxWidth: .infinity)
                        } else {
                            Label("确认拆分房间", systemImage: "scissors").frame(maxWidth: .infinity)
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(!canSubmit)
                }
                .padding()
            }
            .navigationTitle("拆分「\(room.name)」")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("取消") { dismiss() }.disabled(busy)
                }
                if preview != nil {
                    ToolbarItem(placement: .primaryAction) {
                        Button("互换名称") {
                            swap(&nameA, &nameB)
                        }
                    }
                }
            }
            .interactiveDismissDisabled(busy)
            .notice($error)
        }
    }

    private func zoneCard(title: String, color: Color, name: Binding<String>, detail: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Circle().fill(color).frame(width: 8, height: 8)
                Text(title).font(.caption.bold()).foregroundStyle(color)
            }
            TextField("房间名", text: name).textFieldStyle(.roundedBorder)
            Text(detail).font(.caption2).foregroundStyle(.secondary)
        }
        .padding(10)
        .background(Color(uiColor: .secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 12))
    }

    private struct CanvasTransform {
        let center: CGPoint
        let scale: CGFloat
        let size: CGSize

        func toScreen(_ p: Point) -> CGPoint {
            CGPoint(x: size.width / 2 + (CGFloat(p.x) - center.x) * scale,
                    y: size.height / 2 + (CGFloat(p.z) - center.y) * scale)
        }

        func toWorld(_ s: CGPoint) -> Point {
            Point(x: Double((s.x - size.width / 2) / scale + center.x),
                  z: Double((s.y - size.height / 2) / scale + center.y))
        }
    }

    private func makeTransform(in size: CGSize) -> CanvasTransform {
        let xs = room.polygon.map(\.x)
        let zs = room.polygon.map(\.z)
        let minX = xs.min() ?? 0, maxX = xs.max() ?? 1
        let minZ = zs.min() ?? 0, maxZ = zs.max() ?? 1
        let pad: CGFloat = 34
        let scale = min((size.width - pad * 2) / max(0.5, CGFloat(maxX - minX)),
                        (size.height - pad * 2) / max(0.5, CGFloat(maxZ - minZ)))
        return CanvasTransform(center: CGPoint(x: CGFloat(minX + maxX) / 2, y: CGFloat(minZ + maxZ) / 2),
                               scale: scale, size: size)
    }

    private func handle(label: String, point: Point, t: CanvasTransform, bounds: CGSize, onMove: @escaping (Point) -> Void) -> some View {
        let pos = t.toScreen(point)
        let clamped = CGPoint(x: min(bounds.width - 16, max(16, pos.x)),
                              y: min(bounds.height - 16, max(16, pos.y)))
        return Circle()
            .fill(Color(red: 0.85, green: 0.25, blue: 0.22))
            .frame(width: 28, height: 28)
            .overlay(Text(label).font(.caption.bold()).foregroundStyle(.white))
            .overlay(Circle().stroke(.white, lineWidth: 2))
            .shadow(radius: 3, y: 1)
            .position(clamped)
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        let loc = CGPoint(x: min(bounds.width - 10, max(10, value.location.x)),
                                          y: min(bounds.height - 10, max(10, value.location.y)))
                        onMove(t.toWorld(loc))
                    }
            )
    }

    private func drawBaseRoom(in context: inout GraphicsContext, t: CanvasTransform) {
        guard room.polygon.count >= 3 else { return }
        var floor = Path()
        floor.move(to: t.toScreen(room.polygon[0]))
        for p in room.polygon.dropFirst() { floor.addLine(to: t.toScreen(p)) }
        floor.closeSubpath()
        context.fill(floor, with: .color(Color(red: 0.90, green: 0.93, blue: 0.92)))
        context.stroke(floor, with: .color(Color(uiColor: SceneContent.ink).opacity(0.45)), lineWidth: 2)
        for surface in room.surfaces where surface.kind == "door" || surface.kind == "opening" || surface.kind == "window" {
            let hw = surface.size.width / 2
            let c = surface.pose
            let p0 = t.toScreen(Point(x: c.x - cos(c.yaw) * hw, z: c.z + sin(c.yaw) * hw))
            let p1 = t.toScreen(Point(x: c.x + cos(c.yaw) * hw, z: c.z - sin(c.yaw) * hw))
            var seg = Path()
            seg.move(to: p0)
            seg.addLine(to: p1)
            let color = surface.kind == "window"
                ? Color(red: 0.18, green: 0.57, blue: 0.73)
                : Color(red: 0.78, green: 0.50, blue: 0.22)
            context.stroke(seg, with: .color(color), lineWidth: 4.5)
        }
    }

    private func fillPoly(_ poly: [Point], color: Color, stroke: Color, in context: inout GraphicsContext, t: CanvasTransform) {
        guard poly.count >= 3 else { return }
        var path = Path()
        path.move(to: t.toScreen(poly[0]))
        for p in poly.dropFirst() { path.addLine(to: t.toScreen(p)) }
        path.closeSubpath()
        context.fill(path, with: .color(color))
        context.stroke(path, with: .color(stroke), lineWidth: 2)
    }

    private func drawFurniture(in context: inout GraphicsContext, t: CanvasTransform) {
        for item in room.furniture {
            let center = t.toScreen(Point(x: item.pose.x, z: item.pose.z))
            let w = max(5, CGFloat(item.size.width) * t.scale)
            let d = max(5, CGFloat(item.size.depth) * t.scale)
            var sub = context
            sub.translateBy(x: center.x, y: center.y)
            sub.rotate(by: .radians(-item.pose.yaw))
            let rect = CGRect(x: -w / 2, y: -d / 2, width: w, height: d)
            sub.fill(Path(roundedRect: rect, cornerRadius: 2),
                     with: .color(Color(uiColor: SceneContent.ink).opacity(0.22)))
            sub.stroke(Path(roundedRect: rect, cornerRadius: 2),
                       with: .color(Color(uiColor: SceneContent.ink).opacity(0.45)), lineWidth: 0.8)
        }
    }

    private func drawZoneLabel(_ text: String, at point: Point, color: Color, in context: inout GraphicsContext, t: CanvasTransform) {
        let pos = t.toScreen(point)
        let label = Text(text).font(.caption2.bold()).foregroundColor(color)
        context.draw(label, at: pos)
    }

    private func submit() {
        let a = nameA.trimmingCharacters(in: .whitespacesAndNewlines)
        let b = nameB.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !a.isEmpty, !b.isEmpty, preview != nil else { return }
        busy = true
        Task {
            defer { busy = false }
            do {
                try await house.update("split", [
                    "roomId": room.id,
                    "a": ["x": pointA.x, "z": pointA.z],
                    "b": ["x": pointB.x, "z": pointB.z],
                    "nameA": a,
                    "nameB": b
                ], revision: revision)
                onSplit(room.id)
                dismiss()
            } catch {
                self.error = error.localizedDescription
            }
        }
    }
}
