import SwiftUI

private enum ComposeGeometry {
    static func rotate(_ p: Point, yaw: Double) -> Point {
        let c = cos(yaw), s = sin(yaw)
        return Point(x: p.x * c + p.z * s, z: -p.x * s + p.z * c)
    }

    static func transform(_ p: Point, dx: Double, dz: Double, yaw: Double) -> Point {
        let r = rotate(p, yaw: yaw)
        return Point(x: r.x + dx, z: r.z + dz)
    }

    static func crosses(_ a: Point, _ b: Point, _ c: Point, _ d: Point) -> Bool {
        let s1 = SplitGeometry.cross(SplitGeometry.sub(b, a), SplitGeometry.sub(c, a))
        let s2 = SplitGeometry.cross(SplitGeometry.sub(b, a), SplitGeometry.sub(d, a))
        let s3 = SplitGeometry.cross(SplitGeometry.sub(d, c), SplitGeometry.sub(a, c))
        let s4 = SplitGeometry.cross(SplitGeometry.sub(d, c), SplitGeometry.sub(b, c))
        return ((s1 > 1e-6 && s2 < -1e-6) || (s1 < -1e-6 && s2 > 1e-6)) &&
            ((s3 > 1e-6 && s4 < -1e-6) || (s3 < -1e-6 && s4 > 1e-6))
    }

    static func overlap(_ a: [Point], _ b: [Point]) -> Bool {
        guard a.count >= 3, b.count >= 3 else { return false }
        for i in a.indices {
            let p1 = a[i], p2 = a[(i + 1) % a.count]
            for j in b.indices {
                let q1 = b[j], q2 = b[(j + 1) % b.count]
                if crosses(p1, p2, q1, q2) { return true }
            }
        }
        let ca = SplitGeometry.centroid(a), cb = SplitGeometry.centroid(b)
        if SplitGeometry.inside(ca, b, includeBoundary: false) ||
            SplitGeometry.inside(cb, a, includeBoundary: false) { return true }
        let inset: ([Point], Point) -> [Point] = { poly, c in
            poly.map { Point(x: $0.x + (c.x - $0.x) * 0.04, z: $0.z + (c.z - $0.z) * 0.04) }
        }
        return inset(a, ca).contains { SplitGeometry.inside($0, b, includeBoundary: false) } ||
            inset(b, cb).contains { SplitGeometry.inside($0, a, includeBoundary: false) }
    }
}

private enum ComposeMode: String, CaseIterable, Identifiable {
    case manual = "自由摆放"
    case portal = "门洞对齐"
    var id: String { rawValue }
}

struct ComposeHomeView: View {
    @EnvironmentObject private var house: Household
    @Environment(\.dismiss) private var dismiss
    let home: HomeState
    let baseRoom: Room
    let completed: (String) -> Void

    @State private var otherID = ""
    @State private var mode: ComposeMode = .manual
    @State private var basePortalID = ""
    @State private var otherPortalID = ""
    @State private var dx: Double = 0
    @State private var dz: Double = 0
    @State private var yaw: Double = 0
    @State private var dragStartOffset: (x: Double, z: Double, scale: CGFloat)?
    @State private var busy = false
    @State private var error: String?

    private var baseGroup: [Room] {
        home.rooms.filter { $0.group == baseRoom.group }
    }

    private var choices: [Room] {
        home.rooms.filter { $0.group != baseRoom.group }
    }

    private var targetRoom: Room? {
        choices.first { $0.id == otherID } ?? choices.first
    }

    private var movingGroup: [Room] {
        guard let target = targetRoom else { return [] }
        return choices.filter { $0.group == target.group }
    }

    private var basePortals: [Surface] {
        baseRoom.surfaces.filter { $0.kind == "door" || $0.kind == "opening" }
    }

    private var otherPortals: [Surface] {
        targetRoom?.surfaces.filter { $0.kind == "door" || $0.kind == "opening" } ?? []
    }

    private var hasOverlap: Bool {
        let fixedPolys = baseGroup.map(\.polygon)
        let movingPolys = movingGroup.map { r in
            r.polygon.map { ComposeGeometry.transform($0, dx: dx, dz: dz, yaw: yaw) }
        }
        return movingPolys.contains { mp in fixedPolys.contains { ComposeGeometry.overlap(mp, $0) } }
    }

    var body: some View {
        NavigationStack {
            Form {
                if !choices.isEmpty {
                    Section {
                        Text("将其他扫描组并入「\(baseRoom.name)」所在坐标系，组成可第一人称连续漫游的完整家庭。无需配置外部 AI。")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                        Picker("待拼合房间", selection: $otherID) {
                            ForEach(choices) { Text($0.name).tag($0.id) }
                        }
                        Picker("拼合方式", selection: $mode) {
                            ForEach(ComposeMode.allCases) { Text($0.rawValue).tag($0) }
                        }
                        .pickerStyle(.segmented)
                    }

                    if mode == .manual {
                        Section("拖动调整位置") {
                            previewCanvas
                                .frame(height: 240)
                                .listRowInsets(EdgeInsets(top: 8, leading: 8, bottom: 8, trailing: 8))

                            HStack(spacing: 10) {
                                Button {
                                    rotateAroundCenter(-Double.pi / 2)
                                } label: {
                                    Label("左转90°", systemImage: "rotate.left")
                                }
                                .buttonStyle(.bordered)
                                Button {
                                    rotateAroundCenter(Double.pi / 2)
                                } label: {
                                    Label("右转90°", systemImage: "rotate.right")
                                }
                                .buttonStyle(.bordered)
                                Button("自动靠边") { placeBeside() }
                                    .buttonStyle(.bordered)
                            }
                            .frame(maxWidth: .infinity)

                            LabeledContent("水平旋转") {
                                Text("\(Int(round(yaw * 180 / .pi)))°")
                                    .monospacedDigit()
                            }
                            Slider(value: Binding(
                                get: { yaw },
                                set: { next in
                                    rotateAroundCenter(next - yaw)
                                }
                            ), in: -Double.pi...Double.pi)

                            Label(
                                hasOverlap ? "检测到房间重叠，请拖动或旋转分开" : "位置有效，可确认拼合",
                                systemImage: hasOverlap ? "exclamationmark.triangle.fill" : "checkmark.circle.fill"
                            )
                            .font(.footnote.weight(.medium))
                            .foregroundStyle(hasOverlap ? Color.red : Color.accentColor)
                        }
                    } else {
                        Section("选择共用门洞") {
                            if basePortals.isEmpty {
                                Text("「\(baseRoom.name)」未检测到门或开口，请改用「自由摆放」。")
                                    .font(.footnote).foregroundStyle(.secondary)
                            } else {
                                Picker("基准房间门洞", selection: $basePortalID) {
                                    ForEach(Array(basePortals.enumerated()), id: \.element.id) { idx, s in
                                        Text("\(s.kind == "door" ? "门" : "开口") \(idx + 1) · 宽 \(String(format: "%.2f", s.size.width))m")
                                            .tag(s.id)
                                    }
                                }
                            }
                            if otherPortals.isEmpty {
                                Text("待拼合房间未检测到门或开口，请改用「自由摆放」。")
                                    .font(.footnote).foregroundStyle(.secondary)
                            } else {
                                Picker("待拼合房间门洞", selection: $otherPortalID) {
                                    ForEach(Array(otherPortals.enumerated()), id: \.element.id) { idx, s in
                                        Text("\(s.kind == "door" ? "门" : "开口") \(idx + 1) · 宽 \(String(format: "%.2f", s.size.width))m")
                                            .tag(s.id)
                                    }
                                }
                            }
                            Text("服务端将自动让所选两扇门面对面贴合并对齐地面高度。")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }

                    Section {
                        Button(busy ? "拼合中…" : "确认拼合为同一家庭") {
                            submitCompose()
                        }
                        .frame(maxWidth: .infinity)
                        .disabled(busy || !canSubmit)
                    }
                } else {
                    Section {
                        Label("所有房间已在同一家庭坐标系中，可以直接开启第一人称漫游。", systemImage: "checkmark.seal.fill")
                            .foregroundStyle(Color.accentColor)
                    }
                }

                if baseGroup.count > 1 {
                    Section("拆分编组") {
                        Text("如果「\(baseRoom.name)」的位置不理想，可以先将它移出当前组，再重新拼合。")
                            .font(.footnote).foregroundStyle(.secondary)
                        Button("将「\(baseRoom.name)」移出当前组", role: .destructive) {
                            detachCurrent()
                        }
                        .disabled(busy)
                    }
                }
            }
            .navigationTitle("拼合完整家庭")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("关闭") { dismiss() }.disabled(busy)
                }
            }
            .interactiveDismissDisabled(busy)
            .onAppear {
                otherID = choices.first?.id ?? ""
                basePortalID = basePortals.first?.id ?? ""
                otherPortalID = otherPortals.first?.id ?? ""
                placeBeside()
            }
            .onChange(of: otherID) { _, _ in
                yaw = 0
                otherPortalID = otherPortals.first?.id ?? ""
                placeBeside()
            }
            .notice($error)
        }
    }

    private var canSubmit: Bool {
        guard targetRoom != nil else { return false }
        if mode == .portal {
            return !basePortalID.isEmpty && !otherPortalID.isEmpty
        }
        return !hasOverlap
    }

    private var previewCanvas: some View {
        GeometryReader { proxy in
            let size = proxy.size
            let fixed = baseGroup.map { ($0.name, $0.polygon) }
            let moving = movingGroup.map { r in
                (r.name, r.polygon.map { ComposeGeometry.transform($0, dx: dx, dz: dz, yaw: yaw) })
            }
            let all = (fixed + moving).flatMap(\.1)
            let minX = all.map(\.x).min() ?? 0
            let maxX = all.map(\.x).max() ?? 1
            let minZ = all.map(\.z).min() ?? 0
            let maxZ = all.map(\.z).max() ?? 1
            let pad: CGFloat = 24
            let scale = min(
                (size.width - pad * 2) / max(1, CGFloat(maxX - minX)),
                (size.height - pad * 2) / max(1, CGFloat(maxZ - minZ))
            )
            let midX = CGFloat(minX + maxX) / 2
            let midZ = CGFloat(minZ + maxZ) / 2
            let overlap = hasOverlap

            let toPx: (Point) -> CGPoint = { p in
                CGPoint(x: size.width / 2 + (CGFloat(p.x) - midX) * scale,
                        y: size.height / 2 + (CGFloat(p.z) - midZ) * scale)
            }

            Canvas { ctx, _ in
                for (name, poly) in fixed where poly.count >= 3 {
                    var path = Path()
                    path.move(to: toPx(poly[0]))
                    for p in poly.dropFirst() { path.addLine(to: toPx(p)) }
                    path.closeSubpath()
                    ctx.fill(path, with: .color(Color(red: 0.89, green: 0.94, blue: 0.91)))
                    ctx.stroke(path, with: .color(Color(uiColor: SceneContent.ink)), lineWidth: 2)
                    let c = toPx(SplitGeometry.centroid(poly))
                    ctx.draw(Text(name).font(.caption.bold()).foregroundColor(Color(uiColor: SceneContent.ink)), at: c)
                }
                for (name, poly) in moving where poly.count >= 3 {
                    var path = Path()
                    path.move(to: toPx(poly[0]))
                    for p in poly.dropFirst() { path.addLine(to: toPx(p)) }
                    path.closeSubpath()
                    let stroke = overlap ? Color.red : Color.orange
                    ctx.fill(path, with: .color(stroke.opacity(0.18)))
                    ctx.stroke(path, with: .color(stroke), style: StrokeStyle(lineWidth: 2, dash: [6, 4]))
                    let c = toPx(SplitGeometry.centroid(poly))
                    ctx.draw(Text(name).font(.caption.bold()).foregroundColor(stroke), at: c)
                }
            }
            .background(Color(red: 0.95, green: 0.97, blue: 0.95), in: RoundedRectangle(cornerRadius: 12))
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 2)
                    .onChanged { value in
                        let start = dragStartOffset ?? (dx, dz, max(scale, 1))
                        if dragStartOffset == nil { dragStartOffset = start }
                        dx = start.x + Double(value.translation.width / start.scale)
                        dz = start.z + Double(value.translation.height / start.scale)
                    }
                    .onEnded { _ in
                        dragStartOffset = nil
                    }
            )
        }
    }

    private func rotateAroundCenter(_ delta: Double) {
        guard let target = targetRoom else { return }
        let center = SplitGeometry.centroid(target.polygon)
        let cur = ComposeGeometry.transform(center, dx: dx, dz: dz, yaw: yaw)
        yaw += delta
        let rot = ComposeGeometry.rotate(center, yaw: yaw)
        dx = cur.x - rot.x
        dz = cur.z - rot.z
    }

    private func placeBeside() {
        guard !movingGroup.isEmpty else { return }
        let fixedMaxX = baseGroup.flatMap(\.polygon).map(\.x).max() ?? 0
        let fixedZs = baseGroup.flatMap(\.polygon).map(\.z)
        let fixedMidZ = fixedZs.isEmpty ? 0 : fixedZs.reduce(0, +) / Double(fixedZs.count)
        let rotPts = movingGroup.flatMap(\.polygon).map { ComposeGeometry.rotate($0, yaw: yaw) }
        let movMinX = rotPts.map(\.x).min() ?? 0
        let movMidZ = rotPts.isEmpty ? 0 : rotPts.map(\.z).reduce(0, +) / Double(rotPts.count)
        dx = fixedMaxX - movMinX + 0.02
        dz = fixedMidZ - movMidZ
    }

    private func submitCompose() {
        guard let target = targetRoom, !busy else { return }
        busy = true
        Task {
            defer { busy = false }
            do {
                var body: [String: Any] = ["baseId": baseRoom.id, "otherId": target.id]
                if mode == .portal {
                    body["basePortalId"] = basePortalID
                    body["otherPortalId"] = otherPortalID
                } else {
                    body["offset"] = ["x": dx, "z": dz, "yaw": yaw]
                }
                try await house.update("compose", body, revision: home.revision)
                completed(baseRoom.id)
                dismiss()
            } catch {
                self.error = error.localizedDescription
            }
        }
    }

    private func detachCurrent() {
        guard !busy else { return }
        busy = true
        Task {
            defer { busy = false }
            do {
                try await house.update("detach", ["roomId": baseRoom.id], revision: home.revision)
                dismiss()
            } catch {
                self.error = error.localizedDescription
            }
        }
    }
}
