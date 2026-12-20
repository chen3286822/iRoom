import SwiftUI

struct FloorplanView: View {
    let rooms: [Room]
    @Binding var selected: String?
    var hasTopControls: Bool = true

    @State private var scale: CGFloat = 1
    @State private var lastScale: CGFloat = 1
    @State private var offset: CGSize = .zero
    @State private var lastOffset: CGSize = .zero

    private struct Transform2D {
        let center: CGPoint
        let pixelsPerMeter: CGFloat
        let canvasSize: CGSize
        let offset: CGSize

        func toScreen(_ p: Point) -> CGPoint {
            CGPoint(
                x: canvasSize.width / 2 + (CGFloat(p.x) - center.x) * pixelsPerMeter + offset.width,
                y: canvasSize.height / 2 + (CGFloat(p.z) - center.y) * pixelsPerMeter + offset.height
            )
        }

        func toWorld(_ s: CGPoint) -> Point {
            Point(
                x: Double((s.x - canvasSize.width / 2 - offset.width) / pixelsPerMeter + center.x),
                z: Double((s.y - canvasSize.height / 2 - offset.height) / pixelsPerMeter + center.y)
            )
        }
    }

    private func makeTransform(in size: CGSize) -> Transform2D {
        let allPoints = rooms.flatMap(\.polygon)
        let minX = allPoints.map(\.x).min() ?? 0
        let maxX = allPoints.map(\.x).max() ?? 1
        let minZ = allPoints.map(\.z).min() ?? 0
        let maxZ = allPoints.map(\.z).max() ?? 1
        let spanX = max(0.5, CGFloat(maxX - minX))
        let spanZ = max(0.5, CGFloat(maxZ - minZ))
        let padX: CGFloat = 44
        let padTop: CGFloat = hasTopControls ? 60 : 32
        let padBottom: CGFloat = 44
        let availW = max(10, size.width - padX * 2)
        let availH = max(10, size.height - padTop - padBottom)
        let baseScale = min(availW / spanX, availH / spanZ)
        let center = CGPoint(x: CGFloat(minX + maxX) / 2, y: CGFloat(minZ + maxZ) / 2)
        return Transform2D(
            center: center,
            pixelsPerMeter: baseScale * scale,
            canvasSize: CGSize(width: size.width, height: size.height + (padTop - padBottom)),
            offset: offset
        )
    }

    private var selectedItem: (room: Room, furniture: Furniture)? {
        guard let selected else { return nil }
        for room in rooms {
            if let f = room.furniture.first(where: { $0.id == selected }) { return (room, f) }
        }
        return nil
    }

    var body: some View {
        GeometryReader { proxy in
            let size = proxy.size
            let t = makeTransform(in: size)
            ZStack {
                Color(uiColor: SceneContent.background)
                Canvas { context, _ in
                    drawGrid(in: &context, size: size, t: t)
                    for room in rooms {
                        drawRoom(room, in: &context, t: t)
                    }
                    for room in rooms {
                        for item in room.furniture {
                            drawFurniture(item, isSelected: item.id == selected, in: &context, t: t)
                        }
                    }
                }
                .contentShape(Rectangle())
                .gesture(
                    SpatialTapGesture(count: 2)
                        .onEnded { _ in resetView() }
                        .exclusively(before: SpatialTapGesture(count: 1).onEnded { value in
                            pickFurniture(at: value.location, t: t)
                        })
                )
                .simultaneousGesture(
                    DragGesture(minimumDistance: 6)
                        .onChanged { value in
                            offset = CGSize(width: lastOffset.width + value.translation.width,
                                            height: lastOffset.height + value.translation.height)
                        }
                        .onEnded { _ in lastOffset = offset }
                )
                .simultaneousGesture(
                    MagnificationGesture()
                        .onChanged { value in
                            scale = min(6, max(0.6, lastScale * value))
                        }
                        .onEnded { _ in lastScale = scale }
                )

                // 选中提示条 & 尺寸标注
                VStack {
                    if let hit = selectedItem {
                        Text("\(hit.furniture.name) · \(String(format: "%.1f×%.1fm", hit.furniture.size.width, hit.furniture.size.depth))\(hit.furniture.movable ? "" : " · 固定")")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(Color(uiColor: SceneContent.ink))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(.white.opacity(0.92), in: Capsule())
                            .padding(.top, hasTopControls ? 48 : 8)
                    }
                    Spacer()
                    HStack {
                        Text("轻点选中 · 拖动平移 · 捏合缩放 · 双击复位")
                            .font(.caption2.weight(.medium))
                            .foregroundStyle(Color(uiColor: SceneContent.ink))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(.white.opacity(0.92), in: Capsule())
                    }
                    .padding(.bottom, 8)
                }
                .allowsHitTesting(false)
            }
            .onChange(of: rooms.map(\.id)) { _, _ in resetView() }
        }
    }

    private func resetView() {
        withAnimation(.easeOut(duration: 0.2)) {
            scale = 1
            lastScale = 1
            offset = .zero
            lastOffset = .zero
        }
    }

    private func drawGrid(in context: inout GraphicsContext, size: CGSize, t: Transform2D) {
        let stepPx = t.pixelsPerMeter
        guard stepPx >= 18 else { return }
        let topLeft = t.toWorld(CGPoint(x: 0, y: 0))
        let bottomRight = t.toWorld(CGPoint(x: size.width, y: size.height))
        let xStart = floor(min(topLeft.x, bottomRight.x))
        let xEnd = ceil(max(topLeft.x, bottomRight.x))
        let zStart = floor(min(topLeft.z, bottomRight.z))
        let zEnd = ceil(max(topLeft.z, bottomRight.z))
        var grid = Path()
        var x = xStart
        while x <= xEnd {
            let p0 = t.toScreen(Point(x: x, z: zStart))
            let p1 = t.toScreen(Point(x: x, z: zEnd))
            grid.move(to: p0)
            grid.addLine(to: p1)
            x += 1
        }
        var z = zStart
        while z <= zEnd {
            let p0 = t.toScreen(Point(x: xStart, z: z))
            let p1 = t.toScreen(Point(x: xEnd, z: z))
            grid.move(to: p0)
            grid.addLine(to: p1)
            z += 1
        }
        context.stroke(grid, with: .color(Color(uiColor: SceneContent.ink).opacity(0.06)), lineWidth: 1)
    }

    private func drawRoom(_ room: Room, in context: inout GraphicsContext, t: Transform2D) {
        guard room.polygon.count >= 3 else { return }
        var floor = Path()
        let first = t.toScreen(room.polygon[0])
        floor.move(to: first)
        for p in room.polygon.dropFirst() {
            floor.addLine(to: t.toScreen(p))
        }
        floor.closeSubpath()
        context.fill(floor, with: .color(Color(red: 0.89, green: 0.93, blue: 0.91)))
        context.stroke(floor, with: .color(Color(uiColor: SceneContent.ink).opacity(0.28)), lineWidth: 1.5)

        // 绘制墙体与门窗
        for surface in room.surfaces {
            let c = surface.pose
            let hw = surface.size.width / 2
            let cosY = cos(c.yaw)
            let sinY = sin(c.yaw)
            let p0 = t.toScreen(Point(x: c.x - cosY * hw, z: c.z + sinY * hw))
            let p1 = t.toScreen(Point(x: c.x + cosY * hw, z: c.z - sinY * hw))
            var line = Path()
            line.move(to: p0)
            line.addLine(to: p1)
            switch surface.kind {
            case "wall":
                context.stroke(line, with: .color(Color(uiColor: SceneContent.ink)),
                               style: StrokeStyle(lineWidth: max(2.5, CGFloat(max(0.08, surface.size.depth)) * t.pixelsPerMeter * 0.7), lineCap: .square))
            case "window":
                context.stroke(line, with: .color(Color(red: 0.18, green: 0.57, blue: 0.73)),
                               style: StrokeStyle(lineWidth: 4.5, lineCap: .butt))
            case "door":
                context.stroke(line, with: .color(Color(red: 0.78, green: 0.50, blue: 0.22)),
                               style: StrokeStyle(lineWidth: 4, lineCap: .butt))
            default: // opening
                context.stroke(line, with: .color(Color(red: 0.78, green: 0.50, blue: 0.22).opacity(0.75)),
                               style: StrokeStyle(lineWidth: 2.5, lineCap: .butt, dash: [5, 4]))
            }
        }

        // 多房整组查看时标注房名
        if rooms.count > 1 {
            let centroid = SplitGeometry.centroid(room.polygon)
            let pt = t.toScreen(centroid)
            let text = Text(room.name).font(.caption2.bold()).foregroundColor(Color(uiColor: SceneContent.ink).opacity(0.65))
            context.draw(text, at: pt)
        }
    }

    private func drawFurniture(_ item: Furniture, isSelected: Bool, in context: inout GraphicsContext, t: Transform2D) {
        let center = t.toScreen(Point(x: item.pose.x, z: item.pose.z))
        let w = max(6, CGFloat(item.size.width) * t.pixelsPerMeter)
        let d = max(6, CGFloat(item.size.depth) * t.pixelsPerMeter)
        var sub = context
        sub.translateBy(x: center.x, y: center.y)
        // 右手 yaw 绕 Y 轴向上：在 X-Z 俯视图（Z 向下）上对应 -yaw 旋转。
        sub.rotate(by: .radians(-item.pose.yaw))
        let rect = CGRect(x: -w / 2, y: -d / 2, width: w, height: d)
        let shape = Path(roundedRect: rect, cornerRadius: min(5, min(w, d) * 0.16))
        let fill = FurniturePalette.swiftUIColor(for: item.category)
        sub.fill(shape, with: .color(isSelected ? Color(uiColor: SceneContent.accent).opacity(0.45) : fill.opacity(0.85)))
        sub.stroke(shape,
                   with: .color(isSelected ? Color(uiColor: SceneContent.accent) : Color(uiColor: SceneContent.ink).opacity(0.55)),
                   lineWidth: isSelected ? 2.5 : 1)
        if min(w, d) >= 22 && max(w, d) >= 34 {
            let fontSize = min(11, max(8, min(w, d) * 0.28))
            let label = Text(item.name)
                .font(.system(size: fontSize, weight: .medium))
                .foregroundColor(Color(uiColor: SceneContent.ink))
            sub.draw(label, at: .zero)
        }
    }

    private func pickFurniture(at point: CGPoint, t: Transform2D) {
        let world = t.toWorld(point)
        var picked: String?
        var bestArea = Double.infinity
        for room in rooms {
            for item in room.furniture {
                let dx = world.x - item.pose.x
                let dz = world.z - item.pose.z
                let c = cos(item.pose.yaw), s = sin(item.pose.yaw)
                let localX = dx * c - dz * s
                let localZ = dx * s + dz * c
                if abs(localX) <= item.size.width / 2 + 0.08 && abs(localZ) <= item.size.depth / 2 + 0.08 {
                    let area = item.size.width * item.size.depth
                    if area < bestArea {
                        bestArea = area
                        picked = item.id
                    }
                }
            }
        }
        selected = picked
    }
}
