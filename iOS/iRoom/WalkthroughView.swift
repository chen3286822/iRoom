import Combine
import RealityKit
import SwiftUI
import UIKit

@MainActor
enum WalkGeometry {
    static func roomCenter(_ room: Room) -> Point {
        SplitGeometry.centroid(room.polygon)
    }

    static func roomFloor(_ room: Room) -> Float {
        room.floorHeight
    }

    static func ceilingHeight(_ room: Room) -> Float {
        if let wall = room.surfaces.first(where: { $0.kind == "wall" }) {
            return Float(wall.pose.y + wall.size.height / 2)
        }
        return room.floorHeight + 2.8
    }

    static func containsPoint(_ room: Room, x: Double, z: Double) -> Bool {
        SplitGeometry.inside(Point(x: x, z: z), room.polygon, includeBoundary: true)
    }

    static func surfaceToWorld(_ surface: Surface, lx: Double, ly: Double, lz: Double) -> SIMD3<Float> {
        let c = cos(surface.pose.yaw), s = sin(surface.pose.yaw)
        let wx = surface.pose.x + lx * c + lz * s
        let wy = surface.pose.y + ly
        let wz = surface.pose.z - lx * s + lz * c
        return SIMD3<Float>(Float(wx), Float(wy), Float(wz))
    }

    static func isInsideFurniture(_ f: Furniture, x: Double, z: Double, pad: Double) -> Bool {
        let dx = x - f.pose.x, dz = z - f.pose.z
        let c = cos(f.pose.yaw), s = sin(f.pose.yaw)
        let lx = dx * c - dz * s
        let lz = dx * s + dz * c
        return abs(lx) < f.size.width / 2 + pad && abs(lz) < f.size.depth / 2 + pad
    }

    static func spawnPoint(in room: Room) -> (pos: SIMD3<Float>, yaw: Float) {
        let center = roomCenter(room)
        let floor = roomFloor(room)
        let xs = room.polygon.map(\.x), zs = room.polygon.map(\.z)
        let minX = xs.min() ?? 0, maxX = xs.max() ?? 1
        let minZ = zs.min() ?? 0, maxZ = zs.max() ?? 1

        func isClear(_ x: Double, _ z: Double) -> Bool {
            guard containsPoint(room, x: x, z: z) else { return false }
            return !room.furniture.contains { isInsideFurniture($0, x: x, z: z, pad: 0.28) }
        }

        var spawn = room.sampleSpawn ?? center
        if !isClear(spawn.x, spawn.z) {
            var bestDist = Double.infinity
            var gx = minX + 0.35
            while gx <= maxX - 0.35 {
                var gz = minZ + 0.35
                while gz <= maxZ - 0.35 {
                    if isClear(gx, gz) {
                        let d = hypot(gx - center.x, gz - center.z)
                        if d < bestDist {
                            bestDist = d
                            spawn = Point(x: gx, z: gz)
                        }
                    }
                    gz += 0.3
                }
                gx += 0.3
            }
        }

        var yaw: Float = 0
        if let target = room.sampleTarget {
            yaw = Float(atan2(spawn.x - target.x, spawn.z - target.z))
        } else if let first = room.furniture.first {
            yaw = Float(atan2(-(first.pose.x - spawn.x), -(first.pose.z - spawn.z)))
        } else if hypot(center.x - spawn.x, center.z - spawn.z) > 0.2 {
            yaw = Float(atan2(-(center.x - spawn.x), -(center.z - spawn.z)))
        }
        return (SIMD3<Float>(Float(spawn.x), floor + 1.6, Float(spawn.z)), yaw)
    }

    struct WallSegment {
        let ax: Double, az: Double
        let bx: Double, bz: Double
        let halfDepth: Double
    }

    static func solidWalls(for rooms: [Room]) -> [WallSegment] {
        var segments: [WallSegment] = []
        for room in rooms {
            let floor = Double(room.floorHeight)
            let apertures = room.surfaces.filter {
                ($0.kind == "door" || $0.kind == "opening") &&
                    !(room.group == "exampleHome" && $0.id == "exLivEntry")
            }
            for surface in room.surfaces where surface.kind == "wall" {
                for panel in surface.wallPanels(excluding: apertures) {
                    let wy0 = surface.pose.y + Double(panel.minY)
                    let wy1 = surface.pose.y + Double(panel.maxY)
                    // 仅阻挡人体高度区间的实心墙段，门洞上方过梁不挡通行。
                    if wy1 <= floor + 0.35 || wy0 >= floor + 1.85 { continue }
                    let a = surfaceToWorld(surface, lx: Double(panel.minX), ly: 0, lz: 0)
                    let b = surfaceToWorld(surface, lx: Double(panel.maxX), ly: 0, lz: 0)
                    segments.append(WallSegment(
                        ax: Double(a.x), az: Double(a.z),
                        bx: Double(b.x), bz: Double(b.z),
                        halfDepth: max(0.06, surface.size.depth / 2)
                    ))
                }
            }
        }
        return segments
    }

    static func isBlocked(x: Double, z: Double, walls: [WallSegment], rooms: [Room], radius: Double = 0.22) -> Bool {
        for seg in walls {
            let vx = seg.bx - seg.ax, vz = seg.bz - seg.az
            let len2 = vx * vx + vz * vz
            let t = len2 > 1e-8 ? max(0, min(1, ((x - seg.ax) * vx + (z - seg.az) * vz) / len2)) : 0
            let px = seg.ax + vx * t, pz = seg.az + vz * t
            if hypot(x - px, z - pz) < radius + seg.halfDepth { return true }
        }
        for room in rooms {
            for item in room.furniture {
                if isInsideFurniture(item, x: x, z: z, pad: radius * 0.65) { return true }
            }
        }
        return false
    }

    private static func hexColor(_ hex: String?) -> UIColor? {
        guard let raw = hex?.trimmingCharacters(in: .whitespacesAndNewlines),
              raw.hasPrefix("#"), raw.count == 7,
              let value = UInt32(raw.dropFirst(), radix: 16) else { return nil }
        return UIColor(
            red: CGFloat((value >> 16) & 0xFF) / 255.0,
            green: CGFloat((value >> 8) & 0xFF) / 255.0,
            blue: CGFloat(value & 0xFF) / 255.0,
            alpha: 1
        )
    }

    private static func loadPhotoTexture(_ url: URL?) -> TextureResource? {
        guard let url else { return nil }
        if let cg = UIImage(contentsOfFile: url.path)?.cgImage,
           let tex = try? TextureResource.generate(from: cg, options: .init(semantic: .color)) {
            return tex
        }
        return try? TextureResource.load(contentsOf: url, options: .init(semantic: .color))
    }

    private static func surfaceMaterial(_ name: String, fallback: UIColor, tint: UIColor? = nil, useTexture: Bool = true, useNormal: Bool = true) -> PhysicallyBasedMaterial {
        var material = PhysicallyBasedMaterial()
        material.baseColor.tint = tint ?? fallback
        material.roughness = name == "plasterWall" ? 0.88 : 0.53
        if useTexture, let url = Bundle.main.url(forResource: name + "_diff", withExtension: "jpg"),
           let color = try? TextureResource.load(contentsOf: url, options: .init(semantic: .color)) {
            material.baseColor = .init(tint: tint ?? .white, texture: .init(color))
        }
        if useNormal, let url = Bundle.main.url(forResource: name + "_nor_gl", withExtension: "jpg"),
           let normal = try? TextureResource.load(contentsOf: url, options: .init(semantic: .normal)) {
            material.normal.texture = .init(normal)
        }
        return material
    }

    private static let oak = surfaceMaterial("oakFloor", fallback: .systemBrown)
    private static let stone = surfaceMaterial("stoneFloor", fallback: .lightGray)

    private static let plaster = surfaceMaterial("plasterWall", fallback: .white)

    static func indoorStructure(_ room: Room, floorAOURL: URL? = nil, textures: [String: URL] = [:]) -> Entity {
        let root = Entity()
        let height = room.floorHeight
        let indices = room.floorTriangles
        let floorSpec = room.appearance?.floor
        let wallSpec = room.appearance?.wall
        let ceilSpec = room.appearance?.ceiling
        let centerX = room.polygon.map(\.x).reduce(0, +) / Double(max(1, room.polygon.count))
        let centerZ = room.polygon.map(\.z).reduce(0, +) / Double(max(1, room.polygon.count))
        let roomCenter = SIMD3<Double>(centerX, Double(height) + 1.0, centerZ)
        if !indices.isEmpty {
            var floor = MeshDescriptor(name: room.id + "-floor")
            floor.positions = .init(room.polygon.map { [Float($0.x), height, Float($0.z)] })
            floor.normals = .init(Array(repeating: [0, 1, 0], count: room.polygon.count))
            let xs = room.polygon.map(\.x), zs = room.polygon.map(\.z)
            let minX = xs.min() ?? 0, maxX = xs.max() ?? 1
            let minZ = zs.min() ?? 0, maxZ = zs.max() ?? 1
            let spanX = max(0.1, maxX - minX), spanZ = max(0.1, maxZ - minZ)
            let realFloorTex = room.floorTexture.flatMap { loadPhotoTexture(textures[$0]) }
            if realFloorTex != nil {
                floor.textureCoordinates = .init(room.polygon.map {
                    [Float(($0.x - minX) / spanX), Float(1.0 - ($0.z - minZ) / spanZ)]
                })
            } else {
                floor.textureCoordinates = .init(room.polygon.map { [Float($0.x / 2), Float(-$0.z / 2)] })
            }
            floor.primitives = .triangles(indices)
            if let mesh = try? MeshResource.generate(from: [floor]) {
                let mat: PhysicallyBasedMaterial
                if let realFloorTex {
                    var realMat = PhysicallyBasedMaterial()
                    realMat.baseColor = .init(tint: .white, texture: .init(realFloorTex))
                    realMat.roughness = 0.65
                    realMat.faceCulling = .none
                    mat = realMat
                } else {
                    let wet = floorSpec?.material == "stoneFloor"
                        || (floorSpec == nil && room.name.contains { "厨卫厕浴".contains($0) })
                    if let tint = hexColor(floorSpec?.tint) {
                        mat = surfaceMaterial(wet ? "stoneFloor" : "oakFloor", fallback: wet ? .lightGray : .systemBrown, tint: tint)
                    } else {
                        mat = wet ? stone : oak
                    }
                }
                root.addChild(ModelEntity(mesh: mesh, materials: [mat]))
            }
        }

        // 示例户型使用随包遮挡图；实扫房间使用服务端按任意多边形烘焙的 floorAO PNG。
        if room.group == "exampleHome", room.polygon.count == 4,
           let url = Bundle.main.url(forResource: room.id + "Floor", withExtension: "png"),
           let texture = try? TextureResource.load(contentsOf: url, options: .init(semantic: .color)) {
            var shadow = UnlitMaterial()
            shadow.color = .init(tint: .white, texture: .init(texture))
            shadow.blending = .transparent(opacity: .init(scale: 1))
            var layer = MeshDescriptor(name: room.id + "-occlusion")
            layer.positions = .init(room.polygon.map { [Float($0.x), height + 0.002, Float($0.z)] })
            layer.textureCoordinates = .init([[0, 1], [1, 1], [1, 0], [0, 0]])
            layer.primitives = .triangles(indices)
            if let mesh = try? MeshResource.generate(from: [layer]) {
                root.addChild(ModelEntity(mesh: mesh, materials: [shadow]))
            }
        } else if room.floorTexture == nil, let aoURL = floorAOURL, !indices.isEmpty,
                  let texture = try? TextureResource.load(contentsOf: aoURL, options: .init(semantic: .color)) {
            let xs = room.polygon.map(\.x), zs = room.polygon.map(\.z)
            let minX = xs.min() ?? 0, maxX = xs.max() ?? 1
            let minZ = zs.min() ?? 0, maxZ = zs.max() ?? 1
            let spanX = max(0.1, maxX - minX), spanZ = max(0.1, maxZ - minZ)
            var shadow = UnlitMaterial()
            shadow.color = .init(tint: .white, texture: .init(texture))
            shadow.blending = .transparent(opacity: .init(scale: 1))
            var layer = MeshDescriptor(name: room.id + "-ao")
            layer.positions = .init(room.polygon.map { [Float($0.x), height + 0.003, Float($0.z)] })
            layer.textureCoordinates = .init(room.polygon.map {
                [Float(($0.x - minX) / spanX), Float(1.0 - ($0.z - minZ) / spanZ)]
            })
            layer.primitives = .triangles(indices)
            if let mesh = try? MeshResource.generate(from: [layer]) {
                root.addChild(ModelEntity(mesh: mesh, materials: [shadow]))
            }
        }

        // 柔和天花板增强室内包裹感（单面朝下，方便从上方观察）。
        let ceilY = ceilingHeight(room)
        if !indices.isEmpty {
            var ceil = MeshDescriptor(name: room.id + "-ceil")
            ceil.positions = .init(room.polygon.map { [Float($0.x), ceilY, Float($0.z)] })
            ceil.normals = .init(Array(repeating: [0, -1, 0], count: room.polygon.count))
            var reversed: [UInt32] = []
            reversed.reserveCapacity(indices.count)
            var i = 0
            while i + 2 < indices.count {
                reversed += [indices[i], indices[i + 2], indices[i + 1]]
                i += 3
            }
            ceil.primitives = .triangles(reversed)
            if let mesh = try? MeshResource.generate(from: [ceil]) {
                let mat = SimpleMaterial(
                    color: hexColor(ceilSpec?.tint) ?? UIColor(red: 0.97, green: 0.98, blue: 0.96, alpha: 1),
                    roughness: 0.98, isMetallic: false
                )
                root.addChild(ModelEntity(mesh: mesh, materials: [mat]))
            }
        }

        let unit = MeshResource.generateBox(size: 1)
        let apertures = room.surfaces.filter { $0.kind != "wall" }
        let baseboardColor = UIColor(red: 0.72, green: 0.67, blue: 0.59, alpha: 1)
        let baseWallMat: PhysicallyBasedMaterial = {
            let cleanWallTint = hexColor(wallSpec?.tint) ?? UIColor(red: 0.94, green: 0.93, blue: 0.90, alpha: 1)
            if room.group != "exampleHome" {
                // 实扫房间不使用偏暗的水泥灰底图和粗糙灰泥法线，按真实采样色调干净着色。
                return surfaceMaterial("plasterWall", fallback: .white, tint: cleanWallTint, useTexture: false, useNormal: false)
            }
            if let tint = hexColor(wallSpec?.tint) {
                return surfaceMaterial("plasterWall", fallback: .white, tint: tint)
            }
            return plaster
        }()

        for surface in room.surfaces {
            let node = Entity()
            node.position = surface.pose.scenePosition
            node.orientation = surface.pose.sceneOrientation
            let size = surface.size.sceneSize
            if surface.kind == "wall" {
                let depth = max(0.08, size.z)
                let realWallTex = surface.texture.flatMap { loadPhotoTexture(textures[$0]) }
                let inwardSign = Float(TextureBaker.inwardZSign(surface: surface, roomCenter: roomCenter))
                let rightDir: Float = inwardSign >= 0 ? -1 : 1
                let fullW = max(0.01, size.x), fullH = max(0.01, size.y)
                for panel in surface.wallPanels(excluding: apertures) {
                    let width = Float(panel.width), x = Float(panel.midX)
                    var wallMat = baseWallMat
                    wallMat.textureCoordinateTransform.scale = [width / 2, Float(panel.height) / 2]
                    let wallEntity = ModelEntity(mesh: unit, materials: [wallMat])
                    wallEntity.scale = [width, Float(panel.height), depth]
                    wallEntity.position = [x, Float(panel.midY), 0]
                    node.addChild(wallEntity)
                    if let realWallTex {
                        let hw = width / 2, hh = Float(panel.height) / 2
                        let y = Float(panel.midY)
                        let z = inwardSign * (depth / 2 + 0.004)
                        let lx0 = x - rightDir * hw, lx1 = x + rightDir * hw
                        let lyTop = y + hh, lyBot = y - hh
                        var quad = MeshDescriptor(name: surface.id + "-real")
                        quad.positions = .init([
                            [lx0, lyTop, z],
                            [lx1, lyTop, z],
                            [lx1, lyBot, z],
                            [lx0, lyBot, z],
                        ])
                        quad.normals = .init(Array(repeating: [0, 0, inwardSign], count: 4))
                        let u0 = rightDir * (lx0 / fullW) + 0.5
                        let u1 = rightDir * (lx1 / fullW) + 0.5
                        let vTop = (lyTop / fullH) + 0.5
                        let vBot = (lyBot / fullH) + 0.5
                        quad.textureCoordinates = .init([[u0, vTop], [u1, vTop], [u1, vBot], [u0, vBot]])
                        quad.primitives = .triangles([0, 1, 2, 0, 2, 3])
                        if let qMesh = try? MeshResource.generate(from: [quad]) {
                            var pbr = PhysicallyBasedMaterial()
                            pbr.baseColor = .init(tint: .white, texture: .init(realWallTex))
                            pbr.roughness = 0.80
                            pbr.faceCulling = .none
                            node.addChild(ModelEntity(mesh: qMesh, materials: [pbr]))
                        }
                    }
                    if panel.minY < -surface.size.height / 2 + 0.02 {
                        node.addChild(SceneContent.bar(
                            [width, 0.08, depth + 0.012],
                            at: [x, Float(panel.minY) + 0.04, 0],
                            color: baseboardColor
                        ))
                    }
                }
            } else {
                if room.group == "exampleHome" && surface.id == "exLivEntry" {
                    node.addChild(SceneContent.block([size.x, size.y, 0.075], at: .zero,
                                                     color: UIColor(red: 0.36, green: 0.21, blue: 0.12, alpha: 1)))
                    node.addChild(SceneContent.block([0.16, 0.03, 0.16], at: [-size.x * 0.3, -0.08, 0],
                                                     color: .systemBrown))
                }
                let window = surface.kind == "window"
                let trim = window
                    ? UIColor(red: 0.21, green: 0.23, blue: 0.24, alpha: 1)
                    : UIColor(red: 0.68, green: 0.45, blue: 0.25, alpha: 1)
                for side: Float in [-1, 1] {
                    node.addChild(SceneContent.bar([0.05, size.y, 0.09], at: [side * size.x / 2, 0, 0], color: trim))
                }
                if surface.kind != "opening" {
                    node.addChild(SceneContent.bar([size.x, 0.05, 0.09], at: [0, size.y / 2, 0], color: trim))
                }
                if window {
                    node.addChild(SceneContent.bar([size.x, 0.05, 0.09], at: [0, -size.y / 2, 0], color: trim))
                    node.addChild(SceneContent.bar([size.x, size.y, 0.012], at: .zero, color: .white, opacity: 0.12))
                }
            }
            root.addChild(node)
        }
        return root
    }
}

final class WalkCameraState: ObservableObject {
    @Published var currentRoomID: String?
    @Published var position: SIMD3<Float> = .zero
    @Published var yaw: Float = 0
    @Published var pitch: Float = -0.05
    @Published var selectedFurnitureID: String?
    @Published var eyeHeight: Float = 1.60
    @Published var collide: Bool = true
    var moveInput: CGVector = .zero
    var teleportRequest: (room: Room, point: Point?)?
}

private struct WalkthroughViewport: UIViewRepresentable {
    let rooms: [Room]
    let models: [String: URL]
    let floorAOs: [String: URL]
    let textures: [String: URL]
    @ObservedObject var state: WalkCameraState

    func makeUIView(context: Context) -> WalkthroughARView {
        WalkthroughARView(rooms: rooms, models: models, floorAOs: floorAOs, textures: textures, state: state)
    }

    func updateUIView(_ view: WalkthroughARView, context: Context) {
        view.sync(rooms: rooms, models: models, floorAOs: floorAOs, textures: textures, state: state)
    }
}

private final class WalkthroughARView: UIView {
    private let view = ARView(frame: .zero, cameraMode: .nonAR, automaticallyConfigureSession: false)
    private let anchor = AnchorEntity(world: SIMD3<Float>.zero)
    private let camera = PerspectiveCamera()
    private let content = Entity()
    private let sun = DirectionalLight()
    private let ceilingLight = PointLight()
    private var structure = Entity()
    private var decorLoads = Set<AnyCancellable>()

    private func loadDecor(_ rooms: [Room]) {
        decorLoads.removeAll()
        let items = rooms.flatMap { $0.sampleDecor ?? [] }
        for (name, placements) in Dictionary(grouping: items, by: \.asset) {
            guard ["planter", "vase"].contains(name),
                  let url = Bundle.main.url(forResource: name, withExtension: "usdz") else { continue }
            Entity.loadAsync(contentsOf: url)
                .receive(on: DispatchQueue.main)
                .sink(receiveCompletion: { _ in }, receiveValue: { [weak structure = self.structure] source in
                    for item in placements {
                        let node = source.clone(recursive: true)
                        node.position = [item.x, item.y, item.z]
                        node.scale = SIMD3<Float>(repeating: item.scale)
                        structure?.addChild(node)
                    }
                })
                .store(in: &decorLoads)
        }
    }

    private var nodes: [String: FurnitureNode] = [:]
    private var walls: [WalkGeometry.WallSegment] = []
    private var rooms: [Room] = []
    private var lastFloorAOKeys: [String: URL] = [:]
    private var lastTextureKeys: [String: URL] = [:]
    private var state: WalkCameraState
    private var updateSub: Cancellable?
    private var lastLookStart: (yaw: Float, pitch: Float) = (0, 0)

    init(rooms: [Room], models: [String: URL], floorAOs: [String: URL], textures: [String: URL], state: WalkCameraState) {
        self.state = state
        super.init(frame: .zero)
        addSubview(view)
        view.environment.background = .color(UIColor(red: 0.89, green: 0.93, blue: 0.91, alpha: 1))
        if let daylight = try? EnvironmentResource.load(named: "Daylight") {
            view.environment.background = .skybox(daylight)
            view.environment.lighting.resource = daylight
            view.environment.lighting.intensityExponent = rooms.contains(where: { $0.group == "exampleHome" }) ? -1 : 0.2
        }
        view.scene.addAnchor(anchor)
        anchor.addChild(content)
        anchor.addChild(camera)
        camera.camera.fieldOfViewInDegrees = 65

        let isExample = rooms.contains(where: { $0.group == "exampleHome" })
        sun.light.intensity = 2300
        sun.light.color = UIColor(red: 1, green: 0.92, blue: 0.82, alpha: 1)
        sun.shadow = DirectionalLightComponent.Shadow(maximumDistance: 20, depthBias: 1)
        sun.look(at: .zero, from: [-5, 7, -16], relativeTo: nil)
        anchor.addChild(sun)

        let fill = DirectionalLight()
        fill.light.intensity = isExample ? 900 : 1200
        fill.look(at: .zero, from: [5, 6, -4], relativeTo: nil)
        anchor.addChild(fill)

        if !isExample {
            // 反向补光避免封闭实扫房间背光墙面压黑。
            let backFill = DirectionalLight()
            backFill.light.intensity = 950
            backFill.light.color = UIColor(red: 0.96, green: 0.98, blue: 1.0, alpha: 1)
            backFill.look(at: .zero, from: [-5, 5, 8], relativeTo: nil)
            anchor.addChild(backFill)
        }

        ceilingLight.light.intensity = isExample ? 850 : 2400
        ceilingLight.light.attenuationRadius = isExample ? 9 : 14
        ceilingLight.light.color = UIColor(red: 1.0, green: 0.98, blue: 0.94, alpha: 1)
        anchor.addChild(ceilingLight)

        let lookPan = UIPanGestureRecognizer(target: self, action: #selector(handleLook))
        lookPan.maximumNumberOfTouches = 1
        let tap = UITapGestureRecognizer(target: self, action: #selector(handleTap))
        view.addGestureRecognizer(lookPan)
        view.addGestureRecognizer(tap)

        sync(rooms: rooms, models: models, floorAOs: floorAOs, textures: textures, state: state)
        if let first = rooms.first {
            let spawn = WalkGeometry.spawnPoint(in: first)
            state.position = [spawn.pos.x, first.floorHeight + state.eyeHeight, spawn.pos.z]
            state.yaw = spawn.yaw
            state.pitch = first.sampleTarget == nil ? -0.14 : -0.34
            state.currentRoomID = first.id
        }
        applyCamera()

        updateSub = view.scene.subscribe(to: SceneEvents.Update.self) { [weak self] event in
            self?.tick(dt: Float(min(0.08, event.deltaTime)))
        }
    }

    required init?(coder: NSCoder) { nil }

    deinit {
        updateSub?.cancel()
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        view.frame = bounds
    }

    private func aimSun(for rooms: [Room]) {
        guard !rooms.contains(where: { $0.group == "exampleHome" }) else {
            sun.look(at: .zero, from: [-5, 7, -16], relativeTo: nil)
            return
        }
        let windows = rooms.flatMap { room in
            room.surfaces.filter { $0.kind == "window" }.map { (room, $0) }
        }
        if let (wr, win) = windows.max(by: { $0.1.size.width * $0.1.size.height < $1.1.size.width * $1.1.size.height }) {
            let rc = WalkGeometry.roomCenter(wr)
            var nx = sin(win.pose.yaw), nz = cos(win.pose.yaw)
            if (win.pose.x - rc.x) * nx + (win.pose.z - rc.z) * nz < 0 {
                nx = -nx; nz = -nz
            }
            let target = SIMD3<Float>(Float(rc.x), wr.floorHeight + 1.0, Float(rc.z))
            let from = SIMD3<Float>(Float(rc.x + nx * 12), wr.floorHeight + 5.5, Float(rc.z + nz * 12))
            sun.look(at: target, from: from, relativeTo: nil)
        } else if let first = rooms.first {
            let rc = WalkGeometry.roomCenter(first)
            sun.look(at: [Float(rc.x), first.floorHeight + 1.0, Float(rc.z)],
                     from: [Float(rc.x) + 4.5, first.floorHeight + 8.5, Float(rc.z) - 6.0],
                     relativeTo: nil)
        }
    }

    func sync(rooms: [Room], models: [String: URL], floorAOs: [String: URL], textures: [String: URL], state: WalkCameraState) {
        self.state = state
        let aoChanged = floorAOs != lastFloorAOKeys
        let texChanged = textures != lastTextureKeys
        let roomsChanged = aoChanged || texChanged || structure.parent == nil || !self.rooms.elementsEqual(rooms) {
            $0.id == $1.id && $0.polygon == $1.polygon && $0.surfaces == $1.surfaces
                && $0.sampleDecor == $1.sampleDecor && $0.appearance == $1.appearance
                && $0.floorAO == $1.floorAO && $0.floorTexture == $1.floorTexture
        }
        self.rooms = rooms
        lastFloorAOKeys = floorAOs
        lastTextureKeys = textures
        if roomsChanged {
            structure.removeFromParent()
            structure = Entity()
            for r in rooms {
                let aoURL = r.floorAO.flatMap { floorAOs[$0] }
                structure.addChild(WalkGeometry.indoorStructure(r, floorAOURL: aoURL, textures: textures))
            }
            content.addChild(structure)
            loadDecor(rooms)
            walls = WalkGeometry.solidWalls(for: rooms)
            aimSun(for: rooms)
        }

        let allFurniture = rooms.flatMap(\.furniture)
        let ids = Set(allFurniture.map(\.id))
        for (id, node) in nodes where !ids.contains(id) {
            node.root.removeFromParent()
            nodes.removeValue(forKey: id)
        }
        let roomByFurniture = Dictionary(
            rooms.flatMap { r in r.furniture.map { ($0.id, r) } },
            uniquingKeysWith: { first, _ in first }
        )
        for item in allFurniture {
            if nodes[item.id]?.furniture.size != item.size {
                nodes[item.id]?.root.removeFromParent()
                let node = FurnitureNode(item)
                node.setStyle(.solid)
                nodes[item.id] = node
                content.addChild(node.root)
            }
            guard let node = nodes[item.id] else { continue }
            node.setStyle(.solid)
            if let owner = roomByFurniture[item.id], owner.group != "exampleHome" {
                if item.category == "storage",
                   (owner.name.contains("厨") || item.pose.y - item.size.height / 2 > Double(owner.floorHeight) + 0.45) {
                    node.setFallbackMaterial(color: UIColor(red: 0.78, green: 0.80, blue: 0.81, alpha: 1), roughness: 0.42)
                }
                let rc = WalkGeometry.roomCenter(owner)
                let sign = Float(TextureBaker.inwardZSignFurniture(item, roomCenter: SIMD3(rc.x, Double(owner.floorHeight) + 1, rc.z)))
                node.setFrontTexture(item.frontTexture.flatMap { textures[$0] }, inwardSign: sign)
            }
            node.move(to: item.pose)
            let uploaded = item.model.flatMap { models[$0] } ?? item.generatedUsdz.flatMap { models[$0] }
            node.update(item, url: uploaded)
            node.highlight(item.id == state.selectedFurnitureID)
        }
        applyCamera()
    }

    private func currentRoom(at x: Double, z: Double) -> Room? {
        if let inside = rooms.first(where: { WalkGeometry.containsPoint($0, x: x, z: z) }) {
            return inside
        }
        return rooms.min { a, b in
            let ca = WalkGeometry.roomCenter(a), cb = WalkGeometry.roomCenter(b)
            return hypot(ca.x - x, ca.z - z) < hypot(cb.x - x, cb.z - z)
        }
    }

    private func tick(dt: Float) {
        if let req = state.teleportRequest {
            state.teleportRequest = nil
            if let pt = req.point {
                state.position = [Float(pt.x), req.room.floorHeight + state.eyeHeight, Float(pt.z)]
            } else {
                let spawn = WalkGeometry.spawnPoint(in: req.room)
                state.position = [spawn.pos.x, req.room.floorHeight + state.eyeHeight, spawn.pos.z]
                state.yaw = spawn.yaw
                state.pitch = req.room.sampleTarget == nil ? -0.14 : -0.34
            }
            state.currentRoomID = req.room.id
            applyCamera()
            return
        }

        let input = state.moveInput
        var pos = state.position
        let targetEyeRoom = currentRoom(at: Double(pos.x), z: Double(pos.z))
        if let r = targetEyeRoom {
            let targetY = r.floorHeight + state.eyeHeight
            pos.y += (targetY - pos.y) * min(1, dt * 8)
            if state.currentRoomID != r.id { state.currentRoomID = r.id }
        }

        let mag = hypot(input.dx, input.dy)
        if mag > 0.04 {
            let speed: Float = 2.15
            let fwd = Float(-input.dy)
            let right = Float(input.dx)
            let fx = -sin(state.yaw), fz = -cos(state.yaw)
            let rx = cos(state.yaw), rz = -sin(state.yaw)
            let dx = (fx * fwd + rx * right) * speed * dt
            let dz = (fz * fwd + rz * right) * speed * dt
            if !state.collide || !WalkGeometry.isBlocked(x: Double(pos.x + dx), z: Double(pos.z), walls: walls, rooms: rooms) {
                pos.x += dx
            }
            if !state.collide || !WalkGeometry.isBlocked(x: Double(pos.x), z: Double(pos.z + dz), walls: walls, rooms: rooms) {
                pos.z += dz
            }
            state.position = pos
        } else if abs(pos.y - state.position.y) > 0.001 {
            state.position = pos
        }
        applyCamera()
    }

    private func applyCamera() {
        camera.position = state.position
        let qYaw = simd_quatf(angle: state.yaw, axis: [0, 1, 0])
        let qPitch = simd_quatf(angle: state.pitch, axis: [1, 0, 0])
        camera.orientation = qYaw * qPitch
        if let room = rooms.first(where: { $0.id == state.currentRoomID }) {
            let center = WalkGeometry.roomCenter(room)
            ceilingLight.position = [Float(center.x), WalkGeometry.ceilingHeight(room) - 0.2, Float(center.z)]
        }
    }

    @objc private func handleLook(_ gesture: UIPanGestureRecognizer) {
        if gesture.state == .began {
            lastLookStart = (state.yaw, state.pitch)
        }
        let delta = gesture.translation(in: view)
        state.yaw = lastLookStart.yaw - Float(delta.x) * 0.0055
        state.pitch = max(-1.12, min(1.12, lastLookStart.pitch - Float(delta.y) * 0.0045))
        applyCamera()
    }

    @objc private func handleTap(_ gesture: UITapGestureRecognizer) {
        let point = gesture.location(in: view)
        var entity = view.entity(at: point)
        var hitID: String?
        while let current = entity {
            if let node = nodes[current.name], node.root === current {
                hitID = node.furniture.id
                break
            }
            entity = current.parent
        }
        state.selectedFurnitureID = hitID
        for (id, node) in nodes { node.highlight(id == hitID) }
    }
}

private struct VirtualJoystick: View {
    let onChange: (CGVector) -> Void
    @State private var knob: CGSize = .zero
    private let radius: CGFloat = 46

    var body: some View {
        ZStack {
            Circle()
                .fill(.ultraThinMaterial)
                .overlay(Circle().stroke(Color.primary.opacity(0.14), lineWidth: 1))
                .frame(width: radius * 2 + 12, height: radius * 2 + 12)
            Circle()
                .fill(Color.accentColor.opacity(0.85))
                .frame(width: 42, height: 42)
                .shadow(color: .black.opacity(0.18), radius: 5, y: 2)
                .offset(knob)
        }
        .contentShape(Circle())
        .gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { value in
                    let dx = value.translation.width
                    let dy = value.translation.height
                    let dist = hypot(dx, dy)
                    let clamped = min(radius, dist)
                    let angle = atan2(dy, dx)
                    let ox = cos(angle) * clamped
                    let oy = sin(angle) * clamped
                    knob = CGSize(width: ox, height: oy)
                    onChange(CGVector(dx: ox / radius, dy: oy / radius))
                }
                .onEnded { _ in
                    withAnimation(.spring(response: 0.25, dampingFraction: 0.72)) { knob = .zero }
                    onChange(.zero)
                }
        )
    }
}

private struct WalkMinimap: View {
    let rooms: [Room]
    @ObservedObject var state: WalkCameraState
    let onTeleport: (Room, Point) -> Void

    var body: some View {
        GeometryReader { proxy in
            let size = proxy.size
            let all = rooms.flatMap(\.polygon)
            let minX = all.map(\.x).min() ?? 0
            let maxX = all.map(\.x).max() ?? 1
            let minZ = all.map(\.z).min() ?? 0
            let maxZ = all.map(\.z).max() ?? 1
            let pad: CGFloat = 10
            let scale = min((size.width - pad * 2) / max(0.5, CGFloat(maxX - minX)),
                            (size.height - pad * 2) / max(0.5, CGFloat(maxZ - minZ)))
            let midX = CGFloat(minX + maxX) / 2
            let midZ = CGFloat(minZ + maxZ) / 2

            let toPx: (Double, Double) -> CGPoint = { x, z in
                CGPoint(x: size.width / 2 + (CGFloat(x) - midX) * scale,
                        y: size.height / 2 + (CGFloat(z) - midZ) * scale)
            }
            let toWorld: (CGPoint) -> Point = { pt in
                Point(x: Double((pt.x - size.width / 2) / scale + midX),
                      z: Double((pt.y - size.height / 2) / scale + midZ))
            }

            Canvas { ctx, _ in
                for room in rooms where room.polygon.count >= 3 {
                    var path = Path()
                    path.move(to: toPx(room.polygon[0].x, room.polygon[0].z))
                    for p in room.polygon.dropFirst() { path.addLine(to: toPx(p.x, p.z)) }
                    path.closeSubpath()
                    let isCur = room.id == state.currentRoomID
                    ctx.fill(path, with: .color(isCur ? Color(red: 0.87, green: 0.94, blue: 0.90) : Color(red: 0.94, green: 0.92, blue: 0.88)))
                    ctx.stroke(path, with: .color(Color(uiColor: SceneContent.ink).opacity(0.65)), lineWidth: 1.2)

                    for s in room.surfaces where s.kind == "door" || s.kind == "opening" {
                        let a = WalkGeometry.surfaceToWorld(s, lx: -s.size.width / 2, ly: 0, lz: 0)
                        let b = WalkGeometry.surfaceToWorld(s, lx: s.size.width / 2, ly: 0, lz: 0)
                        var line = Path()
                        line.move(to: toPx(Double(a.x), Double(a.z)))
                        line.addLine(to: toPx(Double(b.x), Double(b.z)))
                        ctx.stroke(line, with: .color(Color(red: 0.78, green: 0.50, blue: 0.22)), lineWidth: 2.5)
                    }
                    for f in room.furniture {
                        let hw = f.size.width / 2, hd = f.size.depth / 2
                        let c = cos(f.pose.yaw), s = sin(f.pose.yaw)
                        let corners = [(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)].map { lx, lz in
                            toPx(f.pose.x + lx * c + lz * s, f.pose.z - lx * s + lz * c)
                        }
                        var fp = Path()
                        fp.move(to: corners[0])
                        for pt in corners.dropFirst() { fp.addLine(to: pt) }
                        fp.closeSubpath()
                        ctx.fill(fp, with: .color(f.id == state.selectedFurnitureID ? Color.orange : Color(uiColor: SceneContent.ink).opacity(0.32)))
                    }
                }

                let p = toPx(Double(state.position.x), Double(state.position.z))
                let coneLen: CGFloat = 18
                var cone = Path()
                cone.move(to: p)
                let left = state.yaw + 0.45, right = state.yaw - 0.45
                cone.addLine(to: CGPoint(x: p.x - CGFloat(sin(left)) * coneLen, y: p.y - CGFloat(cos(left)) * coneLen))
                cone.addLine(to: CGPoint(x: p.x - CGFloat(sin(right)) * coneLen, y: p.y - CGFloat(cos(right)) * coneLen))
                cone.closeSubpath()
                ctx.fill(cone, with: .color(Color.accentColor.opacity(0.28)))

                let dot = CGRect(x: p.x - 4, y: p.y - 4, width: 8, height: 8)
                ctx.fill(Path(ellipseIn: dot), with: .color(Color.accentColor))
                ctx.stroke(Path(ellipseIn: dot), with: .color(.white), lineWidth: 1.5)
            }
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
            .overlay(RoundedRectangle(cornerRadius: 14).stroke(Color.primary.opacity(0.12)))
            .contentShape(RoundedRectangle(cornerRadius: 14))
            .gesture(SpatialTapGesture().onEnded { value in
                let pt = toWorld(value.location)
                if let target = rooms.first(where: { WalkGeometry.containsPoint($0, x: pt.x, z: pt.z) }) {
                    onTeleport(target, pt)
                }
            })
        }
    }
}

struct WalkthroughView: View {
    @Environment(\.dismiss) private var dismiss
    @EnvironmentObject private var house: Household
    let rooms: [Room]
    let initialRoom: Room
    @StateObject private var cam = WalkCameraState()
    @State private var showSplat = true

    private var currentRoom: Room {
        rooms.first { $0.id == cam.currentRoomID } ?? initialRoom
    }

    private var selectedFurniture: (room: Room, furniture: Furniture)? {
        guard let id = cam.selectedFurnitureID else { return nil }
        for r in rooms {
            if let f = r.furniture.first(where: { $0.id == id }) { return (r, f) }
        }
        return nil
    }

    private var activeSplatURL: URL? {
        guard showSplat, let sid = currentRoom.splat else { return nil }
        return house.splats[sid]
    }

    var body: some View {
        ZStack {
            if let splatURL = activeSplatURL {
                SplatViewport(rooms: rooms, splatURL: splatURL, state: cam)
                    .ignoresSafeArea()
            } else {
                WalkthroughViewport(rooms: rooms, models: house.models, floorAOs: house.floorAOs, textures: house.textures, state: cam)
                    .ignoresSafeArea()
            }

            // 中心轻准星
            Circle()
                .stroke(Color.white.opacity(0.85), lineWidth: 1.5)
                .background(Circle().fill(Color.accentColor.opacity(0.25)))
                .frame(width: 9, height: 9)
                .allowsHitTesting(false)

            VStack(spacing: 10) {
                HStack(alignment: .top, spacing: 10) {
                    Button {
                        dismiss()
                    } label: {
                        Label("退出", systemImage: "xmark")
                            .font(.subheadline.weight(.semibold))
                            .padding(.horizontal, 14)
                            .padding(.vertical, 8)
                            .background(.ultraThinMaterial, in: Capsule())
                    }
                    .buttonStyle(.plain)

                    Spacer()

                    VStack(spacing: 2) {
                        Text(currentRoom.name)
                            .font(.subheadline.weight(.bold))
                        if rooms.count > 1 {
                            Text("整屋共 \(rooms.count) 间")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        } else if currentRoom.group != "exampleHome" {
                            Text(activeSplatURL != nil ? "3DGS 照片级实景" : (currentRoom.frames != nil ? "已归档 3DGS 数据包" : "\(currentRoom.furniture.count) 件家具"))
                                .font(.caption2)
                                .foregroundStyle(activeSplatURL != nil ? Color.accentColor : Color.secondary)
                        }
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 7)
                    .background(.ultraThinMaterial, in: Capsule())

                    Spacer()

                    WalkMinimap(rooms: rooms, state: cam) { room, pt in
                        cam.teleportRequest = (room, pt)
                    }
                    .frame(width: 118, height: 98)
                }
                .padding(.horizontal, 14)
                .padding(.top, 10)

                if let hit = selectedFurniture {
                    HStack(spacing: 10) {
                        Image(systemName: "cube.fill").foregroundStyle(.tint)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(hit.furniture.name).font(.subheadline.bold())
                            Text("\(hit.room.name) · \(hit.furniture.containers.flatMap(\.items).count) 件物品")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        Spacer()
                        Button {
                            cam.selectedFurnitureID = nil
                        } label: {
                            Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
                    .padding(.horizontal, 14)
                }

                Spacer()

                if rooms.count > 1 {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 8) {
                            ForEach(rooms) { r in
                                Button {
                                    cam.teleportRequest = (r, nil)
                                } label: {
                                    Text(r.name)
                                        .font(.caption.weight(.semibold))
                                        .foregroundStyle(currentRoom.id == r.id ? .white : .primary)
                                        .padding(.horizontal, 12)
                                        .padding(.vertical, 7)
                                        .background(currentRoom.id == r.id ? Color.accentColor : Color.clear, in: Capsule())
                                        .background(.ultraThinMaterial, in: Capsule())
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        .padding(.horizontal, 14)
                    }
                }

                HStack(alignment: .bottom) {
                    VirtualJoystick { vec in
                        cam.moveInput = vec
                    }
                    Spacer()
                    VStack(alignment: .trailing, spacing: 8) {
                        if let sid = currentRoom.splat, house.splats[sid] != nil {
                            Button {
                                showSplat.toggle()
                            } label: {
                                Label(showSplat ? "3DGS 实景" : "结构白模",
                                      systemImage: showSplat ? "camera.aperture" : "cube")
                                    .font(.caption.weight(.semibold))
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 8)
                                    .background(showSplat ? AnyShapeStyle(Color.accentColor) : AnyShapeStyle(.ultraThinMaterial), in: Capsule())
                                    .foregroundStyle(showSplat ? Color.white : Color.primary)
                            }
                            .buttonStyle(.plain)
                        }
                        Button {
                            cam.collide.toggle()
                        } label: {
                            Label(cam.collide ? "防穿墙" : "自由穿墙", systemImage: cam.collide ? "figure.walk" : "sparkles")
                                .font(.caption.weight(.semibold))
                                .padding(.horizontal, 12)
                                .padding(.vertical, 8)
                                .background(cam.collide ? Color.accentColor : Color.orange, in: Capsule())
                                .foregroundStyle(.white)
                        }
                        .buttonStyle(.plain)

                        Button {
                            cam.eyeHeight = cam.eyeHeight > 1.35 ? 1.10 : 1.60
                        } label: {
                            Label(cam.eyeHeight > 1.35 ? "眼高 1.6m" : "低视角 1.1m", systemImage: "eye")
                                .font(.caption.weight(.semibold))
                                .padding(.horizontal, 12)
                                .padding(.vertical, 8)
                                .background(.ultraThinMaterial, in: Capsule())
                        }
                        .buttonStyle(.plain)

                        Text("拖动画面环视 · 轻点家具查看")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(.ultraThinMaterial, in: Capsule())
                    }
                }
                .padding(.horizontal, 18)
                .padding(.bottom, 16)
            }
        }
        .onAppear {
            cam.teleportRequest = (initialRoom, nil)
        }
        .task(id: rooms.flatMap(\.furniture).compactMap(\.model)) {
            try? await house.loadModels(rooms)
        }
    }
}
