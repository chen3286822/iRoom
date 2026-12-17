import Combine
import RealityKit
import UIKit

@MainActor
enum SceneContent {
    static let ink = UIColor(red: 0.03, green: 0.27, blue: 0.28, alpha: 1)
    static let accent = UIColor(red: 0, green: 0.65, blue: 0.56, alpha: 1)
    static let background = UIColor(red: 0.95, green: 0.98, blue: 0.97, alpha: 1)
    private static let unit = MeshResource.generateBox(size: 1)

    static func bar(_ size: SIMD3<Float>, at center: SIMD3<Float>, color: UIColor,
                    opacity: Float = 1) -> ModelEntity {
        var material = UnlitMaterial(color: color)
        if opacity < 1 { material.blending = .transparent(opacity: .init(scale: opacity)) }
        let entity = ModelEntity(mesh: unit, materials: [material])
        entity.scale = size
        entity.position = center
        return entity
    }

    static func structure(_ room: Room) -> Entity {
        let root = Entity()
        let height = room.floorHeight
        let indices = room.floorTriangles
        if !indices.isEmpty {
            var floor = MeshDescriptor(name: room.id)
            floor.positions = .init(room.polygon.map { [Float($0.x), height, Float($0.z)] })
            floor.normals = .init(Array(repeating: [0, 1, 0], count: room.polygon.count))
            floor.primitives = .triangles(indices)
            if let mesh = try? MeshResource.generate(from: [floor]) {
                let stone = UIColor(red: 0.86, green: 0.91, blue: 0.89, alpha: 1)
                root.addChild(ModelEntity(mesh: mesh, materials: [UnlitMaterial(color: stone)]))
            }
        }

        let apertures = room.surfaces.filter { $0.kind != "wall" }
        for surface in room.surfaces {
            let node = Entity()
            node.position = surface.pose.scenePosition
            node.orientation = surface.pose.sceneOrientation
            let size = surface.size.sceneSize
            if surface.kind == "wall" {
                let depth = max(0.075, size.z)
                for panel in surface.wallPanels(excluding: apertures) {
                    let width = Float(panel.width), x = Float(panel.midX)
                    node.addChild(bar([width, Float(panel.height), depth], at: [x, Float(panel.midY), 0],
                                      color: ink, opacity: 0.14))
                    if panel.minY < -surface.size.height / 2 + 0.01 {
                        node.addChild(bar([width, 0.045, depth], at: [x, Float(panel.minY) + 0.023, 0],
                                          color: ink))
                    }
                }
            } else {
                let window = surface.kind == "window"
                let trim = window ? UIColor(red: 0.18, green: 0.57, blue: 0.73, alpha: 1) :
                    UIColor(red: 0.72, green: 0.47, blue: 0.21, alpha: 1)
                for side: Float in [-1, 1] {
                    node.addChild(bar([0.034, size.y, 0.06], at: [side * size.x / 2, 0, 0], color: trim))
                }
                if surface.kind != "opening" {
                    node.addChild(bar([size.x, 0.034, 0.06], at: [0, size.y / 2, 0], color: trim))
                }
                if window {
                    node.addChild(bar([size.x, 0.034, 0.06], at: [0, -size.y / 2, 0], color: trim))
                    node.addChild(bar([size.x, size.y, 0.012], at: .zero, color: trim, opacity: 0.22))
                }
            }
            root.addChild(node)
        }
        return root
    }
}

@MainActor
final class FurnitureNode {
    let root = Entity()
    private(set) var furniture: Furniture
    private(set) var pose: Pose
    private(set) var status = "未重建"
    private var outline = [ModelEntity]()
    private var model: Entity?
    private var source: URL?
    private var request: AnyCancellable?
    private var selected = false
    var onModelChange: (() -> Void)?

    init(_ furniture: Furniture) {
        self.furniture = furniture
        pose = furniture.pose
        let size = furniture.size.sceneSize
        root.name = furniture.id
        root.components.set(CollisionComponent(shapes: [.generateBox(size: size)]))
        root.position = pose.scenePosition
        root.orientation = pose.sceneOrientation

        // 扫描框只绘制十二条边，不用实体方块或照片代替实拍模型。
        for axis in 0..<3 {
            let u = (axis + 1) % 3, v = (axis + 2) % 3
            var bar = SIMD3<Float>(repeating: 0.018)
            bar[axis] = size[axis] + 0.018
            for a: Float in [-0.5, 0.5] {
                for b: Float in [-0.5, 0.5] {
                    var center = SIMD3<Float>.zero
                    center[u] = a * size[u]
                    center[v] = b * size[v]
                    let edge = SceneContent.bar(bar, at: center, color: SceneContent.ink)
                    outline.append(edge)
                    root.addChild(edge)
                }
            }
        }
    }

    func move(to pose: Pose) {
        guard pose != self.pose else { return }
        self.pose = pose
        root.position = pose.scenePosition
        root.orientation = pose.sceneOrientation
    }

    func highlight(_ value: Bool) {
        guard selected != value else { return }
        selected = value
        updateOutline()
    }

    private func updateOutline() {
        let material = UnlitMaterial(color: selected ? SceneContent.accent : SceneContent.ink)
        for edge in outline {
            edge.isEnabled = selected || model == nil
            edge.model?.materials = [material]
        }
    }

    func update(_ furniture: Furniture, url: URL?) {
        self.furniture = furniture
        guard url != source else {
            if url == nil { status = furniture.model == nil ? "未重建" : "模型未就绪" }
            return
        }
        source = url
        request?.cancel()
        model?.removeFromParent()
        model = nil
        updateOutline()
        guard let url, url.isFileURL else {
            status = furniture.model == nil ? "未重建" : "模型未就绪"
            return
        }
        status = "载入中"
        request = Entity.loadAsync(contentsOf: url)
            .receive(on: DispatchQueue.main)
            .sink { [weak self] completion in
                guard let self, self.source == url, case .failure = completion else { return }
                self.status = "模型载入失败"
                self.onModelChange?()
            } receiveValue: { [weak self] asset in
                guard let self, self.source == url else { return }
                self.fit(asset)
                self.onModelChange?()
            }
    }

    private func fit(_ asset: Entity) {
        // 保留 USDZ 内部节点变换和材质，在外层按扫描尺寸缩放并抵消原点偏移。
        let container = Entity()
        container.addChild(asset)
        let bounds = container.visualBounds(relativeTo: container)
        guard let fit = furniture.size.fitModel(center: bounds.center, extents: bounds.extents) else {
            status = "模型尺寸无效"
            return
        }
        container.scale = fit.scale
        container.position = fit.offset
        root.addChild(container)
        model = container
        status = "实拍重建"
        updateOutline()
    }
}
