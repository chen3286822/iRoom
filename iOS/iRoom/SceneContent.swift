import Combine
import RealityKit
import SwiftUI
import UIKit

enum RoomDisplayMode: String, CaseIterable, Identifiable {
    case wireframe = "线框"
    case solid = "白模"
    case floorplan = "2D"
    var id: String { rawValue }
}

enum FurniturePalette {
    static func color(for category: String) -> UIColor {
        switch category {
        case "sofa", "bed":
            return UIColor(red: 0.56, green: 0.69, blue: 0.78, alpha: 1) // 柔和雾蓝
        case "table":
            return UIColor(red: 0.82, green: 0.73, blue: 0.60, alpha: 1) // 浅胡桃木
        case "chair":
            return UIColor(red: 0.60, green: 0.76, blue: 0.72, alpha: 1) // 浅青灰
        case "storage":
            return UIColor(red: 0.79, green: 0.81, blue: 0.74, alpha: 1) // 暖鼠尾草
        case "refrigerator", "washerDryer", "oven", "dishwasher", "television":
            return UIColor(red: 0.68, green: 0.73, blue: 0.76, alpha: 1) // 冷银灰
        case "sink", "toilet", "bathtub", "stove":
            return UIColor(red: 0.85, green: 0.87, blue: 0.88, alpha: 1) // 陶瓷白灰
        default:
            return UIColor(red: 0.76, green: 0.80, blue: 0.79, alpha: 1)
        }
    }

    static func swiftUIColor(for category: String) -> Color {
        Color(uiColor: color(for: category))
    }
}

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

    static func block(_ size: SIMD3<Float>, at center: SIMD3<Float>, color: UIColor) -> ModelEntity {
        let mesh = MeshResource.generateBox(width: size.x, height: size.y, depth: size.z, cornerRadius: min(0.025, min(size.x, min(size.y, size.z)) * 0.12))
        let material = SimpleMaterial(color: color, roughness: 0.85, isMetallic: false)
        let entity = ModelEntity(mesh: mesh, materials: [material])
        entity.position = center
        return entity
    }

    static func structure(_ room: Room, style: RoomDisplayMode = .wireframe) -> Entity {
        let root = Entity()
        let solid = style == .solid
        let height = room.floorHeight
        let indices = room.floorTriangles
        if !indices.isEmpty {
            var floor = MeshDescriptor(name: room.id)
            floor.positions = .init(room.polygon.map { [Float($0.x), height, Float($0.z)] })
            floor.normals = .init(Array(repeating: [0, 1, 0], count: room.polygon.count))
            floor.primitives = .triangles(indices)
            if let mesh = try? MeshResource.generate(from: [floor]) {
                let stone = solid
                    ? UIColor(red: 0.90, green: 0.92, blue: 0.91, alpha: 1)
                    : UIColor(red: 0.86, green: 0.91, blue: 0.89, alpha: 1)
                let mat: RealityKit.Material = solid
                    ? SimpleMaterial(color: stone, roughness: 0.95, isMetallic: false)
                    : UnlitMaterial(color: stone)
                root.addChild(ModelEntity(mesh: mesh, materials: [mat]))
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
                    if solid {
                        let wallColor = UIColor(red: 0.82, green: 0.88, blue: 0.87, alpha: 0.45)
                        var mat = SimpleMaterial(color: wallColor, roughness: 0.9, isMetallic: false)
                        mat.color = .init(tint: wallColor)
                        let wallEntity = ModelEntity(mesh: unit, materials: [mat])
                        wallEntity.scale = [width, Float(panel.height), depth]
                        wallEntity.position = [x, Float(panel.midY), 0]
                        node.addChild(wallEntity)
                    } else {
                        node.addChild(bar([width, Float(panel.height), depth], at: [x, Float(panel.midY), 0],
                                          color: ink, opacity: 0.14))
                    }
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
    private var solidBox: ModelEntity
    private var frontOverlay: ModelEntity?
    private var frontOverlayURL: URL?
    private var model: Entity?
    private var source: URL?
    private var request: AnyCancellable?
    private var selected = false
    private var style: RoomDisplayMode = .wireframe
    var onModelChange: (() -> Void)?

    init(_ furniture: Furniture) {
        self.furniture = furniture
        pose = furniture.pose
        let size = furniture.size.sceneSize
        root.name = furniture.id
        root.components.set(CollisionComponent(shapes: [.generateBox(size: size)]))
        root.position = pose.scenePosition
        root.orientation = pose.sceneOrientation

        solidBox = SceneContent.block(size, at: .zero, color: FurniturePalette.color(for: furniture.category))
        solidBox.isEnabled = false
        root.addChild(solidBox)

        // 扫描框绘制十二条边，用于线框模式和选中高亮。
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
        updateAppearance()
    }

    func setStyle(_ value: RoomDisplayMode) {
        guard style != value else { return }
        style = value
        updateAppearance()
    }

    func setFallbackMaterial(color: UIColor, roughness: Float = 0.85) {
        let material = SimpleMaterial(color: color, roughness: .float(roughness), isMetallic: false)
        solidBox.model?.materials = [material]
    }

    func setFrontTexture(_ url: URL?, inwardSign: Float) {
        guard url != frontOverlayURL else { return }
        frontOverlayURL = url
        frontOverlay?.removeFromParent()
        frontOverlay = nil
        guard let url, model == nil else { return }
        let loadedTex: TextureResource? = {
            if let cg = UIImage(contentsOfFile: url.path)?.cgImage,
               let tex = try? TextureResource.generate(from: cg, options: .init(semantic: .color)) {
                return tex
            }
            return try? TextureResource.load(contentsOf: url, options: .init(semantic: .color))
        }()
        guard let texture = loadedTex else { return }
        let size = furniture.size.sceneSize
        let hw = size.x / 2, hh = size.y / 2, z = inwardSign * (size.z / 2 + 0.005)
        let rightDir: Float = inwardSign >= 0 ? -1 : 1
        let leftX = -rightDir * hw
        let rightX = rightDir * hw
        var desc = MeshDescriptor(name: furniture.id + "-frontTex")
        desc.positions = .init([
            [leftX, hh, z],
            [rightX, hh, z],
            [rightX, -hh, z],
            [leftX, -hh, z],
        ])
        desc.normals = .init(Array(repeating: [0, 0, inwardSign], count: 4))
        desc.textureCoordinates = .init([[0, 1], [1, 1], [1, 0], [0, 0]])
        desc.primitives = .triangles([0, 1, 2, 0, 2, 3])
        guard let mesh = try? MeshResource.generate(from: [desc]) else { return }
        var mat = PhysicallyBasedMaterial()
        mat.baseColor = .init(tint: .white, texture: .init(texture))
        mat.roughness = 0.65
        mat.faceCulling = .none
        let entity = ModelEntity(mesh: mesh, materials: [mat])
        root.addChild(entity)
        frontOverlay = entity
    }

    private func updateAppearance() {
        let isSolid = style == .solid
        let hasModel = model != nil
        solidBox.isEnabled = isSolid && !hasModel
        let material = UnlitMaterial(color: selected ? SceneContent.accent : SceneContent.ink)
        let showEdges = selected || (!hasModel && !isSolid)
        frontOverlay?.isEnabled = isSolid && !hasModel
        for edge in outline {
            edge.isEnabled = showEdges
            edge.model?.materials = [material]
        }
    }

    func update(_ furniture: Furniture, url uploaded: URL?) {
        let bundledName = furniture.sampleAsset ?? furniture.asset
        let url = uploaded ?? bundledName.flatMap { name -> URL? in
            guard furniture.model == nil, name.allSatisfy({ $0.isASCII && $0.isLowercase }) else { return nil }
            return Bundle.main.url(forResource: name, withExtension: "usdz")
        }
        self.furniture = furniture
        guard url != source else {
            if url == nil { status = furniture.model == nil ? "未重建" : "模型未就绪" }
            return
        }
        source = url
        request?.cancel()
        model?.removeFromParent()
        model = nil
        updateAppearance()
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
                self.fit(asset, isUploaded: uploaded != nil)
                self.onModelChange?()
            }
    }

    private func fit(_ asset: Entity, isUploaded: Bool) {
        // 保留 USDZ 内部节点变换和材质，在外层按扫描尺寸缩放并抵消原点偏移。
        let container = Entity()
        if !isUploaded {
            let angle = furniture.sampleAsset != nil ? (furniture.sampleYaw ?? 0) : (furniture.assetYaw ?? 0)
            if angle != 0 {
                asset.orientation = simd_quatf(angle: Float(angle), axis: [0, 1, 0]) * asset.orientation
            }
        }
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
        if furniture.model != nil { status = "实拍重建" }
        else if furniture.generatedUsdz != nil && isUploaded { status = "AI 3D 模型" }
        else if furniture.sampleAsset != nil { status = "示例模型" }
        else { status = "模型库 PBR" }
        updateAppearance()
    }
}
