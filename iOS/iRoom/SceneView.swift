import Combine
import RealityKit
import SwiftUI

struct RoomScene: UIViewRepresentable {
    let rooms: [Room]
    @Binding var selected: String?
    @Binding var edits: [String: Pose]
    let editing: Bool
    let models: [String: URL]
    var style: RoomDisplayMode = .wireframe
    var hasTopControls: Bool = false

    func makeUIView(context: Context) -> RoomViewport {
        RoomViewport(scene: self)
    }

    func updateUIView(_ view: RoomViewport, context: Context) {
        view.render(self)
    }
}

final class RoomViewport: UIView {
    private let view = ARView(frame: .zero, cameraMode: .nonAR, automaticallyConfigureSession: false)
    private let anchor = AnchorEntity(world: SIMD3<Float>.zero)
    private let camera = PerspectiveCamera()
    private let content = Entity()
    private var structure = Entity()
    private var nodes = [String: FurnitureNode]()
    private var scene: RoomScene
    private var selection: String?
    private var selectedNode: FurnitureNode? { selection.flatMap { nodes[$0] } }

    private let caption = UILabel()
    private let hint = UILabel()
    private let pin = UIImageView(image: UIImage(systemName: "mappin.circle.fill"))
    private var frameSubscription: Cancellable?
    private let turn = UIRotationGestureRecognizer()
    private var drag: (node: FurnitureNode, pose: Pose, start: SIMD3<Float>)?
    private var orbiting = false

    private var focus = SIMD3<Float>.zero
    private var radius: Float = 1
    private var azimuth: Float = 0.42
    private var elevation: Float = 0.94
    private var zoom: Float = 1

    init(scene: RoomScene) {
        self.scene = scene
        super.init(frame: .zero)
        addSubview(view)
        view.environment.background = .color(SceneContent.background)
        view.scene.addAnchor(anchor)
        anchor.addChild(content)
        anchor.addChild(camera)
        camera.camera.fieldOfViewInDegrees = 48
        let sun = DirectionalLight()
        sun.light.intensity = 1800
        sun.look(at: .zero, from: [-3, 6, 4], relativeTo: nil)
        anchor.addChild(sun)
        let fill = DirectionalLight()
        fill.light.intensity = 900
        fill.look(at: .zero, from: [4, 4, -3], relativeTo: nil)
        anchor.addChild(fill)

        for label in [caption, hint] {
            label.font = .systemFont(ofSize: 12, weight: .medium)
            label.textColor = SceneContent.ink
            label.textAlignment = .center
            label.backgroundColor = UIColor.white.withAlphaComponent(0.92)
            label.layer.cornerRadius = 12
            label.clipsToBounds = true
            addSubview(label)
        }
        caption.lineBreakMode = .byTruncatingMiddle
        hint.numberOfLines = 0
        pin.tintColor = SceneContent.ink
        pin.backgroundColor = .white
        pin.layer.cornerRadius = 13
        pin.bounds.size = CGSize(width: 26, height: 26)
        pin.isHidden = true
        addSubview(pin)

        let tap = UITapGestureRecognizer(target: self, action: #selector(pick))
        let reset = UITapGestureRecognizer(target: self, action: #selector(frameRooms))
        reset.numberOfTapsRequired = 2
        tap.require(toFail: reset)
        let pan = UIPanGestureRecognizer(target: self, action: #selector(panScene))
        pan.maximumNumberOfTouches = 1
        turn.addTarget(self, action: #selector(rotateFurniture))
        let pinch = UIPinchGestureRecognizer(target: self, action: #selector(magnify))
        for gesture in [tap, reset, pan, turn, pinch] { view.addGestureRecognizer(gesture) }
    }

    required init?(coder: NSCoder) { nil }

    override func layoutSubviews() {
        super.layoutSubviews()
        view.frame = bounds
        let maxWidth = max(bounds.width - 32, 1)
        for label in [caption, hint] {
            let size = label.sizeThatFits(CGSize(width: maxWidth, height: .greatestFiniteMagnitude))
            label.bounds.size = CGSize(width: min(maxWidth, size.width) + 16, height: size.height + 10)
            label.center = CGPoint(x: bounds.midX, y: label === caption ?
                (scene.hasTopControls ? 48 : 8) + label.bounds.midY : bounds.height - 8 - label.bounds.midY)
        }
        updateCamera()
    }

    func render(_ input: RoomScene) {
        let rooms = input.rooms
        let styleChanged = input.style != scene.style
        let roomsChanged = structure.parent == nil || !scene.rooms.elementsEqual(rooms) {
            $0.id == $1.id && $0.polygon == $1.polygon && $0.surfaces == $1.surfaces
        }
        let rebuild = roomsChanged || styleChanged
        let selectionChanged = selection != input.selected
        if rebuild || input.editing != scene.editing || selectionChanged {
            drag = nil
            orbiting = false
            turn.isEnabled = false
        }
        scene = input
        selection = input.selected
        if rebuild {
            structure.removeFromParent()
            structure = Entity()
            for room in rooms { structure.addChild(SceneContent.structure(room, style: input.style)) }
            content.addChild(structure)
        }

        let items = rooms.flatMap(\.furniture)
        let ids = Set(items.map(\.id))
        for (id, node) in nodes where !ids.contains(id) {
            node.root.removeFromParent()
            nodes.removeValue(forKey: id)
        }
        for item in items {
            if nodes[item.id]?.furniture.size != item.size {
                nodes[item.id]?.root.removeFromParent()
                let node = FurnitureNode(item)
                node.onModelChange = { [weak self] in self?.updateCaption() }
                nodes[item.id] = node
                content.addChild(node.root)
            }
            guard let node = nodes[item.id] else { continue }
            let pose = input.edits[item.id] ?? item.pose
            if drag?.node === node && (!item.movable || node.pose != pose) { drag = nil }
            node.move(to: pose)
            node.setStyle(input.style)
            let uploaded = item.model.flatMap { input.models[$0] } ?? item.generatedUsdz.flatMap { input.models[$0] }
            node.update(item, url: uploaded)
            node.highlight(item.id == selection)
        }
        if roomsChanged {
            frameRooms()
        } else if styleChanged {
            updateCamera()
        } else if selectionChanged, let node = selectedNode {
            let point = view.project(node.pose.scenePosition)
            if point.map({ bounds.insetBy(dx: 16, dy: 48).contains($0) }) != true {
                focus = node.pose.scenePosition
                updateCamera()
            }
        }
        updateCaption()
    }

    private func updateCaption() {
        let node = selectedNode
        turn.isEnabled = scene.editing && node?.furniture.movable == true
        if let node {
            let fixed = node.furniture.movable ? "" : " · 固定"
            caption.isHidden = false
            caption.text = "\(node.furniture.name) · \(node.status)\(fixed)"
            if frameSubscription == nil {
                frameSubscription = view.scene.subscribe(to: SceneEvents.Update.self) { [weak self] _ in
                    self?.projectPin()
                }
            }
        } else {
            frameSubscription?.cancel()
            frameSubscription = nil
            pin.isHidden = true
            caption.isHidden = scene.hasTopControls
            caption.text = scene.style == .solid ? "柔和白模 · 实拍家具优先显示" : "深青线框为结构轮廓 · 实物为实拍重建"
        }
        hint.text = scene.editing ?
            "拖动可移动家具 · 双指扭转已选家具\n拖动空白处转视角 · 捏合缩放 · 双击复位" :
            "轻点选中 · 拖动转视角 · 捏合缩放 · 双击复位"
        setNeedsLayout()
    }

    private func projectPin() {
        guard let node = selectedNode else { return }
        let top = node.pose.scenePosition + SIMD3<Float>(0, Float(node.furniture.size.height / 2), 0)
        let visible = bounds.insetBy(dx: 13, dy: 24)
        guard let point = [top, node.pose.scenePosition].lazy.compactMap({ self.view.project($0) })
            .first(where: { visible.contains($0) }) else {
            pin.isHidden = true
            return
        }
        pin.center = CGPoint(x: point.x, y: max(caption.frame.maxY + 14, point.y - 14))
        pin.isHidden = false
    }

    @objc private func frameRooms() {
        let box = content.visualBounds(relativeTo: anchor)
        let extent = simd_length(box.extents)
        radius = extent.isFinite ? max(1, extent / 2) : 1
        focus = extent.isFinite && extent > 0 ? box.center : .zero
        zoom = 1
        azimuth = 0.42
        elevation = 0.94
        updateCamera()
    }

    private func updateCamera() {
        guard bounds.width > 0, bounds.height > 0 else { return }
        let aspect = Float(bounds.width / bounds.height)
        let halfAngle = atan(tan(camera.camera.fieldOfViewInDegrees * .pi / 360) * min(aspect, 1))
        let distance = max(0.6, radius * 1.05 / sin(halfAngle) / zoom)
        let direction = SIMD3<Float>(sin(azimuth) * cos(elevation), sin(elevation),
                                     cos(azimuth) * cos(elevation))
        camera.look(at: focus, from: focus + direction * distance, relativeTo: anchor)
    }

    private func furniture(at point: CGPoint) -> FurnitureNode? {
        var entity = view.entity(at: point)
        while let current = entity {
            if let node = nodes[current.name], node.root === current { return node }
            entity = current.parent
        }
        return nil
    }

    private func select(_ node: FurnitureNode?) {
        selectedNode?.highlight(false)
        selection = node?.furniture.id
        node?.highlight(true)
        scene.selected = selection
        updateCaption()
    }

    @objc private func pick(_ gesture: UITapGestureRecognizer) {
        select(furniture(at: gesture.location(in: view)))
    }

    private func planePoint(_ point: CGPoint, height: Float) -> SIMD3<Float>? {
        guard let ray = view.ray(through: point), abs(ray.direction.y) > 0.001 else { return nil }
        let distance = (height - ray.origin.y) / ray.direction.y
        return distance > 0 ? ray.origin + distance * ray.direction : nil
    }

    @objc private func panScene(_ gesture: UIPanGestureRecognizer) {
        let point = gesture.location(in: view)
        let delta = gesture.translation(in: view)
        if gesture.state == .began {
            let start = CGPoint(x: point.x - delta.x, y: point.y - delta.y)
            if scene.editing, let node = furniture(at: start), node.furniture.movable,
               let hit = planePoint(start, height: Float(node.pose.y)) {
                select(node)
                drag = (node, node.pose, hit)
            } else {
                orbiting = true
            }
        }
        if gesture.state == .cancelled || gesture.state == .failed || gesture.state == .ended {
            drag = nil
            orbiting = false
            return
        }
        if let drag, let hit = planePoint(point, height: Float(drag.pose.y)) {
            var pose = drag.pose
            pose.x += Double(hit.x - drag.start.x)
            pose.z += Double(hit.z - drag.start.z)
            commit(pose, for: drag.node)
        } else if orbiting {
            azimuth -= Float(delta.x) * 0.009
            elevation = min(1.53, max(0.48, elevation + Float(delta.y) * 0.007))
            gesture.setTranslation(.zero, in: view)
            updateCamera()
        }
    }

    @objc private func rotateFurniture(_ gesture: UIRotationGestureRecognizer) {
        guard gesture.state == .began || gesture.state == .changed, let node = selectedNode else { return }
        var pose = node.pose
        // UIKit 的顺时针旋转与俯视时的右手 yaw 符号相反。
        pose.yaw -= Double(gesture.rotation)
        gesture.rotation = 0
        commit(pose, for: node)
    }

    private func commit(_ pose: Pose, for node: FurnitureNode) {
        guard scene.editing, selectedNode === node, node.furniture.movable else { return }
        node.move(to: pose)
        scene.edits[node.furniture.id] = pose == node.furniture.pose ? nil : pose
    }

    @objc private func magnify(_ gesture: UIPinchGestureRecognizer) {
        guard gesture.state == .began || gesture.state == .changed else { return }
        let next = min(10, max(0.65, zoom * Float(gesture.scale)))
        if let hit = planePoint(gesture.location(in: view), height: focus.y) {
            focus += (hit - focus) * (1 - zoom / next)
        }
        zoom = next
        gesture.scale = 1
        updateCamera()
    }
}
