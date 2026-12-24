import SwiftUI
import MetalKit

final class MacCamera {
    var position = SIMD3<Float>.zero
    var yaw: Float = 0
    var pitch: Float = 0
    var keys = Set<UInt16>()
    private var origin = SIMD3<Float>.zero
    private var angles = SIMD2<Float>.zero

    func start(_ model: URL) {
        let pose = model.deletingLastPathComponent().appendingPathComponent("dataset/transforms.json")
        struct Manifest: Decodable {
            struct Frame: Decodable { let transform_matrix: [[Float]] }
            let frames: [Frame]
        }
        guard let data = try? Data(contentsOf: pose),
              let m = try? JSONDecoder().decode(Manifest.self, from: data).frames.first?.transform_matrix,
              m.count == 4, m.allSatisfy({ $0.count == 4 }) else { return }
        origin = [m[0][3], m[1][3], m[2][3]]
        angles = [atan2(m[0][2], m[2][2]), asin(min(1, max(-1, -m[1][2])))]
        reset()
    }

    func reset() {
        position = origin
        yaw = angles.x
        pitch = angles.y
        keys.removeAll()
    }

    func move(_ dt: Float) {
        func down(_ codes: UInt16...) -> Float { keys.isDisjoint(with: codes) ? 0 : 1 }
        let forward = down(13, 126) - down(1, 125)
        let right = down(2, 124) - down(0, 123)
        let delta = SIMD3<Float>(right*cos(yaw) - forward*sin(yaw), down(14) - down(12),
                                 -right*sin(yaw) - forward*cos(yaw))
        position += delta * dt * 1.5
    }
}

class MacWalkView: NSView {
    let state = MacCamera()
    var exitWalk: (() -> Void)?
    var checkDraw = CommandLine.arguments.dropFirst().first == "--smoke"
    override var acceptsFirstResponder: Bool { true }
    override func hitTest(_ point: NSPoint) -> NSView? { super.hitTest(point) == nil ? nil : self }
    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        window?.makeFirstResponder(self)
    }
    override func viewWillMove(toWindow newWindow: NSWindow?) {
        if let window { NotificationCenter.default.removeObserver(self, name: NSWindow.didResignKeyNotification, object: window) }
        if let newWindow {
            NotificationCenter.default.addObserver(self, selector: #selector(clearKeys),
                                                  name: NSWindow.didResignKeyNotification, object: newWindow)
        }
        super.viewWillMove(toWindow: newWindow)
    }
    @objc private func clearKeys() { state.keys.removeAll() }
    override func mouseDown(with event: NSEvent) { window?.makeFirstResponder(self) }
    override func mouseDragged(with event: NSEvent) {
        state.yaw -= Float(event.deltaX) * 0.005
        state.pitch = min(1.5, max(-1.5, state.pitch - Float(event.deltaY) * 0.005))
    }
    override func keyDown(with event: NSEvent) {
        if event.keyCode == 53 { exitWalk?(); return }
        if event.keyCode == 15 { state.reset() }
        else { state.keys.insert(event.keyCode) }
    }
    override func keyUp(with event: NSEvent) { state.keys.remove(event.keyCode) }
    override func resignFirstResponder() -> Bool {
        state.keys.removeAll()
        return super.resignFirstResponder()
    }
}

struct WalkView: NSViewRepresentable {
    let model: URL
    let exitWalk: () -> Void
    func makeNSView(context: Context) -> SplatMTKContainer {
        let view = SplatMTKContainer(splatURL: model)
        view.exitWalk = exitWalk
        view.state.start(model)
        return view
    }
    func updateNSView(_ nsView: SplatMTKContainer, context: Context) {}
}

extension MacWalkView {
    // The command-line smoke test checks for a nonuniform frame without saving images.
    func checkFrame(_ texture: MTLTexture, command: MTLCommandBuffer) {
        let row = (texture.width * 4 + 255) & ~255
        guard let output = texture.device.makeBuffer(length: row * texture.height, options: .storageModeShared),
              let blit = command.makeBlitCommandEncoder() else { exit(2) }
        let size = MTLSize(width: texture.width, height: texture.height, depth: 1)
        blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(), sourceSize: size,
                  to: output, destinationOffset: 0, destinationBytesPerRow: row, destinationBytesPerImage: output.length)
        blit.endEncoding()
        command.addCompletedHandler { buffer in
            guard buffer.status == .completed else { exit(2) }
            let pixels = output.contents().assumingMemoryBound(to: UInt32.self)
            var colors = Set<UInt32>()
            for y in stride(from: 0, to: size.height, by: 8) {
                for x in stride(from: 0, to: size.width, by: 8) { colors.insert(pixels[y * row / 4 + x]) }
            }
            print("Metal smoke: \(size.width)x\(size.height), \(colors.count) sampled colors")
            exit(colors.count > 8 ? 0 : 2)
        }
    }
}
