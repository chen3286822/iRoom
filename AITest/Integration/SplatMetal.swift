// Run via AITest.Integration.test_splat_metal on a Mac with a Metal device.
// The test prepends the app's uniform layout and supplies its runtime shader.
import Metal
import simd

let device = MTLCreateSystemDefaultDevice()!
let library = try device.makeLibrary(source: String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8), options: nil)
let descriptor = MTLRenderPipelineDescriptor()
descriptor.vertexFunction = library.makeFunction(name: "splatVertex")
descriptor.fragmentFunction = library.makeFunction(name: "splatFragment")
let color = descriptor.colorAttachments[0]!
color.pixelFormat = .bgra8Unorm
color.isBlendingEnabled = true
color.sourceRGBBlendFactor = .one
color.destinationRGBBlendFactor = .oneMinusSourceAlpha
// Track transmittance for development coverage measurements.
color.sourceAlphaBlendFactor = .one
color.destinationAlphaBlendFactor = .oneMinusSourceAlpha
let pipeline = try device.makeRenderPipelineState(descriptor: descriptor)
let queue = device.makeCommandQueue()!
let target = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: color.pixelFormat, width: 128, height: 128, mipmapped: false)
target.usage = .renderTarget
target.storageMode = .shared
let texture = device.makeTexture(descriptor: target)!
let pass = MTLRenderPassDescriptor()
pass.colorAttachments[0].texture = texture
pass.colorAttachments[0].loadAction = .clear
pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0)
pass.colorAttachments[0].storeAction = .store

for (version, path) in CommandLine.arguments.dropFirst(2).enumerated() {
    let bytes = try Data(contentsOf: URL(fileURLWithPath: path)).dropFirst(version == 0 ? 0 : 32)
    var projection = matrix_identity_float4x4
    projection.columns.2 = SIMD4(0, 0, -0.5, -1)
    projection.columns.3 = .zero
    var uniforms = SplatUniforms(view: matrix_identity_float4x4, projection: projection,
                                 viewport: [128, 128], focalX: 64, focalY: 64, formatVersion: Int32(version))
    let command = queue.makeCommandBuffer()!
    let encoder = command.makeRenderCommandEncoder(descriptor: pass)!
    encoder.setRenderPipelineState(pipeline)
    bytes.withUnsafeBytes { encoder.setVertexBytes($0.baseAddress!, length: $0.count, index: 0) }
    var index: UInt32 = 0
    encoder.setVertexBytes(&index, length: 4, index: 1)
    encoder.setVertexBytes(&uniforms, length: MemoryLayout<SplatUniforms>.stride, index: 2)
    encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    if let error = command.error { throw error }
    var pixel = SIMD4<UInt8>.zero
    texture.getBytes(&pixel, bytesPerRow: 4, from: MTLRegionMake2D(64, 64, 1, 1), mipmapLevel: 0)
    print(pixel.z, pixel.y, pixel.x)
}
