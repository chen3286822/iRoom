for path in CommandLine.arguments.dropFirst(2) {
    let raw = try Data(contentsOf: URL(fileURLWithPath:path))
    let buf = raw.withUnsafeBytes { device.makeBuffer(bytes:$0.baseAddress!.advanced(by:32), length:$0.count-32)! }
    for i in 0...2 {
        let input = try Data(contentsOf: URL(fileURLWithPath:path + String(i)))
        let order = input.withUnsafeBytes { device.makeBuffer(bytes:$0.baseAddress!.advanced(by:128), length:$0.count-128)! }
        let view = input.withUnsafeBytes { $0.loadUnaligned(as:simd_float4x4.self) }
        let proj = input.withUnsafeBytes { $0.loadUnaligned(fromByteOffset:64,as:simd_float4x4.self) }
        var u = SplatUniforms(view:view,projection:proj,viewport:[640,480],focalX:proj.columns.0.x*320,focalY:proj.columns.1.y*240,formatVersion:2)
        let command = queue.makeCommandBuffer()!
        let e = command.makeRenderCommandEncoder(descriptor:pass)!
        e.setRenderPipelineState(pipeline)
        e.setVertexBuffer(buf,offset:0,index:0)
        e.setVertexBuffer(order,offset:0,index:1)
        e.setVertexBytes(&u,length:MemoryLayout<SplatUniforms>.stride,index:2)
        e.drawPrimitives(type:.triangleStrip,vertexStart:0,vertexCount:4,instanceCount:order.length/4)
        e.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        if let error = command.error { throw error }
        var pixels = [UInt32](repeating:0,count:640*480)
        texture.getBytes(&pixels,bytesPerRow:640*4,from:MTLRegionMake2D(0,0,640,480),mipmapLevel:0)
        try pixels.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: path + String(i) + ".bgra")) }
    }
}
