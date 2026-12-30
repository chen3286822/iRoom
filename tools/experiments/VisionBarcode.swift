import AppKit
import Foundation
import Vision

// Non-generative visual QR / barcode detector via Apple Vision.
// Usage: vision_barcode <image1.png> [image2.png ...]
// Outputs JSON array of {"path": ..., "barcodes": [{"symbology": ..., "payload": ..., "confidence": ...}]}

struct BarcodeItem: Encodable {
    let symbology: String
    let payload: String
    let confidence: Float
}

struct BarcodeResult: Encodable {
    let path: String
    let barcodes: [BarcodeItem]
}

var results: [BarcodeResult] = []
for path in CommandLine.arguments.dropFirst() {
    guard let img = NSImage(contentsOfFile: path),
          let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        results.append(BarcodeResult(path: path, barcodes: []))
        continue
    }
    let req = VNDetectBarcodesRequest()
    req.symbologies = [.qr, .ean13, .ean8, .code128, .upce]
    let handler = VNImageRequestHandler(cgImage: cg, options: [:])
    try handler.perform([req])
    var items: [BarcodeItem] = []
    for obs in req.results ?? [] {
        if let payload = obs.payloadStringValue, !payload.isEmpty {
            items.append(BarcodeItem(
                symbology: obs.symbology.rawValue,
                payload: payload,
                confidence: obs.confidence
            ))
        }
    }
    results.append(BarcodeResult(path: path, barcodes: items))
}

let enc = JSONEncoder()
enc.outputFormatting = [.prettyPrinted]
let data = try enc.encode(results)
FileHandle.standardOutput.write(data)
