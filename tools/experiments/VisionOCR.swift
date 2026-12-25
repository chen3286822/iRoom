import AppKit
import Foundation
import Vision

// Non-generative visual OCR via Apple Vision (usesLanguageCorrection = false).
// Usage: vision_ocr <image1.png> [image2.png ...]
// Outputs JSON array of {"path": ..., "lines": [{"text": ..., "confidence": ..., "box": [x,y,w,h]}]}

struct OCRLine: Encodable {
    let text: String
    let confidence: Float
    let box: [Double]
}

struct OCRResult: Encodable {
    let path: String
    let lines: [OCRLine]
}

var results: [OCRResult] = []
for path in CommandLine.arguments.dropFirst() {
    guard let img = NSImage(contentsOfFile: path),
          let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        results.append(OCRResult(path: path, lines: []))
        continue
    }
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.recognitionLanguages = ["zh-Hans", "en-US"]
    req.usesLanguageCorrection = false
    let handler = VNImageRequestHandler(cgImage: cg, options: [:])
    try handler.perform([req])
    var lines: [OCRLine] = []
    for obs in req.results ?? [] {
        if let top = obs.topCandidates(1).first {
            let b = obs.boundingBox
            lines.append(OCRLine(text: top.string, confidence: top.confidence, box: [b.minX, b.minY, b.width, b.height]))
        }
    }
    results.append(OCRResult(path: path, lines: lines))
}

let enc = JSONEncoder()
enc.outputFormatting = [.prettyPrinted]
let data = try enc.encode(results)
FileHandle.standardOutput.write(data)
