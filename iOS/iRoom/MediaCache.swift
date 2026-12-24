import Foundation
import CryptoKit

enum MediaCache {
    static let root = URL.applicationSupportDirectory.appendingPathComponent("iRoom", isDirectory: true)

    static func fingerprint(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    static func digest(_ url: URL) throws -> String {
        let input = try FileHandle(forReadingFrom: url)
        defer { try? input.close() }
        var hash = SHA256()
        while let chunk = try input.read(upToCount: 1024 * 1024), !chunk.isEmpty {
            hash.update(data: chunk)
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    static func file(_ folder: URL, id: String, ext: String) -> URL {
        folder.appendingPathComponent(fingerprint(Data(id.utf8))).appendingPathExtension(ext)
    }

    static func verified(_ file: URL) -> Bool {
        guard let expected = try? String(contentsOf: file.appendingPathExtension("sha256"), encoding: .utf8),
              let actual = try? digest(file) else { return false }
        return actual == expected
    }

    static func clearDownloads(in folder: URL) throws {
        let fm = FileManager.default
        let files = try fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
        // Local originals live in a separate captures folder. Never delete
        // snapshots, the upload queue, or unrecognized files.
        for file in files {
            let pattern = #"^[0-9a-f]{64}\.(splat|usdz|png|jpg)(\.sha256|\.part(\.etag)?)?$"#
            if file.lastPathComponent.range(of: pattern, options: .regularExpression) != nil {
                try fm.removeItem(at: file)
            }
        }
    }

    static func install(_ source: URL, at file: URL, digest: String) throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: file.path) {
            _ = try fm.replaceItemAt(file, withItemAt: source)
        } else {
            try fm.moveItem(at: source, to: file)
        }
        try digest.write(to: file.appendingPathExtension("sha256"), atomically: true, encoding: .utf8)
    }
}

// A private serial URLSession delegate queue owns the file handle and transfer state.
final class MediaTransfer: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    enum Retry: LocalizedError {
        case fullDownload
        var errorDescription: String? { "重新下载后仍未通过校验，请检查服务器文件" }
    }
    private let file: URL
    private var part: URL { file.appendingPathExtension("part") }
    private var tagFile: URL { part.appendingPathExtension("etag") }
    private let progress: @Sendable (Int64, Int64, Bool) -> Void
    private var completion: CheckedContinuation<URL, Error>?
    private var stream: FileHandle?
    private var offset: Int64 = 0
    private var total: Int64 = 0
    private var expected: String?
    private var failure: Error?
    private var lastUpdate = Date.distantPast

    init(file: URL, progress: @escaping @Sendable (Int64, Int64, Bool) -> Void) {
        self.file = file
        self.progress = progress
    }

    func start(_ original: URLRequest) async throws -> URL {
        let fm = FileManager.default
        try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        var request = original
        request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        if let tag = try? String(contentsOf: tagFile, encoding: .utf8),
           let size = try? part.resourceValues(forKeys: [.fileSizeKey]).fileSize, size > 0 {
            offset = Int64(size)
            request.setValue("bytes=\(size)-", forHTTPHeaderField: "Range")
            request.setValue(tag, forHTTPHeaderField: "If-Range")
        }
        let config = URLSessionConfiguration.ephemeral
        config.urlCache = nil
        let session = URLSession(configuration: config, delegate: self, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        return try await withTaskCancellationHandler {
            try Task.checkCancellation()
            return try await withCheckedThrowingContinuation { continuation in
                completion = continuation
                session.dataTask(with: request).resume()
            }
        } onCancel: {
            session.invalidateAndCancel()
        }
    }

    private func discardPartial() {
        try? FileManager.default.removeItem(at: part)
        try? FileManager.default.removeItem(at: tagFile)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        do {
            guard let http = response as? HTTPURLResponse else { throw URLError(.badServerResponse) }
            if http.statusCode == 416 {
                // The previous process may have received the last byte before installing.
                if offset > 0, let hash = http.value(forHTTPHeaderField: "X-Content-SHA256"),
                   http.value(forHTTPHeaderField: "Content-Range") == "bytes */\(offset)",
                   http.value(forHTTPHeaderField: "ETag") == "\"\(hash)\"",
                   (try? String(contentsOf: tagFile, encoding: .utf8)) == "\"\(hash)\"",
                   try MediaCache.digest(part) == hash {
                    try MediaCache.install(part, at: file, digest: hash)
                    try? FileManager.default.removeItem(at: tagFile)
                    completion?.resume(returning: file)
                    completion = nil
                    completionHandler(.cancel)
                    return
                }
                discardPartial()
                throw Retry.fullDownload
            }
            guard [200, 206].contains(http.statusCode), response.expectedContentLength > 0 else {
                throw Notice("附件下载失败（HTTP \(http.statusCode)），请刷新重试")
            }
            expected = http.value(forHTTPHeaderField: "X-Content-SHA256")
            let tag = http.value(forHTTPHeaderField: "ETag")
            if http.statusCode == 206 {
                guard response.expectedContentLength <= Int64.max - offset else { throw URLError(.badServerResponse) }
                total = offset + response.expectedContentLength
                guard offset > 0, let expected, tag == "\"\(expected)\"",
                      tag == (try? String(contentsOf: tagFile, encoding: .utf8)),
                      http.value(forHTTPHeaderField: "Content-Range") == "bytes \(offset)-\(total-1)/\(total)" else {
                    discardPartial()
                    throw Retry.fullDownload
                }
            } else {
                // Older servers and changed validators return a full response.
                discardPartial()
                offset = 0
                total = response.expectedContentLength
                try Data().write(to: part)
                if let tag, let expected, tag == "\"\(expected)\"" {
                    try tag.write(to: tagFile, atomically: true, encoding: .utf8)
                }
            }
            stream = try FileHandle(forWritingTo: part)
            try stream?.seek(toOffset: UInt64(offset))
            progress(offset, total, expected != nil)
            completionHandler(.allow)
        } catch {
            failure = error
            completionHandler(.cancel)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        do {
            guard Int64(data.count) <= total - offset else { throw URLError(.badServerResponse) }
            try stream?.write(contentsOf: data)
            offset += Int64(data.count)
            if Date().timeIntervalSince(lastUpdate) > 0.15 || offset == total {
                lastUpdate = Date()
                progress(offset, total, expected != nil)
            }
        } catch {
            failure = error
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard completion != nil else { return }
        defer { completion = nil }
        do {
            try stream?.close()
            if let problem = failure ?? error { throw problem }
            guard offset == total, total > 0 else { throw URLError(.networkConnectionLost) }
            let hash = try MediaCache.digest(part)
            guard expected == nil || hash == expected else {
                discardPartial()
                throw Retry.fullDownload
            }
            try MediaCache.install(part, at: file, digest: hash)
            try? FileManager.default.removeItem(at: tagFile)
            completion?.resume(returning: file)
        } catch { completion?.resume(throwing: error) }
    }
}
