import AVFoundation
import Speech
import SwiftUI

@MainActor
private final class Dictation: ObservableObject {
    @Published var listening = false
    @Published var message: String?
    private let engine = AVAudioEngine()
    private let recognizer = SFSpeechRecognizer(locale: Locale(identifier: "zh-CN"))
    private var task: SFSpeechRecognitionTask?
    private var audio: SFSpeechAudioBufferRecognitionRequest?
    private var attached = false
    private var generation = UUID()

    func start(onText: @escaping (String, Bool) -> Void) async {
        stop()
        let token = generation
        let granted = await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0 == .authorized) }
        }
        guard granted, await AVAudioApplication.requestRecordPermission() else {
            message = "请在系统设置中打开语音识别与麦克风权限"
            return
        }
        guard generation == token, !Task.isCancelled else { return }
        guard let recognizer, recognizer.isAvailable, recognizer.supportsOnDeviceRecognition else {
            message = "本机离线中文语音识别不可用，请使用文字查询"
            return
        }
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.record, mode: .measurement)
            try session.setActive(true)
            let input = engine.inputNode
            let format = input.outputFormat(forBus: 0)
            guard format.sampleRate > 0, format.channelCount > 0 else { throw Notice("麦克风不可用") }
            let req = SFSpeechAudioBufferRecognitionRequest()
            req.requiresOnDeviceRecognition = true
            req.shouldReportPartialResults = true
            audio = req
            input.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in req.append(buffer) }
            attached = true
            try engine.start()
            listening = true
            task = recognizer.recognitionTask(with: req) { [weak self] result, error in
                Task { @MainActor in
                    guard let self, self.generation == token else { return }
                    if let result { onText(result.bestTranscription.formattedString, result.isFinal) }
                    if error != nil || result?.isFinal == true {
                        self.stop()
                        if let error { self.message = error.localizedDescription }
                    }
                }
            }
        } catch {
            stop()
            message = error.localizedDescription
        }
    }

    func stop() {
        generation = UUID()
        if attached {
            engine.stop()
            engine.inputNode.removeTap(onBus: 0)
            attached = false
        }
        audio?.endAudio()
        audio = nil
        task?.cancel()
        task = nil
        listening = false
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }
}

struct SearchView: View {
    @EnvironmentObject private var house: Household
    @Environment(\.dismiss) private var dismiss
    @StateObject private var speech = Dictation()
    @State private var query = ""
    @State private var hits: [Hit]?
    @State private var busy = false
    var useExample: Bool = false
    let locate: (Hit) -> Void

    var body: some View {
        NavigationStack {
            List {
                HStack {
                    TextField("护照放在哪儿？", text: $query)
                        .submitLabel(.search).onSubmit { search() }
                    Button {
                        if speech.listening { speech.stop(); search() }
                        else {
                            query = ""
                            Task {
                                await speech.start { text, final in
                                    query = text
                                    if final { search() }
                                }
                            }
                        }
                    } label: {
                        Image(systemName: speech.listening ? "stop.circle.fill" : "mic.fill")
                            .accessibilityLabel(speech.listening ? "结束并查找" : "语音寻物")
                    }.buttonStyle(.borderless)
                }
                Button(busy ? "查询中…" : "查找") { speech.stop(); search() }
                    .disabled(busy || query.isEmpty)
                if let hits {
                    if hits.isEmpty { Text("没找到。试试别名、颜色或更具体的物品名？") }
                    ForEach(hits) { hit in
                        Button {
                            locate(hit)
                            dismiss()
                        } label: { Label(hit.path, systemImage: "scope") }
                    }
                }
            }
            .navigationTitle(useExample ? "在示例家庭找" : "在家里找")
            .toolbar { Button("关闭") { dismiss() } }
            .notice($speech.message)
            .onDisappear { speech.stop() }
        }
    }

    private func search() {
        guard !busy, !query.isEmpty, let service = house.service else { return }
        busy = true
        Task {
            defer { busy = false }
            do {
                if !useExample { try await house.refresh() }
                hits = try await service.search(query, example: useExample)
            } catch { speech.message = error.localizedDescription }
        }
    }
}
