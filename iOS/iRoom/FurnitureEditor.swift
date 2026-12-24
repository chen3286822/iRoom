import AVFoundation
import PhotosUI
import SwiftUI

private struct Camera: UIViewControllerRepresentable {
    var captured: (UIImage) -> Void
    @Environment(\.dismiss) var dismiss

    func makeCoordinator() -> Coordinator { Coordinator(parent: self) }
    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = .camera
        picker.delegate = context.coordinator
        return picker
    }
    func updateUIViewController(_ controller: UIImagePickerController, context: Context) {}

    final class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        let parent: Camera
        init(parent: Camera) { self.parent = parent }
        func imagePickerController(_ picker: UIImagePickerController,
                                   didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
            if let image = info[.originalImage] as? UIImage { parent.captured(image) }
            parent.dismiss()
        }
        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) { parent.dismiss() }
    }
}

private struct WordsField: View {
    let label: String
    @Binding var words: [String]

    init(_ label: String, _ words: Binding<[String]>) {
        self.label = label
        _words = words
    }

    var body: some View {
        TextField(label, text: Binding(get: { words.joined(separator: "，") }, set: {
            words = $0.components(separatedBy: CharacterSet(charactersIn: "，,"))
        }))
    }
}

private extension Array where Element == String {
    var cleaned: [String] {
        map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
    }
}

private struct RecognitionTarget: Identifiable {
    var id: String
    var container: String?
}

struct FurnitureEditor: View {
    @EnvironmentObject private var house: Household
    @Environment(\.dismiss) private var dismiss
    @State private var room: Room
    @State private var target: RecognitionTarget?
    @State private var reconstruct = false
    @State private var modelFile: URL?
    @State private var error: String?
    @State private var saving = false
    private let index: Int
    private let revision: Int

    init(room: Room, id: String, revision: Int) {
        _room = State(initialValue: room)
        index = room.furniture.firstIndex { $0.id == id }!
        self.revision = revision
    }

    private var furniture: Binding<Furniture> { $room.furniture[index] }

    var body: some View {
        NavigationStack {
            Form {
                Section("家具标签") {
                    TextField("名称", text: furniture.name)
                    WordsField("别名，用逗号分隔", furniture.aliases)
                    WordsField("属性，如胡桃木、棕色", furniture.attributes)
                    Toggle("允许移动", isOn: furniture.movable)
                    Button("补拍识别标签", systemImage: "camera") {
                        target = RecognitionTarget(id: furniture.wrappedValue.id)
                    }.disabled(!house.online)
                    if !house.online { Text("拍照识别需要连接 Mac 或 NAS，仍可手动编辑。").font(.caption) }
                }
                Section("实物外形") {
                    if modelFile != nil { Text("重建成功，保存到本机后可同步") }
                    else if furniture.wrappedValue.model != nil { Text("已关联实拍模型") }
                    Button("绕拍并重建 USDZ", systemImage: "viewfinder.circle") { reconstruct = true }
                }
                ForEach(furniture.containers) { $container in
                    Section {
                        TextField("抽屉或隔层名称", text: $container.name)
                        ForEach($container.items) { $item in
                            VStack(alignment: .leading) {
                                TextField("物品名", text: $item.name)
                                WordsField("别名，用逗号分隔", $item.aliases).font(.subheadline)
                                if let time = item.confirmedAt {
                                    Text("上次确认 \(time)").font(.caption2).foregroundStyle(.secondary)
                                }
                            }
                        }.onDelete { container.items.remove(atOffsets: $0) }
                        Button("手动添加物品", systemImage: "plus") { container.items.append(Item(name: "")) }
                        Button("拍照录入柜内物品", systemImage: "camera") {
                            target = RecognitionTarget(id: container.id, container: container.id)
                        }.disabled(!house.online)
                        if container.items.isEmpty {
                            Button("移除空隔层", role: .destructive) {
                                let id = container.id
                                room.furniture[index].containers.removeAll { $0.id == id }
                            }
                        }
                    } header: { Text("柜内库存 · \(container.items.count) 件") }
                }
                Button("添加抽屉或隔层", systemImage: "plus.rectangle") {
                    room.furniture[index].containers.append(Compartment(name: "第 \(room.furniture[index].containers.count + 1) 层"))
                }
            }
            .navigationTitle("管理家具")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("取消") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) { Button(saving ? "保存中…" : "保存") { save() } }
            }
            .disabled(saving)
            .interactiveDismissDisabled(saving)
            .sheet(item: $target) { selection in
                PhotoReview(furniture: selection.container == nil) { candidates, photo in
                    if let cid = selection.container {
                        guard let i = room.furniture[index].containers.firstIndex(where: { $0.id == cid }) else { return }
                        room.furniture[index].containers[i].items += candidates.map {
                            Item(name: $0.name, aliases: $0.aliases, confidence: $0.confidence, photo: photo)
                        }
                    } else if let c = candidates.first {
                        room.furniture[index].name = c.name
                        room.furniture[index].aliases = c.aliases
                        room.furniture[index].attributes = c.attributes
                        room.furniture[index].photo = photo
                    }
                }
            }
            .fullScreenCover(isPresented: $reconstruct) {
                ReconstructionView { url in modelFile = url }
            }
            .notice($error)
        }
    }

    private func save() {
        guard !saving else { return }
        saving = true
        Task {
            defer { saving = false }
            do {
                var draft = room
                var item = draft.furniture[index]
                func checkedName(_ value: String) throws -> String {
                    let name = value.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard (1...120).contains(name.unicodeScalars.count) else {
                        throw Notice("家具、隔层和物品名称请填写 1 至 120 个字符")
                    }
                    return name
                }
                item.name = try checkedName(item.name)
                item.aliases = item.aliases.cleaned
                item.attributes = item.attributes.cleaned
                for c in item.containers.indices {
                    item.containers[c].name = try checkedName(item.containers[c].name)
                    for i in item.containers[c].items.indices {
                        item.containers[c].items[i].name = try checkedName(item.containers[c].items[i].name)
                        let aliases = item.containers[c].items[i].aliases.cleaned
                        item.containers[c].items[i].aliases = aliases
                    }
                }
                if let modelFile { item.model = try await house.saveLocal(modelFile, ext: "usdz") }
                draft.furniture[index] = item
                try await house.update("room", ["room": draft.jsonObject()], revision: revision)
                if let modelFile { try? FileManager.default.removeItem(at: modelFile) }
                dismiss()
            } catch { self.error = error.localizedDescription }
        }
    }
}

private struct PhotoReview: View {
    @EnvironmentObject private var house: Household
    @Environment(\.dismiss) private var dismiss
    @State private var photo: UIImage?
    @State private var selection: PhotosPickerItem?
    @State private var camera = false
    @State private var consent = false
    @State private var busy = false
    @State private var error: String?
    @State private var media: String?
    @State private var candidates: [Candidate] = []
    let furniture: Bool
    let confirm: ([Candidate], String) -> Void

    var body: some View {
        NavigationStack {
            Form {
                if let provider = house.state?.provider {
                    Section {
                        if let photo {
                            Image(uiImage: photo).resizable().scaledToFit().frame(maxHeight: 240)
                        }
                        if UIImagePickerController.isSourceTypeAvailable(.camera) {
                            Button("拍照") {
                                Task {
                                    if await AVCaptureDevice.requestAccess(for: .video) { camera = true }
                                    else { error = "请在设置中允许相机访问" }
                                }
                            }
                        }
                        PhotosPicker("选择一张照片", selection: $selection, matching: .images)
                        Button("发送并识别") { consent = true }.disabled(photo == nil)
                    } footer: { Text("只发送当前选中的一张照片给 \(provider)。请避开人脸和证件号码。") }
                } else {
                    Text("Mac 未配置 AI，暂不能识别照片。可返回手动填写标签或物品。")
                }
                if busy { ProgressView("识别中…") }
                if !candidates.isEmpty {
                    Section("勾选并修改名称，保存家具后生效") {
                        ForEach($candidates) { $c in
                            Toggle(isOn: $c.checked) {
                                TextField("名称", text: $c.name)
                                Text("\(Int(c.confidence * 100))% · \(c.attributes.joined(separator: "、"))")
                                    .font(.caption)
                            }
                        }
                        Button("确认所选") {
                            if let media { confirm(candidates.filter(\.checked), media); dismiss() }
                        }.disabled(!candidates.contains(where: \.checked))
                    }
                }
            }
            .disabled(busy)
            .navigationTitle(furniture ? "家具识别" : "柜内识别")
            .toolbar { Button("关闭") { dismiss() }.disabled(busy) }
            .interactiveDismissDisabled(busy)
            .fullScreenCover(isPresented: $camera) { Camera { setPhoto($0) }.ignoresSafeArea() }
            .task(id: selection) {
                guard let selection else { return }
                if let data = try? await selection.loadTransferable(type: Data.self), let image = UIImage(data: data) {
                    if !Task.isCancelled { setPhoto(image) }
                } else { error = "照片加载失败" }
            }
            .confirmationDialog("将这张照片存入 Mac 并发送给 \(house.state?.provider ?? "") 识别？",
                                isPresented: $consent, titleVisibility: .visible) {
                Button("仅同意本次发送") { identify() }
            }
            .notice($error)
        }
    }

    private func setPhoto(_ image: UIImage) {
        let ratio = min(1, 1600 / max(image.size.width, image.size.height))
        let size = CGSize(width: image.size.width * ratio, height: image.size.height * ratio)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        photo = UIGraphicsImageRenderer(size: size, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: size))
        }
        candidates = []
        media = nil
    }

    private func identify() {
        guard let service = house.service, let jpeg = photo?.jpegData(compressionQuality: 0.86) else { return }
        busy = true
        candidates = []
        Task {
            let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".jpg")
            defer { busy = false; try? FileManager.default.removeItem(at: file) }
            do {
                try jpeg.write(to: file)
                let id = try await service.upload(file, ext: "jpg")
                media = id
                candidates = try await service.recognize(photo: id, furniture: furniture)
                if candidates.isEmpty { error = "没有可确认的候选，请补拍或手动录入" }
            } catch { self.error = error.localizedDescription }
        }
    }
}
