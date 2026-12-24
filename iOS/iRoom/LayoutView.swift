import SwiftUI
import UniformTypeIdentifiers

private struct LayoutDocument: FileDocument {
    static let readableContentTypes = [UTType.json]
    var data: Data
    init(room: Room, edits: [String: Pose]) throws {
        var draft = room
        for i in draft.furniture.indices {
            if let pose = edits[draft.furniture[i].id] { draft.furniture[i].pose = pose }
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        data = try encoder.encode(draft)
    }
    init(configuration: ReadConfiguration) throws { data = configuration.file.regularFileContents ?? Data() }
    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper { FileWrapper(regularFileWithContents: data) }
}

struct LayoutView: View {
    @EnvironmentObject private var house: Household
    @Environment(\.dismiss) private var dismiss
    let room: Room
    let home: HomeState
    @State private var goal = "腾出活动空间"
    @State private var selected: String?
    @State private var edits: [String: Pose] = [:]
    @State private var preview: Layout?
    @State private var before = false
    @State private var editing = false
    @State private var consent = false
    @State private var error: String?
    @State private var busy = false
    @State private var document: LayoutDocument?
    @State private var exporting = false

    private var plans: [Layout] { home.layouts.filter { $0.roomId == room.id && !$0.archived } }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    RoomScene(rooms: [room], selected: $selected, edits: before ? .constant([:]) : $edits,
                              editing: editing && !before, models: house.models)
                        .frame(height: 320).clipShape(RoundedRectangle(cornerRadius: 18))
                    if editing || preview != nil {
                        Picker("对比", selection: $before) {
                            Text("当前布局").tag(true)
                            Text("方案预览").tag(false)
                        }.pickerStyle(.segmented)
                    }
                    if editing {
                        Button("保存为新方案") {
                            Task {
                                do {
                                    let poses = try edits.jsonObject()
                                    await submit("layout", ["roomId": room.id, "title": "手调方案", "poses": poses])
                                } catch { self.error = error.localizedDescription }
                            }
                        }.buttonStyle(.borderedProminent).disabled(edits.isEmpty)
                        Button("放弃修改") { reset() }
                    } else {
                        if let preview {
                            Text(preview.title).font(.headline)
                            HStack {
                                Button("应用方案") {
                                    Task { await submit("apply", ["layoutId": preview.id]) }
                                }.buttonStyle(.borderedProminent).disabled(before)
                                Button("归档") {
                                    Task { await submit("archive", ["layoutId": preview.id]) }
                                }.buttonStyle(.bordered)
                                Button("退出预览") { reset() }
                            }
                        }
                        Button("拖拽与旋转微调", systemImage: "move.3d") { editing = true; before = false }
                        Divider()
                        if !house.canManage {
                            Text("手调方案保存在本机。已同步房间需联网后应用，自动建议需要连接服务。")
                                .font(.footnote).foregroundStyle(.secondary)
                        }
                        Text("布局建议").font(.headline)
                        TextField("例如：书桌靠窗", text: $goal).textFieldStyle(.roundedBorder)
                        HStack {
                            Button("生成建议") { suggest(false) }.buttonStyle(.borderedProminent)
                            if home.ai { Button("让 AI 排序") { consent = true } }
                        }
                        .disabled(!house.canManage)
                        ForEach(plans) { plan in
                            Button {
                                preview = plan
                                edits = plan.poses
                                selected = plan.poses.keys.first
                                before = false
                            } label: {
                                Label(plan.title, systemImage: preview?.id == plan.id ? "checkmark.circle.fill" : "square.stack")
                            }
                        }
                    }
                    if busy { ProgressView() }
                }.padding()
            }
            .navigationTitle("\(room.name) · 布局")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("关闭") { dismiss() } }
                ToolbarItem(placement: .primaryAction) {
                    Button("导出 JSON") {
                        do {
                            document = try LayoutDocument(room: room, edits: before ? [:] : edits)
                            exporting = true
                        } catch { self.error = error.localizedDescription }
                    }
                }
            }
            .fileExporter(isPresented: $exporting, document: document, contentType: .json,
                          defaultFilename: room.name + "-布局") { result in
                if case let .failure(failure) = result { error = failure.localizedDescription }
            }
            .disabled(busy)
            .interactiveDismissDisabled(busy)
            .confirmationDialog("允许本次向 \(home.provider ?? "") 发送布局目标、候选方案标题、家具类别和位姿？",
                                isPresented: $consent, titleVisibility: .visible) {
                Button("生成并请求 AI 排序") { suggest(true) }
            }
            .notice($error)
        }
    }

    private func reset() {
        before = false
        editing = false
        edits = [:]
        preview = nil
    }

    private func suggest(_ allowAI: Bool) {
        Task { await submit("suggest", ["roomId": room.id, "goal": goal, "consent": allowAI]) }
    }

    private func submit(_ action: String, _ fields: [String: Any]) async {
        guard !busy else { return }
        busy = true
        defer { busy = false }
        do {
            try await house.update(action, fields, revision: home.revision)
            reset()
            if action == "layout" || action == "suggest",
               let plan = house.state?.layouts.first(where: { $0.roomId == room.id && !$0.archived }) {
                preview = plan
                edits = plan.poses
                selected = plan.poses.keys.first
            }
        } catch { self.error = error.localizedDescription }
    }
}

struct StitchView: View {
    @EnvironmentObject private var house: Household
    @Environment(\.dismiss) private var dismiss
    let home: HomeState
    let completed: (String) -> Void
    @State private var base = ""
    @State private var other = ""
    @State private var consent = false
    @State private var busy = false
    @State private var error: String?

    var body: some View {
        NavigationStack {
            Form {
                Section("选择有共同门洞的两个房间") {
                    Picker("基准房间", selection: $base) {
                        Text("请选择").tag("")
                        ForEach(home.rooms) { Text($0.name).tag($0.id) }
                    }.onChange(of: base) { other = "" }
                    Picker("待拼合房间", selection: $other) {
                        Text("请选择").tag("")
                        ForEach(home.rooms.filter { $0.group != home.rooms.first(where: { $0.id == base })?.group }) {
                            Text($0.name).tag($0.id)
                        }
                    }
                }
                if let provider = home.provider {
                    Text("发送门洞匹配所需的结构摘要给 \(provider)，不包含照片。通过校验后将移动待拼合房间所在的整组，并归档该组已有方案。")
                    Button(busy ? "匹配中…" : "AI 自动拼合") { consent = true }
                        .disabled(busy || base.isEmpty || other.isEmpty)
                } else {
                    Text("家庭服务未配置 AI。可使用连续扫描在 iPhone 上直接合并多个房间。")
                }
            }
            .navigationTitle("拼合房间")
            .disabled(busy)
            .toolbar { Button("关闭") { dismiss() }.disabled(busy) }
            .interactiveDismissDisabled(busy)
            .confirmationDialog("同意本次发送摘要并自动拼合？", isPresented: $consent, titleVisibility: .visible) {
                Button("同意并拼合") {
                    busy = true
                    Task {
                        defer { busy = false }
                        do {
                            try await house.update("stitch", ["baseId": base, "otherId": other, "consent": true],
                                                   revision: home.revision)
                            completed(base)
                            dismiss()
                        } catch { self.error = error.localizedDescription }
                    }
                }
            }
            .notice($error)
        }
    }
}
