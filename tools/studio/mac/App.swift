import SwiftUI
import Metal

@main
struct StudioApp: App {
    @StateObject private var model = Studio()
    init() { umask(0o077) }
    var body: some Scene {
        Window("iRoom Studio", id: "studio") {
            MainView(studio: model)
                .frame(minWidth: 850, minHeight: 610)
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
                    model.shutdown()
                }
        }
        .defaultSize(width: 1040, height: 720)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("打开扫描文件…") { model.choose() }.keyboardShortcut("o").disabled(model.busy)
            }
        }
    }
}

struct MainView: View {
    @ObservedObject var studio: Studio
    @State private var hovering = false
    @State private var confirmPublish = false
    @State private var confirmShare = false
    @State private var walk: ResultItem?
    @State private var showPicker = false

    var body: some View {
        NavigationSplitView {
            List(selection: $studio.tab) {
                Section("工作区") {
                    ForEach(SourceTab.allCases, id: \.self) { tab in
                        Label(tab.rawValue, systemImage: tab.icon).tag(tab)
                    }
                }
            }
            .disabled(studio.busy)
            .navigationSplitViewColumnWidth(min: 168, ideal: 192, max: 260)
            .safeAreaInset(edge: .bottom) { sidebarFooter }
        } detail: {
            VStack(spacing: 0) {
                if studio.tab == .history { history }
                else {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 22) {
                            if studio.tab == .local { localSource }
                            else { remoteSource }
                            Divider()
                            settings
                        }
                        .padding(28)
                        .disabled(studio.busy)
                    }
                    Divider()
                    taskBar
                }
            }
            .navigationTitle(studio.tab.rawValue)
            .toolbar {
                Button { NSWorkspace.shared.open(studio.runs) } label: {
                    Label("打开任务目录", systemImage: "folder.badge.gearshape")
                }
                .help("在访达中打开重建记录")
            }
        }
        .tint(Color(red: 0.02, green: 0.49, blue: 0.46))
        .onAppear {
            try? FileManager.default.createDirectory(at: studio.runs, withIntermediateDirectories: true)
            studio.refreshHistory()
            NSApp.activate(ignoringOtherApps: true)
            if CommandLine.arguments.count == 3, CommandLine.arguments[1] == "--smoke" {
                studio.pick(URL(fileURLWithPath: CommandLine.arguments[2]), demo: true)
                guard studio.archive != nil else { exit(1) }
                studio.reconstruct()
            }
        }
        .onChange(of: studio.busy) { _, busy in
            guard !busy, CommandLine.arguments.dropFirst().first == "--smoke" else { return }
            guard let item = studio.result else { exit(1) }
            walk = item
            DispatchQueue.main.asyncAfter(deadline: .now() + 20) { exit(2) }
        }
        .onOpenURL { studio.pick($0) }
        .onChange(of: studio.tab) { _, value in
            studio.reset()
            if value == .history { studio.refreshHistory() }
        }
        .alert("操作未完成", isPresented: Binding(get: { studio.failure != nil }, set: { if !$0 { studio.failure = nil } })) {
            Button("好") { studio.failure = nil }
        } message: { Text(studio.failure ?? "") }
        .confirmationDialog("允许局域网设备访问本机家庭？", isPresented: $confirmShare, titleVisibility: .visible) {
            Button("开启共享") { studio.toggleShare() }
        } message: { Text("持有码的设备可读写本机家庭。HTTP 传输未加密，请只在可信网络使用。") }
        .confirmationDialog("发布到 \(studio.publishTarget)？", isPresented: $confirmPublish, titleVisibility: .visible) {
            Button(studio.room?.splat == nil ? "确认发布" : "替换已有实景", role: .destructive) { studio.publish() }
        } message: { Text("将上传当前模型，回读校验并更新房间的实景关联。") }
        .sheet(item: $walk) { item in
            VStack(spacing: 0) {
                WalkView(model: item.model, exitWalk: { walk = nil }).id(item.id)
                HStack {
                    Text("拖动环视   ·   WASD 移动   ·   Q / E 升降   ·   R 复位").foregroundStyle(.secondary)
                    Spacer()
                    Button("退出漫游") { walk = nil }.keyboardShortcut(.cancelAction)
                }.padding(14)
            }.frame(minWidth: 720, idealWidth: 1040, minHeight: 480, idealHeight: 680)
        }
    }

    private var sidebarFooter: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let share = studio.sharing {
                Label("共享中", systemImage: "wifi").foregroundStyle(.green)
                Text((share.addresses ?? []).joined(separator: "\n")).font(.caption).textSelection(.enabled)
                Text(share.code ?? "").font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                Button("读取本机家庭") {
                    studio.disconnect()
                    studio.tab = .remote
                    studio.address = "http://127.0.0.1:8765"
                    studio.code = share.code ?? ""
                    studio.connect()
                }.disabled(studio.busy)
            }
            Button(studio.sharingStarted ? "关闭共享" : "开启局域网共享") {
                if studio.sharingStarted { studio.toggleShare() } else { confirmShare = true }
            }.disabled(studio.busy)
            Divider()
            Label(MTLCreateSystemDefaultDevice()?.name ?? "无 Metal 设备", systemImage: "cpu")
                .font(.caption).foregroundStyle(.secondary)
        }.padding(16)
    }

    private var localSource: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("选择房间扫描").font(.title2.bold())
            Text("从 iPhone 导出 .iroomscan 文件。重建结果保存在此 Mac。").foregroundStyle(.secondary)
            Button { studio.choose() } label: {
                VStack(spacing: 13) {
                    Image(systemName: studio.archive == nil ? "square.and.arrow.down" : "checkmark.circle.fill")
                        .font(.system(size: 36, weight: .light)).foregroundStyle(.tint)
                    Text(studio.archive?.lastPathComponent ?? "将扫描文件拖到这里")
                        .font(.headline).lineLimit(2).truncationMode(.middle)
                    Text(studio.archive == nil ? "或点按选择文件" : "点按更换文件").foregroundStyle(.secondary)
                }.frame(maxWidth: .infinity, minHeight: 185)
                .background(.tint.opacity(hovering ? 0.12 : 0.04), in: RoundedRectangle(cornerRadius: 16))
                .overlay(RoundedRectangle(cornerRadius: 16).stroke(.tint.opacity(0.5), style: StrokeStyle(lineWidth: 1, dash: [6, 4])))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .dropDestination(for: URL.self) { files, _ in
                guard files.count == 1, let file = files.first else { return false }
                studio.pick(file)
                return true
            } isTargeted: { hovering = $0 }
            HStack {
                Button("用示例试一试") {
                    if let demo = Bundle.main.url(forResource: "sample", withExtension: "iroomscan") {
                        studio.pick(demo, demo: true)
                    }
                }
                Text("合成客厅 · 100 步").font(.caption).foregroundStyle(.secondary)
                Spacer()
                Button("如何从 iPhone 导入？") { showPicker.toggle() }
                    .buttonStyle(.link)
                    .popover(isPresented: $showPicker) {
                        Text("在 iPhone 房间的「…」中选择「导出到电脑」。通过隔空投送保存到 Mac，或用数据线连接，在访达的「文件」中展开 iRoom 并拖出扫描文件。")
                            .frame(width: 275).padding()
                    }
            }
        }
    }

    private var remoteSource: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("连接电脑或 NAS").font(.title2.bold())
            TextField("服务地址，例如 http://主机名.local:8765", text: Binding(
                get: { studio.address }, set: { studio.disconnect(); studio.address = $0 }))
            HStack {
                SecureField("配对码", text: Binding(
                    get: { studio.code }, set: { studio.disconnect(); studio.code = $0 }))
                Button("连接并读取房间") { studio.connect() }
                    .disabled(studio.code.isEmpty || studio.address.isEmpty)
            }
            if !studio.rooms.isEmpty {
                Picker("房间", selection: $studio.roomID) {
                    ForEach(studio.rooms) { room in
                        Text(room.name + (room.splat == nil ? "" : " · 已有实景")).tag(room.id)
                    }
                }.onChange(of: studio.roomID) { _, _ in studio.reset() }
                Button("载入已有任务…") { studio.loadJob() }
            }
            Text("只在明确确认发布后更新房间。配对码仅保留在本次会话中。").font(.callout).foregroundStyle(.secondary)
        }.textFieldStyle(.roundedBorder).controlSize(.large)
    }

    private var settings: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("训练步数").font(.headline)
                Spacer()
                TextField("100 – 100000", value: $studio.steps, format: .number.grouping(.never))
                    .textFieldStyle(.roundedBorder).frame(width: 104).multilineTextAlignment(.trailing)
                Stepper("步数", value: $studio.steps, in: 100...100000, step: 100).labelsHidden()
            }
            Text("常规重建默认 1,500 步（约 3 分钟）。100 步适合快速检查能否导入和渲染。")
                .foregroundStyle(.secondary).font(.callout)
        }
    }

    private var taskBar: some View {
        VStack(alignment: .leading, spacing: 12) {
            if studio.busy {
                HStack {
                    Text(studio.stage)
                    Spacer()
                    Text(studio.started, style: .timer).monospacedDigit()
                }
                ProgressView(value: studio.progress).progressViewStyle(.linear)
            } else if !studio.stage.isEmpty {
                Text(studio.stage).font(.headline)
            }
            HStack {
                if let folder = studio.folder {
                    Button("在访达中显示") { NSWorkspace.shared.open(folder) }
                }
                if let result = studio.result, !studio.busy {
                    Button("进入漫游") { walk = result }
                }
                if studio.canPublish { Button("发布到房间…") { confirmPublish = true } }
                Spacer()
                if studio.action == "train" {
                    Button("取消重建") { studio.stop() }
                } else {
                    Button("开始重建") { studio.reconstruct() }
                        .buttonStyle(.borderedProminent).controlSize(.large)
                        .disabled(!studio.ready || studio.busy || !(100...100000).contains(studio.steps))
                }
            }
        }.padding(22).background(.bar)
    }

    private var history: some View {
        List(studio.history) { item in
            HStack(spacing: 14) {
                Image(systemName: "cube.transparent").font(.title).foregroundStyle(.tint)
                VStack(alignment: .leading, spacing: 6) {
                    Text(item.job.name ?? item.id.lastPathComponent).font(.headline)
                    Text("\(item.job.frames ?? 0) 帧 · \(item.job.steps ?? 0) 步 · \(item.job.count ?? 0) 个高斯点")
                        .foregroundStyle(.secondary)
                    Text(item.id.lastPathComponent).font(.caption).foregroundStyle(.tertiary)
                }
                Spacer()
                Button("显示文件") { NSWorkspace.shared.open(item.id) }
                Button("进入漫游") { walk = item }.buttonStyle(.borderedProminent)
            }.padding(.vertical, 10).buttonStyle(.bordered)
        }
        .overlay {
            if studio.history.isEmpty { ContentUnavailableView("还没有完成的重建", systemImage: "cube.transparent") }
        }
    }
}
