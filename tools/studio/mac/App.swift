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
                Button("载入已有任务…") { model.loadJob() }.disabled(model.busy || model.tab != .remote)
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
    @State private var pushItem: ResultItem?
    @State private var pushRoomID = ""
    @State private var renameTarget: RoomChoice?
    @State private var renameDraft = ""
    @State private var showManualServer = false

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
                        VStack(alignment: .leading, spacing: 20) {
                            if studio.tab == .local { localSource }
                            else { remoteSource }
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
            } else {
                studio.startSharingIfNeeded()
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
        .alert(
            "重命名房间",
            isPresented: Binding(get: { renameTarget != nil }, set: { if !$0 { renameTarget = nil } }),
            presenting: renameTarget
        ) { target in
            TextField("房间名称", text: $renameDraft)
            Button("取消", role: .cancel) { renameTarget = nil }
            Button("保存") {
                let draft = renameDraft
                renameTarget = nil
                studio.renameRoom(target, to: draft)
            }
        } message: { target in
            Text("修改「\(target.name)」的名称，并同步到已连接的设备。")
        }
        .confirmationDialog("允许局域网设备访问本机家庭？", isPresented: $confirmShare, titleVisibility: .visible) {
            Button("开启共享") { studio.toggleShare() }
        } message: { Text("持有码的设备可读写本机家庭。HTTP 传输未加密，请只在可信网络使用。") }
        .confirmationDialog("发布到 \(studio.publishTarget)？", isPresented: $confirmPublish, titleVisibility: .visible) {
            Button(studio.room?.splat == nil ? "确认发布" : "替换已有实景", role: .destructive) { studio.publish() }
        } message: { Text("将上传当前模型，回读校验并更新房间的实景关联。") }
        .sheet(item: $pushItem) { item in
            VStack(alignment: .leading, spacing: 16) {
                Text("推送实景到手机房间").font(.title3.bold())
                Text("模型：\(item.job.name ?? item.id.lastPathComponent)（\(item.job.count ?? 0) 个高斯点）")
                    .foregroundStyle(.secondary)
                if studio.publishableRooms.isEmpty {
                    Text("尚未收到手机同步的房间。请在同一局域网打开 iPhone 版 iRoom，点击顶部发现的本机卡片完成配对，房间会自动出现在这里。")
                        .foregroundStyle(.secondary)
                } else {
                    Picker("目标房间", selection: $pushRoomID) {
                        ForEach(studio.publishableRooms) { r in
                            Text(r.name + (r.splat == nil ? "" : " · 已有实景（将更新）")).tag(r.id)
                        }
                    }
                    .pickerStyle(.radioGroup)
                }
                HStack {
                    Spacer()
                    Button("取消") { pushItem = nil }
                    Button("确认推送") {
                        if let r = studio.publishableRooms.first(where: { $0.id == pushRoomID }) {
                            studio.publishLocalResult(item, to: r)
                        }
                        pushItem = nil
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(studio.publishableRooms.first(where: { $0.id == pushRoomID }) == nil || studio.busy)
                }
            }
            .padding(24)
            .frame(minWidth: 420)
        }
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
                Label("局域网已在线", systemImage: "dot.radiowaves.left.and.right").foregroundStyle(.green).font(.subheadline.weight(.semibold))
                Text("手机自动发现 · 配对码：").font(.caption).foregroundStyle(.secondary)
                Text(share.code ?? "").font(.system(.title3, design: .monospaced).bold()).textSelection(.enabled)
                if let firstAddr = share.addresses?.first {
                    Text(firstAddr).font(.caption2).foregroundStyle(.tertiary).textSelection(.enabled)
                }
                HStack(spacing: 8) {
                    Button("换新码") { studio.toggleShare(resetCode: true) }.controlSize(.small).disabled(studio.busy)
                    Button("关闭") { studio.toggleShare() }.controlSize(.small).disabled(studio.busy)
                }
            } else {
                Button("开启局域网共享") { confirmShare = true }.disabled(studio.busy)
            }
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
                Text("内置合成客厅示例").font(.caption).foregroundStyle(.secondary)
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
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                Text("局域网房间").font(.title2.bold())
                Spacer()
                Button { studio.refreshRooms() } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.borderless)
                .help("刷新房间")
            }
            if studio.isExternalPeer {
                HStack(spacing: 10) {
                    Image(systemName: "arrow.triangle.2.circlepath.circle.fill").foregroundStyle(.tint)
                    Text(studio.address).font(.subheadline).lineLimit(1).truncationMode(.middle)
                    Spacer()
                    Button("双向同步") { studio.syncPeer(reloadAfter: true) }
                        .controlSize(.small).disabled(studio.busy)
                    if studio.sharing != nil {
                        Button("切回本机") { studio.switchToLocalShare() }
                            .controlSize(.small).disabled(studio.busy)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 10)
                .background(.tint.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))
            }
            if studio.rooms.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Text("等待手机同步房间").font(.headline)
                    Text("在 iPhone 打开 iRoom 并配对左侧配对码，同步后房间会自动显示在这里。")
                        .font(.callout).foregroundStyle(.secondary)
                }
                .padding(16)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 12))
            } else {
                VStack(spacing: 8) {
                    ForEach(studio.rooms) { room in
                        let selected = studio.roomID == room.id
                        Button {
                            if studio.roomID != room.id {
                                studio.roomID = room.id
                                studio.reset()
                            }
                        } label: {
                            HStack(spacing: 10) {
                                Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                                    .foregroundStyle(selected ? AnyShapeStyle(.tint) : AnyShapeStyle(.tertiary))
                                Text(room.name)
                                    .font(.body.weight(selected ? .semibold : .regular))
                                    .foregroundStyle(.primary)
                                Spacer()
                                Text(room.splat == nil ? "待重建" : "已有实景")
                                    .font(.caption.weight(.medium))
                                    .foregroundStyle(room.splat == nil ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 3)
                                    .background(
                                        (room.splat == nil ? Color.accentColor.opacity(0.12) : Color.secondary.opacity(0.12)),
                                        in: Capsule()
                                    )
                                Button {
                                    renameDraft = room.name
                                    renameTarget = room
                                } label: {
                                    Image(systemName: "pencil")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                                .buttonStyle(.borderless)
                                .help("重命名房间")
                            }
                            .padding(.horizontal, 14)
                            .padding(.vertical, 11)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(
                                selected ? Color.accentColor.opacity(0.09) : Color.primary.opacity(0.03),
                                in: RoundedRectangle(cornerRadius: 10)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 10)
                                    .stroke(selected ? Color.accentColor.opacity(0.45) : Color.clear, lineWidth: 1)
                            )
                        }
                        .buttonStyle(.plain)
                        .contextMenu {
                            Button("重命名…") {
                                renameDraft = room.name
                                renameTarget = room
                            }
                        }
                    }
                }
                Toggle("完成后自动推送回手机", isOn: $studio.autoPublish)
                    .font(.callout)
            }
            DisclosureGroup("连接其他电脑或 NAS", isExpanded: $showManualServer) {
                VStack(alignment: .leading, spacing: 10) {
                    TextField("地址，例如 http://192.168.1.10:8765", text: Binding(
                        get: { studio.address }, set: { studio.disconnect(); studio.address = $0 }))
                    HStack {
                        SecureField("配对码", text: Binding(
                            get: { studio.code }, set: { studio.disconnect(); studio.code = $0 }))
                        Button("连接并同步") { studio.syncPeer(reloadAfter: true) }
                            .disabled(studio.code.isEmpty || studio.address.isEmpty)
                    }
                }.padding(.top, 8)
            }
            .font(.callout)
            .foregroundStyle(.secondary)
        }.textFieldStyle(.roundedBorder).controlSize(.large)
    }

    private var taskBar: some View {
        VStack(alignment: .leading, spacing: 12) {
            if studio.busy {
                HStack(spacing: 10) {
                    Text(studio.stage)
                    Spacer()
                    if let p = studio.progress {
                        Text("\(Int((p * 100).rounded()))%")
                            .foregroundStyle(.secondary)
                            .monospacedDigit()
                    }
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
                    if !studio.canPublish {
                        Button("推送到手机…") { openPushPicker(for: result) }
                    }
                }
                if studio.canPublish { Button("发布到房间…") { confirmPublish = true } }
                Spacer()
                if studio.action == "train" {
                    Button("取消重建") { studio.stop() }
                } else {
                    Button("开始重建") { studio.reconstruct() }
                        .buttonStyle(.borderedProminent).controlSize(.large)
                        .disabled(!studio.ready || studio.busy)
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
                    Text("\(item.job.frames ?? 0) 帧 · \(item.job.count ?? 0) 个面片")
                        .foregroundStyle(.secondary)
                    Text(item.id.lastPathComponent).font(.caption).foregroundStyle(.tertiary)
                }
                Spacer()
                Button("显示文件") { NSWorkspace.shared.open(item.id) }
                Button("推送到手机…") { openPushPicker(for: item) }.disabled(studio.busy)
                Button("进入漫游") { walk = item }.buttonStyle(.borderedProminent)
            }.padding(.vertical, 10).buttonStyle(.bordered)
        }
        .overlay {
            if studio.history.isEmpty { ContentUnavailableView("还没有完成的重建", systemImage: "cube.transparent") }
        }
    }

    private func openPushPicker(for item: ResultItem) {
        let modelName = item.job.name ?? ""
        if let matched = studio.publishableRooms.first(where: { !($0.name.isEmpty) && modelName.contains($0.name) }) {
            pushRoomID = matched.id
        } else {
            pushRoomID = studio.publishableRooms.first?.id ?? ""
        }
        pushItem = item
    }
}
