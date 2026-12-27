import SwiftUI

@main
struct IRoomApp: App {
    @StateObject private var house = Household()
    @StateObject private var discovery = StudioDiscovery()

    var body: some Scene {
        WindowGroup {
            Group {
                #if DEBUG && !os(macOS)
                if let benchDir = ProcessInfo.processInfo.environment["IROOM_BENCH_DIR"], !benchDir.isEmpty {
                    DeviceIRGSBenchView(dirName: benchDir)
                } else if let home = house.state {
                    HomeView(home: home)
                } else if house.isTest {
                    PairView()
                } else {
                    VStack {
                        Text(house.status)
                        Button("重试读取") { house.restore() }
                    }.padding()
                }
                #else
                if let home = house.state {
                    HomeView(home: home)
                } else if house.isTest {
                    PairView()
                } else {
                    VStack {
                        Text(house.status)
                        Button("重试读取") { house.restore() }
                    }.padding()
                }
                #endif
            }
            .environmentObject(house)
            .environmentObject(discovery)
            .tint(Color(red: 0.05, green: 0.48, blue: 0.43))
        }
    }
}

struct PairView: View {
    var suggestedAddress: String? = nil
    @EnvironmentObject private var house: Household
    @EnvironmentObject private var discovery: StudioDiscovery
    @Environment(\.dismiss) private var dismiss
    @State private var address = "http://"
    @State private var code = ""
    @State private var error = ""
    @State private var busy = false

    private func knownNode(for studio: DiscoveredStudio) -> PairedNode? {
        if let nid = studio.nodeId, let match = house.pairedNodes.first(where: { $0.id == nid }) {
            return match
        }
        return house.pairedNodes.first(where: { $0.address == studio.address })
    }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Image(systemName: "house.and.flag.fill")
                        .font(.system(size: 42)).foregroundStyle(.tint)
                    Text("连接你的家").font(.title.bold())
                    Text("支持同时记住多台 Mac / Windows Studio 及可选 NAS。所有设备共享同一个家庭，离线后再连接自动双向同步，切换设备不会丢失房间或忘记配对码。")
                        .foregroundStyle(.secondary)
                }.listRowBackground(Color.clear).listRowSeparator(.hidden)

                if !house.pairedNodes.isEmpty {
                    Section("已记住的设备（一键切换，无需重输配对码）") {
                        ForEach(house.pairedNodes) { node in
                            let isActive = house.activeNode?.id == node.id
                            HStack {
                                Button {
                                    connectNode(node)
                                } label: {
                                    HStack {
                                        Image(systemName: node.role == "nas" ? "externaldrive.connected.to.line.below" : "desktopcomputer")
                                            .foregroundStyle(isActive && house.online ? .green : .accentColor)
                                        VStack(alignment: .leading, spacing: 2) {
                                            HStack(spacing: 6) {
                                                Text(node.name).foregroundStyle(.primary)
                                                Text(node.roleLabel)
                                                    .font(.caption2.weight(.semibold))
                                                    .padding(.horizontal, 6).padding(.vertical, 2)
                                                    .background(Color.accentColor.opacity(0.12), in: Capsule())
                                                    .foregroundStyle(.tint)
                                            }
                                            Text(node.address).font(.caption).foregroundStyle(.secondary)
                                        }
                                        Spacer()
                                        if isActive && house.online {
                                            Text("已连接").font(.caption.weight(.semibold)).foregroundStyle(.green)
                                        } else if isActive {
                                            Text("当前").font(.caption).foregroundStyle(.secondary)
                                        }
                                    }
                                }
                                .disabled(busy)
                            }
                            .swipeActions(edge: .trailing) {
                                Button("忘记", role: .destructive) {
                                    do { try house.forgetNode(node.id) }
                                    catch { self.error = error.localizedDescription }
                                }
                                .disabled(busy)
                            }
                        }
                    }
                }

                if !discovery.studios.isEmpty {
                    Section("局域网中发现的 Studio / NAS") {
                        ForEach(discovery.studios) { peer in
                            let saved = knownNode(for: peer)
                            Button {
                                if let saved {
                                    var updated = saved
                                    updated.address = peer.address
                                    connectNode(updated)
                                } else {
                                    address = peer.address
                                }
                            } label: {
                                HStack {
                                    Image(systemName: peer.role == "nas" ? "externaldrive.connected.to.line.below" : "desktopcomputer")
                                        .foregroundStyle(.tint)
                                    VStack(alignment: .leading, spacing: 2) {
                                        HStack(spacing: 6) {
                                            Text(peer.name).foregroundStyle(.primary)
                                            Text(peer.roleLabel)
                                                .font(.caption2.weight(.semibold))
                                                .padding(.horizontal, 6).padding(.vertical, 2)
                                                .background(Color.secondary.opacity(0.12), in: Capsule())
                                                .foregroundStyle(.secondary)
                                        }
                                        Text(saved != nil ? "\(peer.address) · 已记住配对码，点此直连" : peer.address)
                                            .font(.caption).foregroundStyle(.secondary)
                                    }
                                    Spacer()
                                    if address == peer.address {
                                        Image(systemName: "checkmark.circle.fill").foregroundStyle(.tint)
                                    }
                                }
                            }
                            .disabled(busy)
                        }
                    }
                }

                Section("添加新 Studio 或 NAS") {
                    TextField("http://主机地址:8765", text: $address)
                        .keyboardType(.URL).textInputAutocapitalization(.never).autocorrectionDisabled()
                    SecureField("配对码（Studio 界面或 NAS 终端显示）", text: $code).textContentType(.oneTimeCode)
                    Button(busy ? "连接并同步中…" : "连接并双向同步") { connect() }
                        .disabled(code.isEmpty || busy)
                }
                if !error.isEmpty { Text(error).foregroundStyle(.red) }
                Text("连接新设备不会清空本机房间，也不会覆盖已记住的其它 Studio/NAS 配对码。HTTP 局域网传输未加密。")
                    .font(.footnote).foregroundStyle(.secondary).listRowBackground(Color.clear)
            }
            .navigationTitle("家庭设备与同步")
            .onAppear {
                discovery.start()
                if let suggested = suggestedAddress, !suggested.isEmpty {
                    address = suggested
                } else if !house.isTest, let existing = house.address {
                    address = existing
                } else if let first = discovery.studios.first {
                    address = first.address
                }
            }
            .onChange(of: discovery.studios) { _, list in
                if address == "http://", let first = list.first {
                    address = first.address
                }
            }
            #if DEBUG && targetEnvironment(simulator)
            .task {
                let env = ProcessInfo.processInfo.environment
                if let url = env["IROOM_TEST_URL"], let token = env["IROOM_TEST_CODE"] {
                    address = url
                    code = token
                    connect()
                }
            }
            #endif
        }
    }

    private func connect() {
        busy = true
        error = ""
        Task {
            defer { busy = false }
            do {
                try await house.pair(address, code: code, includeLocal: true)
                dismiss()
                await house.reconnect()
            }
            catch { self.error = error.localizedDescription }
        }
    }

    private func connectNode(_ node: PairedNode) {
        busy = true
        error = ""
        Task {
            defer { busy = false }
            do {
                try await house.switchToNode(node)
                dismiss()
                await house.reconnect()
            }
            catch { self.error = error.localizedDescription }
        }
    }
}

extension View {
    func notice(_ error: Binding<String?>) -> some View {
        alert("iRoom", isPresented: Binding(get: { error.wrappedValue != nil }, set: {
            if !$0 { error.wrappedValue = nil }
        })) { Button("好", role: .cancel) {} } message: { Text(error.wrappedValue ?? "") }
    }
}

private struct Editor: Identifiable {
    let id: String
    let room: Room
    let revision: Int
}

struct HomeView: View {
    @Environment(\.scenePhase) private var scenePhase
    @AppStorage("keepHomeAwake") private var keepHomeAwake = false
    @EnvironmentObject private var house: Household
    @EnvironmentObject private var discovery: StudioDiscovery
    let home: HomeState
    @State private var roomID: String?
    @State private var selected: String?
    @State private var editor: Editor?
    @AppStorage("showExampleWhenHasHome") private var showExampleWhenHasHome = false
    @State private var hideExampleWhenEmpty = true
    @State private var pairing = false
    @State private var pairSuggestedAddress: String?
    @State private var disconnecting = false
    @State private var settings = false
    @State private var exportingScan = false
    @State private var exampleFurniture: (room: Room, furniture: Furniture)?
    @State private var scanning = false
    @State private var searching = false
    @State private var stitching = false
    @State private var composing = false
    @State private var walking = false
    @State private var splitting = false
    @State private var layout = false
    @State private var whole = false
    @State private var uploading = false
    @State private var deleting = false
    @State private var roomToDelete: Room?
    @State private var roomToRename: Room?
    @State private var renameDraft = ""
    @State private var displayMode: RoomDisplayMode = .wireframe
    @State private var error: String?

    private var shouldStayAwake: Bool {
        scenePhase == .active && (keepHomeAwake || scanning || walking || uploading)
    }

    private var isShowingExample: Bool {
        home.rooms.isEmpty ? !hideExampleWhenEmpty : showExampleWhenHasHome
    }
    private var activeHome: HomeState {
        if isShowingExample, let ex = house.example { return ex }
        return home
    }
    private var room: Room? { activeHome.rooms.first { $0.id == roomID } ?? activeHome.rooms.first }
    private var groupCount: Int { Set(activeHome.rooms.map(\.group)).count }
    private var groupRooms: [Room] {
        guard let room else { return [] }
        return activeHome.rooms.filter { $0.group == room.group }
    }
    private var visible: [Room] {
        guard let room else { return [] }
        return whole ? activeHome.rooms.filter { $0.group == room.group } : [room]
    }
    private var splitHintCount: Int {
        guard !isShowingExample, let room, !whole else { return 0 }
        return SplitGeometry.autoSuggestions(for: room).count
    }
    private var mediaLoadKeys: [String] {
        var keys: [String] = []
        for r in visible {
            if let ao = r.floorAO { keys.append(ao) }
            if let sp = r.splat { keys.append(sp) }
            if let ft = r.floorTexture { keys.append(ft) }
            for s in r.surfaces {
                if let t = s.texture { keys.append(t) }
            }
            for f in r.furniture {
                if let m = f.model { keys.append(m) }
                if let g = f.generatedUsdz { keys.append(g) }
                if let ft = f.frontTexture { keys.append(ft) }
            }
        }
        return keys
    }

    @ViewBuilder
    private var studioStatusCards: some View {
        let matchedKnownPeer: (DiscoveredStudio, PairedNode)? = {
            for studio in discovery.studios {
                if let node = house.pairedNodes.first(where: {
                    (studio.nodeId != nil && $0.id == studio.nodeId) || $0.address == studio.address
                }) {
                    return (studio, node)
                }
            }
            return nil
        }()
        let unpairedPeer = discovery.studios.first { studio in
            !house.pairedNodes.contains { node in
                (studio.nodeId != nil && node.id == studio.nodeId) || node.address == studio.address
            }
        }
        if !house.online && !house.busy, let (peer, saved) = matchedKnownPeer {
            Button {
                Task {
                    var updated = saved
                    updated.address = peer.address
                    do {
                        try await house.switchToNode(updated)
                        await house.reconnect()
                    } catch {
                        self.error = error.localizedDescription
                    }
                }
            } label: {
                HStack(spacing: 10) {
                    Image(systemName: peer.role == "nas" ? "externaldrive.connected.to.line.below" : "desktopcomputer").foregroundStyle(.tint)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("局域网发现已配对的「\(peer.name)」（\(peer.roleLabel)）").font(.subheadline.weight(.semibold)).foregroundStyle(.primary)
                        Text("点此一键重连并双向同步家庭与实景").font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                    Image(systemName: "arrow.triangle.2.circlepath").font(.caption.weight(.semibold)).foregroundStyle(.tint)
                }
                .padding(14)
                .background(Color.accentColor.opacity(0.10), in: RoundedRectangle(cornerRadius: 16))
            }
        } else if !house.online, let peer = unpairedPeer {
            Button {
                pairSuggestedAddress = peer.address
                pairing = true
            } label: {
                HStack(spacing: 10) {
                    Image(systemName: peer.role == "nas" ? "externaldrive.connected.to.line.below" : "desktopcomputer").foregroundStyle(.tint)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("发现局域网内的「\(peer.name)」（\(peer.roleLabel)）").font(.subheadline.weight(.semibold)).foregroundStyle(.primary)
                        Text("点此输入配对码连接，自动双向同步家庭与实景").font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                    Image(systemName: "chevron.right").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                }
                .padding(14)
                .background(Color.accentColor.opacity(0.10), in: RoundedRectangle(cornerRadius: 16))
            }
        }
        if house.paired, let readyID = house.readySplatRoomID,
           let readyRoom = home.rooms.first(where: { $0.id == readyID }),
           let sid = readyRoom.splat, house.splats[sid] != nil {
            Button {
                roomID = readyRoom.id
                house.readySplatRoomID = nil
                walking = true
            } label: {
                HStack(spacing: 10) {
                    Image(systemName: "checkmark.seal.fill").foregroundStyle(.green)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("「\(readyRoom.name)」高清实景已就绪").font(.subheadline.weight(.semibold)).foregroundStyle(.primary)
                        Text("已自动同步到本机，点此立即进入漫游").font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                    Text("去漫游").font(.caption.weight(.bold)).foregroundStyle(.white)
                        .padding(.horizontal, 10).padding(.vertical, 6)
                        .background(Color.green, in: Capsule())
                }
                .padding(14)
                .background(Color.green.opacity(0.12), in: RoundedRectangle(cornerRadius: 16))
            }
        }
        if house.paired && house.waiting > 0 && !house.busy {
            Button { Task { await refresh() } } label: {
                Label("同步到 \(house.activeNode?.name ?? "Studio / NAS")（\(house.waiting) 项待同步）", systemImage: "paperplane.fill")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
        } else if house.paired && house.online && house.waiting == 0,
                  let current = room, !isShowingExample,
                  current.frames != nil, current.splat == nil {
            HStack(spacing: 10) {
                ProgressView().controlSize(.small)
                VStack(alignment: .leading, spacing: 2) {
                    Text("「\(current.name)」已同步到 \(house.activeNode?.name ?? "Studio")").font(.footnote.weight(.semibold))
                    Text("在电脑 Studio 上重建完成并推送后，手机会自动拉取实景").font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
            }
            .padding(12)
            .background(.background, in: RoundedRectangle(cornerRadius: 14))
        }
    }

    private var homeContent: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                SyncSummary()
                studioStatusCards
                Button { searching = true } label: {
                    HStack {
                        Image(systemName: "magnifyingglass")
                        Text("找家具或物品").foregroundStyle(.secondary)
                        Spacer()
                        Image(systemName: "mic.fill")
                    }
                    .padding().background(.background, in: RoundedRectangle(cornerRadius: 18))
                }
                if !house.pending.isEmpty {
                    Button(uploading ? "正在打包高清关键帧与 LiDAR 点云…" : "重试保存到本机 \(house.pending.count) 个房间") {
                        sync()
                    }.disabled(uploading)
                }
                if isShowingExample {
                    Button { settings = true } label: {
                        HStack(spacing: 8) {
                            Image(systemName: "sparkles")
                                .foregroundStyle(.orange)
                            Text("示例家庭（只读预览 · 三室两卫一厨一书房）")
                                .font(.footnote.weight(.medium))
                                .foregroundStyle(.primary)
                            Spacer()
                            Text("设置")
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(.secondary)
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 10)
                        .background(Color.orange.opacity(0.10), in: RoundedRectangle(cornerRadius: 14))
                    }
                }
                if let room {
                    roomPicker(room)
                    previewCard(room)
                    if house.canManage && !isShowingExample && groupCount > 1 {
                        Button { composing = true } label: {
                            HStack(spacing: 8) {
                                Image(systemName: "house.lodge")
                                    .foregroundStyle(.tint)
                                Text("有 \(groupCount) 组独立扫描的房间，点此拼合为完整家庭")
                                    .font(.footnote.weight(.medium))
                                    .foregroundStyle(.primary)
                                Spacer()
                                Image(systemName: "chevron.right")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(.secondary)
                            }
                            .padding(.horizontal, 14)
                            .padding(.vertical, 10)
                            .background(.background, in: RoundedRectangle(cornerRadius: 14))
                        }
                    }
                    if house.canManage && splitHintCount > 0 {
                        Button { splitting = true } label: {
                            HStack(spacing: 8) {
                                Image(systemName: "scissors")
                                    .foregroundStyle(.tint)
                                Text("检测到 \(splitHintCount) 处可能连通的区域，点此拆分")
                                    .font(.footnote.weight(.medium))
                                    .foregroundStyle(.primary)
                                Spacer()
                                Image(systemName: "chevron.right")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(.secondary)
                            }
                            .padding(.horizontal, 14)
                            .padding(.vertical, 10)
                            .background(.background, in: RoundedRectangle(cornerRadius: 14))
                        }
                    }
                    HStack {
                        Text("\(visible.flatMap(\.furniture).count) 件家具").font(.headline)
                        Spacer()
                    }
                    furnitureList
                } else if isShowingExample {
                    ProgressView("正在加载示例家庭…")
                        .frame(maxWidth: .infinity, minHeight: 240)
                } else {
                    ContentUnavailableView("还没有房间", systemImage: "viewfinder",
                                           description: Text("从一间房开始，沿墙缓慢移动手机。"))
                        .frame(minHeight: 280)
                    Button { scanning = true } label: {
                        Label("扫描房间", systemImage: "viewfinder").frame(maxWidth: .infinity)
                    }.buttonStyle(.borderedProminent).controlSize(.large)
                        .disabled(!house.pending.isEmpty || uploading)
                    if !house.paired {
                        Button("连接 电脑或 NAS") { pairing = true }.frame(maxWidth: .infinity)
                    }
                    Button("浏览示例家庭") {
                        hideExampleWhenEmpty = false
                        whole = true
                    }
                    .frame(maxWidth: .infinity)
                }
            }.padding()
        }
        .background(Color(uiColor: .systemGroupedBackground))
        .navigationTitle(activeHome.home)
    }

    private var homeMenu: some View {
        Menu {
            Button("刷新数据", systemImage: "arrow.clockwise") { Task { await refresh() } }
                .disabled(house.busy)
            Button(house.hasPairedNodes ? "管理与切换设备" : "连接 电脑或 NAS", systemImage: "network") { pairing = true }
                .disabled(house.busy || !house.pending.isEmpty)
            Button("导出到电脑", systemImage: "externaldrive") { exportingScan = true }
                .disabled(house.busy || isShowingExample || room?.frames == nil || uploading)
            Button("扫描新房间", systemImage: "plus.viewfinder") { scanning = true }
                .disabled(!house.pending.isEmpty || uploading)
            Button("第一人称漫游", systemImage: "figure.walk") { walking = true }
                .disabled(room == nil)
            Button("拼合完整家庭", systemImage: "square.grid.2x2") { composing = true }
                .disabled(!house.canManage || isShowingExample || room == nil || (groupCount < 2 && groupRooms.count < 2))
            Button("拆分房间", systemImage: "scissors") { splitting = true }
                .disabled(!house.canManage || isShowingExample || room == nil || whole)
            Button("AI 拼合房间", systemImage: "square.on.square") { stitching = true }
                .disabled(!house.canManage || isShowingExample || groupCount < 2)
            Divider()
            Button("重命名当前房间", systemImage: "pencil") {
                if let room {
                    renameDraft = room.name
                    roomToRename = room
                }
            }
            .disabled(isShowingExample || room == nil || whole || !house.pending.isEmpty || uploading || deleting)
            Button("删除当前房间", systemImage: "trash", role: .destructive) {
                roomToDelete = room
            }
            .disabled(isShowingExample || !(room.map { house.canDelete($0) } ?? false) || whole || !house.pending.isEmpty || uploading || deleting)
            Divider()
            Button("设置", systemImage: "gearshape") { settings = true }
            if house.paired {
                Button("断开配对", systemImage: "wifi.slash", role: .destructive) { disconnecting = true }
                    .disabled(house.busy || !house.pending.isEmpty || uploading || deleting)
            }
        } label: { Image(systemName: "ellipsis.circle") }
    }

    private var pollKey: String {
        "\(house.paired)-\(house.online)-\(scenePhase == .active)"
    }

    private var syncedContent: some View {
        homeContent
            .toolbar { homeMenu }
            .task {
                discovery.start()
                await house.reconnect()
                if !house.online {
                    await house.handleDiscoveredStudios(discovery.studios)
                }
            }
            .onChange(of: discovery.studios) { _, studios in
                Task { await house.handleDiscoveredStudios(studios) }
            }
            .onChange(of: scenePhase) { _, phase in
                if phase == .active {
                    discovery.start()
                    Task {
                        await house.reconnect()
                        if !house.online {
                            await house.handleDiscoveredStudios(discovery.studios)
                        }
                    }
                } else {
                    discovery.stop()
                }
            }
            .task(id: pollKey) {
                guard house.paired && house.online && scenePhase == .active else { return }
                while !Task.isCancelled {
                    try? await Task.sleep(for: .seconds(4))
                    guard !Task.isCancelled else { break }
                    await house.pollForUpdates()
                }
            }
            .refreshable { await refresh() }
    }

    var body: some View {
        NavigationStack {
            syncedContent
                .sheet(isPresented: $pairing) { PairView(suggestedAddress: pairSuggestedAddress) }
                .confirmationDialog("断开当前连接？", isPresented: $disconnecting, titleVisibility: .visible) {
                    Button("断开当前连接", role: .destructive) {
                        do { try house.unpair() } catch { self.error = error.localizedDescription }
                    }
                } message: {
                    Text("所有房间、实景缓存以及已记住的 Studio / NAS 配对码均会保留。")
                }
                .task(id: isShowingExample) {
                    guard isShowingExample else { return }
                    do {
                        try await house.loadExample()
                        whole = true
                    } catch {
                        if !Task.isCancelled { self.error = error.localizedDescription }
                    }
                }
                .task(id: [house.address ?? ""] + mediaLoadKeys) {
                    do { try await house.loadModels(visible) }
                    catch { if !Task.isCancelled { self.error = error.localizedDescription } }
                }
                .fullScreenCover(isPresented: $scanning) {
                    ScanView { scans in
                        house.pending = scans
                        sync()
                    }
                }
                .fullScreenCover(isPresented: $walking) {
                    if let room {
                        WalkthroughView(rooms: groupRooms, initialRoom: room)
                    }
                }
                .sheet(item: $editor) { item in
                    FurnitureEditor(room: item.room, id: item.id, revision: item.revision)
                }
                .sheet(isPresented: $searching) {
                    SearchView(useExample: isShowingExample) { hit in
                        whole = false
                        roomID = hit.roomId
                        selected = hit.furnitureId
                    }
                }
                .sheet(isPresented: $exportingScan) {
                    if let room { ScanExportView(room: room) }
                }
                .sheet(isPresented: $settings) {
                    HomeSettingsSheet(
                        hasRealHome: !home.rooms.isEmpty,
                        showExample: Binding(
                            get: { isShowingExample },
                            set: { value in
                                if home.rooms.isEmpty {
                                    hideExampleWhenEmpty = !value
                                } else {
                                    showExampleWhenHasHome = value
                                }
                                if value { whole = true }
                                roomID = nil
                                selected = nil
                            }
                        )
                    )
                }
                .sheet(isPresented: Binding(
                    get: { exampleFurniture != nil },
                    set: { if !$0 { exampleFurniture = nil } }
                )) {
                    if let pair = exampleFurniture {
                        ExampleFurnitureSheet(room: pair.room, furniture: pair.furniture)
                    }
                }
                .sheet(isPresented: $composing) {
                    if let room {
                        ComposeHomeView(home: home, baseRoom: room) { id in
                            roomID = id
                            whole = true
                            selected = nil
                        }
                    }
                }
                .sheet(isPresented: $stitching) {
                    StitchView(home: home) { id in
                        roomID = id
                        whole = true
                        selected = nil
                    }
                }
                .sheet(isPresented: $splitting) {
                    if let room {
                        SplitRoomView(room: room, revision: home.revision) { id in
                            roomID = id
                            whole = true
                            selected = nil
                        }
                    }
                }
                .sheet(isPresented: $layout) {
                    if let room { LayoutView(room: room, home: home) }
                }
                .alert(
                    "重命名房间",
                    isPresented: Binding(
                        get: { roomToRename != nil },
                        set: { if !$0 { roomToRename = nil } }
                    ),
                    presenting: roomToRename
                ) { target in
                    TextField("房间名称", text: $renameDraft)
                    Button("取消", role: .cancel) { roomToRename = nil }
                    Button("保存") {
                        let draft = renameDraft
                        renameRoom(target, to: draft)
                    }
                } message: { target in
                    Text("修改「\(target.name)」的名称，同步后其他设备也会更新。")
                }
                .alert(
                    "删除房间？",
                    isPresented: Binding(
                        get: { roomToDelete != nil },
                        set: { if !$0 { roomToDelete = nil } }
                    ),
                    presenting: roomToDelete
                ) { target in
                    Button("取消", role: .cancel) { roomToDelete = nil }
                    Button("确认删除", role: .destructive) { deleteRoom(target) }
                } message: { target in
                    Text("将删除「\(target.name)」及其家具、全部库存和布局记录，无法撤销。")
                }
                .notice($error)
        }
        .onChange(of: shouldStayAwake) { _, active in
            UIApplication.shared.isIdleTimerDisabled = active
        }
        .onAppear { UIApplication.shared.isIdleTimerDisabled = shouldStayAwake }
        .onDisappear {
            // 全屏扫描和漫游会暂时遮住首页。
            if !scanning && !walking { UIApplication.shared.isIdleTimerDisabled = false }
        }
    }

    private func previewCard(_ room: Room) -> some View {
        ZStack(alignment: .top) {
            Group {
                // 让布局、扫描、拆分、漫游和家具重建独占 RealityKit 渲染窗口。
                if layout || scanning || walking || editor != nil || splitting {
                    Color(uiColor: SceneContent.background)
                } else if displayMode == .floorplan {
                    FloorplanView(rooms: visible, selected: $selected, hasTopControls: true)
                } else {
                    RoomScene(rooms: visible, selected: $selected, edits: .constant([:]),
                              editing: false, models: house.models, style: displayMode,
                              hasTopControls: true)
                }
            }

            HStack(spacing: 6) {
                // 显示模式切换胶囊
                HStack(spacing: 2) {
                    ForEach(RoomDisplayMode.allCases) { mode in
                        Button {
                            withAnimation(.easeInOut(duration: 0.18)) {
                                displayMode = mode
                            }
                        } label: {
                            Text(mode.rawValue)
                                .font(.caption.weight(displayMode == mode ? .semibold : .medium))
                                .foregroundStyle(displayMode == mode ? .white : Color(uiColor: SceneContent.ink))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(displayMode == mode ? Color.accentColor : Color.clear, in: Capsule())
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(3)
                .background(.ultraThinMaterial, in: Capsule())
                .overlay(Capsule().stroke(Color(uiColor: SceneContent.ink).opacity(0.08)))

                Spacer()

                // 第一人称漫游入口
                Button { walking = true } label: {
                    Label("漫游", systemImage: "figure.walk")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(Color(uiColor: SceneContent.ink))
                        .padding(.horizontal, 11)
                        .padding(.vertical, 8)
                        .background(.ultraThinMaterial, in: Capsule())
                        .overlay(Capsule().stroke(Color(uiColor: SceneContent.ink).opacity(0.16)))
                }
                .buttonStyle(.plain)

                // 移到预览卡片内的「优化摆放」入口
                Button { layout = true } label: {
                    Label("优化摆放", systemImage: "sparkles")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle((whole || isShowingExample) ? Color.secondary : Color.accentColor)
                        .padding(.horizontal, 11)
                        .padding(.vertical, 8)
                        .background(.ultraThinMaterial, in: Capsule())
                        .overlay(Capsule().stroke((whole || isShowingExample) ? Color.secondary.opacity(0.15) : Color.accentColor.opacity(0.32)))
                }
                .buttonStyle(.plain)
                .disabled(house.busy || whole || isShowingExample)
            }
            .padding(10)
        }
        .frame(height: 320)
        .clipShape(RoundedRectangle(cornerRadius: 22))
    }

    private func roomPicker(_ current: Room) -> some View {
        HStack(spacing: 8) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(activeHome.rooms) { r in
                        Button(r.name) { roomID = r.id; whole = false; selected = nil }
                            .buttonStyle(.bordered).buttonBorderShape(.capsule)
                            .tint(current.id == r.id && !whole ? Color.accentColor : Color.secondary)
                            .contextMenu {
                                if !isShowingExample {
                                    Button("重命名「\(r.name)」", systemImage: "pencil") {
                                        renameDraft = r.name
                                        roomToRename = r
                                    }
                                    .disabled(!house.pending.isEmpty || uploading || deleting)
                                    Button("删除「\(r.name)」", systemImage: "trash", role: .destructive) {
                                        roomToDelete = r
                                    }
                                    .disabled(!house.canDelete(r) || !house.pending.isEmpty || uploading || deleting)
                                }
                            }
                    }
                    if activeHome.rooms.filter({ $0.group == current.group }).count > 1 {
                        Button("整组查看") { whole = true; selected = nil }
                            .buttonStyle(.bordered).buttonBorderShape(.capsule)
                            .tint(whole ? Color.accentColor : Color.secondary)
                    }
                }
            }
            Button { scanning = true } label: {
                Image(systemName: "plus")
                    .font(.subheadline.weight(.bold))
                    .foregroundStyle(.white)
                    .frame(width: 32, height: 32)
                    .background(Color.accentColor, in: Circle())
            }
            .accessibilityLabel("扫描房间")
            .disabled(!house.pending.isEmpty || uploading)
            .opacity((!house.pending.isEmpty || uploading) ? 0.45 : 1)
        }
    }

    private var furnitureList: some View {
        VStack(spacing: 8) {
            ForEach(visible) { r in
                ForEach(r.furniture) { f in
                    HStack {
                        Button {
                            selected = f.id
                        } label: {
                            HStack {
                                Image(systemName: selected == f.id ? "scope" : "cube")
                                VStack(alignment: .leading) {
                                    Text(f.name).bold()
                                    Text("\(r.name) · \(f.containers.flatMap(\.items).count) 件物品 · \(f.model == nil ? "结构示意" : "实拍重建")")
                                        .font(.caption).foregroundStyle(.secondary)
                                }
                                Spacer()
                            }
                        }
                        if isShowingExample {
                            Button("查看") { exampleFurniture = (r, f) }
                        } else {
                            Button("管理") { editor = Editor(id: f.id, room: r, revision: home.revision) }
                        }
                    }.padding().background(.background, in: RoundedRectangle(cornerRadius: 15))
                    .overlay(RoundedRectangle(cornerRadius: 15).stroke(selected == f.id ? Color.teal : .clear))
                }
            }
        }
    }

    private func refresh() async {
        do { try await house.refresh() } catch { self.error = error.localizedDescription }
    }

    private func renameRoom(_ target: Room, to newName: String) {
        roomToRename = nil
        let trimmed = newName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed != target.name else { return }
        Task {
            do {
                try await house.update("rename", ["roomId": target.id, "name": trimmed], revision: home.revision)
            } catch {
                self.error = error.localizedDescription
            }
        }
    }

    private func deleteRoom(_ target: Room) {
        roomToDelete = nil
        deleting = true
        Task {
            defer { deleting = false }
            do {
                try await house.update("delete", ["roomId": target.id], revision: home.revision)
                if roomID == target.id { roomID = nil }
                selected = nil
                whole = false
            } catch {
                self.error = error.localizedDescription
            }
        }
    }

    private func sync() {
        let first = house.pending.first?.room.id
        uploading = true
        Task {
            defer { uploading = false }
            do {
                try await house.syncScan()
                showExampleWhenHasHome = false
                roomID = first
                selected = nil
                whole = false
                await house.reconnect()
            } catch { self.error = error.localizedDescription }
        }
    }
}

private struct SyncSummary: View {
    @EnvironmentObject private var house: Household

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            if let address = house.address {
                let label = house.activeNode?.name ?? address
                Text("\(house.online ? "在线" : "离线") · \(label)（\(address)）")
                if let date = house.lastSync { Text("上次同步 \(date.formatted())") }
            } else if !house.pairedNodes.isEmpty {
                Text("离线 · 已记住 \(house.pairedNodes.count) 台设备，发现局域网设备后自动同步")
            }
            Text("\(house.status) · 待同步 \(house.waiting) 项")
            if house.legacyServer {
                Text("服务未提供 SHA-256，仅能校验本机文件，暂不支持断点续传。")
            }
            if !house.fallbackRooms.isEmpty {
                Text("使用上次已下载的实景：" + house.fallbackRooms.sorted().joined(separator: "、"))
            }
            if house.transferring {
                HStack {
                    Text(house.transferLabel)
                    Spacer()
                    Button("暂停下载") { house.cancelDownload() }.buttonStyle(.borderless)
                }
                if house.total > 0 {
                    let current = Double(house.received)
                    let total = Double(house.total)
                    ProgressView(value: min(current, total), total: total)
                    Text(String(format: "%.1f / %.1f MiB · %.0f%%", current / 1048576,
                                total / 1048576, current * 100 / total)).monospacedDigit()
                } else { ProgressView() }
            } else if house.busy { ProgressView() }
            if !house.canManage && !(house.state?.rooms.isEmpty ?? true) {
                Text("可手调布局并保存草稿。拼合、拆分和自动建议需联网并完成同步。")
            }
        }.font(.footnote).foregroundStyle(.secondary)
    }
}

private struct HomeSettingsSheet: View {
    @State private var clearing = false
    @State private var cacheError: String?
    @EnvironmentObject private var house: Household
    @State private var pairing = false
    @AppStorage("keepHomeAwake") private var keepHomeAwake = false
    @Environment(\.dismiss) private var dismiss
    let hasRealHome: Bool
    @Binding var showExample: Bool

    var body: some View {
        NavigationStack {
            Form {
                Section("同步") {
                    SyncSummary()
                    Button(house.hasPairedNodes ? "管理与切换设备（\(house.pairedNodes.count)）" : "连接 电脑或 NAS") { pairing = true }
                        .disabled(house.busy || !house.pending.isEmpty)
                }
                if house.paired {
                    Section("本机存储") {
                        Button("清除下载缓存", role: .destructive) { clearing = true }
                            .disabled(house.busy || house.transferring)
                    }
                }
                Section("屏幕") {
                    Toggle("使用 iRoom 时保持亮屏", isOn: $keepHomeAwake)
                    Text("扫描、保存和漫游时自动保持亮屏。开启后浏览家庭时也保持亮屏，切到后台后恢复系统设置。")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                Section("示例家庭") {
                    Toggle("显示示例家庭（三室两卫一厨一书房）", isOn: $showExample)
                    Text(hasRealHome
                         ? "检测到已录入自己的家庭，示例家庭默认隐藏。开启后可浏览、寻物和第一人称漫游 7 房间示例，关闭即返回我的家。"
                         : "当前尚未录入自己的房间，开启后可离线浏览示例家庭。保存自己的房间后将自动隐藏。")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                Section("包含内容") {
                    Text("开放式客厅、厨房、客厅卫生间、次卧、书房、主卧、主卫（主卧内），含 36 件家具电器及 113 件抽屉柜内常见物品。")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            .sheet(isPresented: $pairing) { PairView() }
            .confirmationDialog("清除已下载的实景、贴图和家具模型？", isPresented: $clearing, titleVisibility: .visible) {
                Button("清除下载缓存", role: .destructive) {
                    Task {
                        do { try await house.clearDownloads() }
                        catch { cacheError = error.localizedDescription }
                    }
                }
            } message: {
                Text("本机扫描原件、房间记录和待同步内容会保留。需要联网刷新才能重新下载。")
            }
            .notice($cacheError)
            .navigationTitle("设置")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("完成") { dismiss() }
                }
            }
        }
    }
}

private struct ExampleFurnitureSheet: View {
    @Environment(\.dismiss) private var dismiss
    let room: Room
    let furniture: Furniture

    var body: some View {
        NavigationStack {
            List {
                Section("基本信息") {
                    LabeledContent("所属房间", value: room.name)
                    LabeledContent("尺寸", value: String(format: "%.2f × %.2f × %.2f m", furniture.size.width, furniture.size.depth, furniture.size.height))
                    if !furniture.aliases.isEmpty {
                        LabeledContent("别名", value: furniture.aliases.joined(separator: "、"))
                    }
                    if !furniture.attributes.isEmpty {
                        LabeledContent("属性", value: furniture.attributes.joined(separator: "、"))
                    }
                    LabeledContent("可移动", value: furniture.movable ? "是" : "固定")
                }
                if furniture.containers.isEmpty {
                    Section("容器与物品") {
                        Text("暂无录入柜内物品").foregroundStyle(.secondary)
                    }
                } else {
                    ForEach(furniture.containers) { c in
                        Section("\(c.name)（\(c.items.count)）") {
                            ForEach(c.items) { item in
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(item.name).font(.body)
                                    if !item.aliases.isEmpty {
                                        Text(item.aliases.joined(separator: "、"))
                                            .font(.caption)
                                            .foregroundStyle(.secondary)
                                    }
                                }
                            }
                        }
                    }
                }
            }
            .navigationTitle(furniture.name)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("关闭") { dismiss() }
                }
            }
        }
    }
}
