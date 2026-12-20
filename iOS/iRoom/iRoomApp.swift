import SwiftUI

@main
struct IRoomApp: App {
    @StateObject private var house = Household()

    var body: some Scene {
        WindowGroup {
            Group {
                if let home = house.state {
                    HomeView(home: home)
                } else {
                    PairView()
                }
            }
            .environmentObject(house)
            .tint(Color(red: 0.05, green: 0.48, blue: 0.43))
        }
    }
}

struct PairView: View {
    @EnvironmentObject private var house: Household
    @AppStorage("address") private var address = "http://"
    @State private var code = ""
    @State private var error = ""
    @State private var busy = false

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Image(systemName: "house.and.flag.fill")
                        .font(.system(size: 42)).foregroundStyle(.tint)
                    Text("连接你的家").font(.title.bold())
                    Text("在 Mac 上启动 iRoom，确认两台设备连在同一个可信 Wi-Fi 下。")
                        .foregroundStyle(.secondary)
                }.listRowBackground(Color.clear).listRowSeparator(.hidden)
                Section("Mac 服务") {
                    TextField("http://Mac名称.local:8765", text: $address)
                        .keyboardType(.URL).textInputAutocapitalization(.never).autocorrectionDisabled()
                    SecureField("配对码", text: $code).textContentType(.oneTimeCode)
                    Button(busy ? "连接中…" : "连接") { connect() }
                        .disabled(code.isEmpty || busy)
                }
                if !error.isEmpty { Text(error).foregroundStyle(.red) }
                Text("照片和模型保存在 Mac。每次向外部模型发送数据前都会询问你。HTTP 局域网传输未加密。")
                    .font(.footnote).foregroundStyle(.secondary).listRowBackground(Color.clear)
            }
            .navigationTitle("iRoom")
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
        Task {
            defer { busy = false }
            do { try await house.pair(address, code: code) }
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
    @EnvironmentObject private var house: Household
    let home: HomeState
    @State private var roomID: String?
    @State private var selected: String?
    @State private var editor: Editor?
    @State private var scanning = false
    @State private var searching = false
    @State private var stitching = false
    @State private var splitting = false
    @State private var layout = false
    @State private var whole = false
    @State private var uploading = false
    @State private var displayMode: RoomDisplayMode = .wireframe
    @State private var error: String?

    private var room: Room? { home.rooms.first { $0.id == roomID } ?? home.rooms.first }
    private var visible: [Room] {
        guard let room else { return [] }
        return whole ? home.rooms.filter { $0.group == room.group } : [room]
    }
    private var splitHintCount: Int {
        guard let room, !whole else { return 0 }
        return SplitGeometry.autoSuggestions(for: room).count
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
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
                        Button(uploading ? "正在保存扫描…" : "重试上传 \(house.pending.count) 个房间") {
                            sync()
                        }.disabled(uploading)
                    }
                    if let room {
                        roomPicker(room)
                        previewCard(room)
                        if splitHintCount > 0 {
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
                    } else {
                        ContentUnavailableView("还没有房间", systemImage: "viewfinder",
                                               description: Text("从一间房开始，沿墙缓慢移动手机。"))
                            .frame(minHeight: 280)
                        Button { scanning = true } label: {
                            Label("扫描房间", systemImage: "viewfinder").frame(maxWidth: .infinity)
                        }.buttonStyle(.borderedProminent).controlSize(.large)
                            .disabled(!house.pending.isEmpty || uploading)
                    }
                }.padding()
            }
            .background(Color(uiColor: .systemGroupedBackground))
            .navigationTitle(home.home)
            .toolbar {
                Menu {
                    Button("刷新数据", systemImage: "arrow.clockwise") { Task { await refresh() } }
                    Button("扫描新房间", systemImage: "plus.viewfinder") { scanning = true }
                        .disabled(!house.pending.isEmpty || uploading)
                    Button("拆分房间", systemImage: "scissors") { splitting = true }
                        .disabled(room == nil || whole)
                    Button("AI 拼合房间", systemImage: "square.on.square") { stitching = true }
                        .disabled(Set(home.rooms.map(\.group)).count < 2)
                    Button("断开配对", systemImage: "wifi.slash", role: .destructive) { house.unpair() }
                        .disabled(!house.pending.isEmpty || uploading)
                } label: { Image(systemName: "ellipsis.circle") }
            }
            .refreshable { await refresh() }
            .task(id: visible.flatMap(\.furniture).compactMap(\.model)) {
                do { try await house.loadModels(visible) }
                catch { if !Task.isCancelled { self.error = error.localizedDescription } }
            }
            .fullScreenCover(isPresented: $scanning) {
                ScanView { scans in
                    house.pending = scans
                    sync()
                }
            }
            .sheet(item: $editor) { item in
                FurnitureEditor(room: item.room, id: item.id, revision: item.revision)
            }
            .sheet(isPresented: $searching) {
                SearchView { hit in
                    whole = false
                    roomID = hit.roomId
                    selected = hit.furnitureId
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
            .notice($error)
        }
    }

    private func previewCard(_ room: Room) -> some View {
        ZStack(alignment: .top) {
            Group {
                // 让布局、扫描、拆分和家具重建独占 RealityKit 渲染窗口。
                if layout || scanning || editor != nil || splitting {
                    Color(uiColor: SceneContent.background)
                } else if displayMode == .floorplan {
                    FloorplanView(rooms: visible, selected: $selected, hasTopControls: true)
                } else {
                    RoomScene(rooms: visible, selected: $selected, edits: .constant([:]),
                              editing: false, models: house.models, style: displayMode,
                              hasTopControls: true)
                }
            }

            HStack(spacing: 8) {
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

                // 移到预览卡片内的「优化摆放」入口
                Button { layout = true } label: {
                    Label("优化摆放", systemImage: "sparkles")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(whole ? Color.secondary : Color.accentColor)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        .background(.ultraThinMaterial, in: Capsule())
                        .overlay(Capsule().stroke(whole ? Color.secondary.opacity(0.15) : Color.accentColor.opacity(0.32)))
                }
                .buttonStyle(.plain)
                .disabled(whole)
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
                    ForEach(home.rooms) { r in
                        Button(r.name) { roomID = r.id; whole = false; selected = nil }
                            .buttonStyle(.bordered).buttonBorderShape(.capsule)
                            .tint(current.id == r.id && !whole ? Color.accentColor : Color.secondary)
                    }
                    if home.rooms.filter({ $0.group == current.group }).count > 1 {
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
                        Button("管理") { editor = Editor(id: f.id, room: r, revision: home.revision) }
                    }.padding().background(.background, in: RoundedRectangle(cornerRadius: 15))
                    .overlay(RoundedRectangle(cornerRadius: 15).stroke(selected == f.id ? Color.teal : .clear))
                }
            }
        }
    }

    private func refresh() async {
        do { try await house.refresh() } catch { self.error = error.localizedDescription }
    }

    private func sync() {
        let first = house.pending.first?.room.id
        uploading = true
        Task {
            defer { uploading = false }
            do {
                try await house.syncScan()
                roomID = first
                selected = nil
                whole = false
            } catch { self.error = error.localizedDescription }
        }
    }
}
