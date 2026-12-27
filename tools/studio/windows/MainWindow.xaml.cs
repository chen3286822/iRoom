using Microsoft.Win32;
using System;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using Json = System.Collections.Generic.Dictionary<string, object>;

namespace Studio
{
    public partial class MainWindow : Window
    {
        static readonly string Home = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"iRoomStudio");
        static readonly string Runs = Path.Combine(Home,"runs");
        static readonly string AppRoot = AppDomain.CurrentDomain.BaseDirectory;
        readonly DispatcherTimer timer = new DispatcherTimer { Interval=TimeSpan.FromSeconds(1) };
        readonly DispatcherTimer pollTimer = new DispatcherTimer { Interval=TimeSpan.FromSeconds(3) };
        readonly Stopwatch elapsed = new Stopwatch();
        sealed class Selection {
            public Json[] Rooms, AllRooms;
            public int Revision;
            public string Room, Name, Archive, Folder, Host, Token;
            public bool Replace;
            public Json Result;
            public int Quality = 3;
        }
        Selection local = new Selection(), nas = new Selection(), phone = new Selection();
        Selection current;
        Engine server, active;
        string stats, hardware = "正在检测设备…";
        bool busy, cancelling, polling, bonjourActive;
        StackPanel visible;
        public MainWindow()
        {
            InitializeComponent();
            Directory.CreateDirectory(Runs);
            Height=Math.Min(Height,SystemParameters.WorkArea.Height-30);
            Width=Math.Min(Width,SystemParameters.WorkArea.Width-24);
            FileTab.IsChecked=true;
            current=local;
            timer.Tick += (_,__) => UpdateTime();
            pollTimer.Tick += async (_,__) => await PollLocalServerAsync();
            Quality.SelectionChanged += (_,__) => { if (Quality.SelectedIndex>=0) {current.Quality=Quality.SelectedIndex; UpdateSpecs();} };
            SizeChanged+=(_,__)=>Adjust();
            Loaded += Start;
            ShowPane(Import);
        }
        void Adjust()
        {
                if(visible==Ready) return;
                double available=Page.ActualHeight-64;
                double margin=Math.Max(12,Math.Min(62,(available-510)/2));
                ContentArea.Margin=new Thickness(32,margin,32,margin);
                Card.MinHeight=Math.Min(450,Math.Max(320,available-60-2*margin));
                Art.Height=Math.Min(214,Math.Max(90,available-318));

        }

        async void Start(object sender,RoutedEventArgs args)
        {
            var a=Environment.GetCommandLineArgs();
            if (a.Length>=3 && (a[1]=="--smoke" || a[1]=="--check-ui")) {
                try {
                    if(a[1]=="--check-ui") CheckUi(a[2]);
                    else {
                        Pick(Path.GetFullPath(a[2]),true);
                        await Run(false);
                        await PreviewTask;
                        if (visible!=Result || Cloud.Source==null) throw new Exception(Error.Text);
                        if (a.Length==4) {Directory.CreateDirectory(a[3]); Snapshot(a[3],"result");await new WalkWindow(current.Folder,true).Check(Path.Combine(a[3],"walk.png"));}
                    }
                    Application.Current.Shutdown(0);
                } catch (Exception ex) {
                    Trace.WriteLine(ex);
                    if (a.Length==4) File.WriteAllText(Path.Combine(a[3],"failure.txt"),ex.ToString());
                    Application.Current.Shutdown(1);
                }
                return;
            }
            hardware=await Task.Run(DetectGpu);
            UpdateSpecs();
            await StartSharingAsync(resetCode: false, interactive: false);
        }

        static string DetectGpu()
        {
            try {
                var start=new ProcessStartInfo(Path.Combine(Environment.SystemDirectory,"nvidia-smi.exe"),
                    "--query-gpu=name,memory.total --format=csv,noheader") {
                    CreateNoWindow=true,UseShellExecute=false,RedirectStandardOutput=true };
                using(var p=Process.Start(start)) {
                    if(p.WaitForExit(2500) && p.ExitCode==0) return p.StandardOutput.ReadLine();
                }
            } catch(Win32Exception) { }
            return "自动选择图形处理器";
        }
        int Steps => int.Parse((string)((ListBoxItem)Quality.SelectedItem).Tag);
        void UpdateSpecs()
        {
            var drive=new DriveInfo(Path.GetPathRoot(Runs));
            Settings.Content=((ListBoxItem)Quality.SelectedItem).Content + (Options.Visibility==Visibility.Visible ? "  −" : "  ›");
            Specs.Text=$"{hardware}\n{Steps:N0} 步   ·   原始位姿   ·   SH3   ·   种子 42\n可用空间 {drive.AvailableFreeSpace/1073741824.0:N0} GB";
        }

        static Visibility When(bool value) => value ? Visibility.Visible : Visibility.Collapsed;
        void ShowPane(StackPanel pane)
        {
            visible=pane;
            Actions.Visibility=When(pane==Ready);
            if(pane==Ready) {Card.MinHeight=320;ContentArea.Margin=new Thickness(32,16,32,12);}
            else Adjust();
            foreach(var p in new[]{Import,Connect,Phone,Rooms,Ready,Working,Result,Recent})
                p.Visibility=When(p==pane);
            Sources.Visibility=When(pane!=Working && pane!=Recent);
            Past.Visibility=When(pane!=Working && pane!=Recent);
            Sharing.Visibility=When(server!=null && pane!=Working && (current!=phone || pane==Recent));
            Error.Visibility=Visibility.Collapsed;
            Scroll.ScrollToTop();
        }
        void Problem(string text) { Error.Text=text; Error.Visibility=Visibility.Visible; }
        bool Ask(string title,string text) => MessageBox.Show(this,text,title,MessageBoxButton.YesNo,
            MessageBoxImage.Question,MessageBoxResult.No)==MessageBoxResult.Yes;
        void Switch(object sender,RoutedEventArgs e)
        {
            if (busy) return;
            current=FileTab.IsChecked==true?local:NasTab.IsChecked==true?nas:phone;
            Resume();
        }
        void Resume()
        {
            Quality.SelectedIndex=current.Quality;
            if(current.Result!=null) Finish(current.Result);
            else if(current.Name!=null) Review();
            else if(current==local) ShowPane(Import);
            else if(current.Rooms!=null || (current==phone && server!=null)) ListRooms();
            else ShowPane(current==nas ? Connect : Phone);
        }
        void Back(object sender,RoutedEventArgs e)
        {
            bool refresh=visible==Result && current.Result?["stage"] as string=="published";
            if(previous!=null) {current=previous; previous=null; History(null,null);return;}
            if(visible!=Recent) {
                current.Name=current.Room=current.Folder=current.Archive=null;
                current.Result=null;
            }
            if(refresh && current!=local) { Reload(sender,e);return; }
            Resume();
        }
        void ToShare(object sender,RoutedEventArgs e) { PhoneTab.IsChecked=true; Switch(sender,e); }
        void Choose(object sender,RoutedEventArgs e)
        {
            var dialog=new OpenFileDialog{Filter="iRoom 扫描文件 (*.iroomscan)|*.iroomscan",Title="选择房间扫描文件"};
            if(dialog.ShowDialog(this)==true) Pick(dialog.FileName,false);
        }
        void Drag(object sender,DragEventArgs e)
        {
            e.Effects=!busy && e.Data.GetDataPresent(DataFormats.FileDrop)?DragDropEffects.Copy:DragDropEffects.None;
            e.Handled=true;
        }
        void Dropped(object sender,DragEventArgs e)
        {
            if(busy || previous!=null) return;
            var files=e.Data.GetData(DataFormats.FileDrop) as string[];
            if(files?.Length==1) Pick(files[0],false);
            else Problem("请一次选择一个 .iroomscan 扫描文件。");
        }
        void Sample(object sender,RoutedEventArgs e) => Pick(Path.Combine(AppRoot,"sample.iroomscan"),true);
        void Pick(string path,bool sample)
        {
            if(!File.Exists(path) || !path.EndsWith(".iroomscan",StringComparison.OrdinalIgnoreCase)) {
                Problem("请选择有效的 .iroomscan 扫描文件。"); return;
            }
            try {
                using var stream=File.OpenRead(path);
                using var reader=new BinaryReader(stream);
                if(stream.Length<=48 || stream.Length>1073741872L ||
                    !reader.ReadBytes(8).SequenceEqual(new byte[]{73,82,83,67,65,78,2,10}) ||
                    reader.ReadInt64()!=stream.Length-48) {
                    Problem("扫描文件不完整或格式不正确，请从 iRoom 重新导出。");return;
                }
            } catch(Exception ex) when (ex is IOException || ex is UnauthorizedAccessException) {
                Problem("无法打开扫描文件，请确认文件已下载并允许读取。");return;
            }
            FileTab.IsChecked=true;
            current=local=new Selection{Archive=path,Name=sample?"示例扫描":Path.GetFileName(path),Quality=sample?0:3};
            Resume();
        }
        void Details(object sender,RoutedEventArgs e)
        {
            Options.Visibility=When(Options.Visibility!=Visibility.Visible);
            UpdateSpecs();
        }
        void Review()
        {
            Options.Visibility=Visibility.Collapsed;
            ItemName.Text=current.Name;
            ItemName.ToolTip=current.Archive ?? current.Room;
            Detail.Text=current==local ? (current.Quality==0 ? "快速体验重建流程，结果仅保存在这台电脑。" : "在这台电脑上处理，扫描文件不会上传。")
                : current.Replace ? "已有实景会保留，直到你确认发布新结果。" : "重建完成后，确认发布即可在手机上查看。";
            Restore.Visibility=When(current!=local);
            AutoPublishBox.Visibility=When(current!=local);
            UpdateSpecs();
            ShowPane(Ready);
        }

        void Begin(string title,bool canStop=false)
        {
            busy=true; cancelling=false;
            Stage.Text=title;
            Progress.IsIndeterminate=true;
            Progress.Value=0;
            Stop.Visibility=When(canStop);
            Stop.IsEnabled=true;
            stats="";
            elapsed.Restart();
            UpdateTime();
            timer.Start();
            ShowPane(Working);
        }
        void End() { timer.Stop(); busy=false; active=null; }
        void UpdateTime() { ProgressDetail.Text=stats+"已用时 "+elapsed.Elapsed.ToString(@"mm\:ss"); }
        async void Login(object sender,RoutedEventArgs e)
        {
            if(string.IsNullOrWhiteSpace(Code.Password)) {Problem("请输入家庭服务的配对码。");return;}
            nas.Host=Address.Text.Trim().TrimEnd('/');
            nas.Token=Code.Password;
            await SyncPeerAsync(reloadAfter: true);
        }
        async void SyncPeer(object sender,RoutedEventArgs e) => await SyncPeerAsync(reloadAfter: true);
        async Task SyncPeerAsync(bool reloadAfter)
        {
            if(busy || string.IsNullOrEmpty(nas.Host) || string.IsNullOrEmpty(nas.Token)) return;
            Begin("正在与 NAS / 云端双向同步");
            try {
                using(var engine=new Engine(new {action="sync-peer",address=nas.Host,code=nas.Token})) {
                    Json r;
                    while((r=await engine.Read())!=null) {
                        string stage=(string)r["stage"];
                        if(stage=="syncing") {
                            string detail=r.ContainsKey("detail") ? (string)r["detail"] : "";
                            Stage.Text=detail=="upload" ? "正在上传房间与实景到 NAS" : detail=="download" ? "正在从 NAS 拉取房间与实景" : "正在比对家庭状态";
                        } else if(stage=="synced") {
                            break;
                        }
                    }
                }
            } catch(Exception ex) { End(); Resume(); Problem(ex.Message); return; }
            End();
            await PollLocalServerAsync();
            if(reloadAfter) await LoadRooms();
        }
        async void ReadUsb(object sender,RoutedEventArgs e)
        {
            UsbFiles.Children.Clear();
            Begin("正在读取 iPhone");
            try {
                using var engine=new Engine(new {action="usb-list"});
                var r=await engine.Read() ?? throw new IOException("未能读取手机，请检查 Apple 设备驱动。");
                foreach(string name in (System.Collections.IEnumerable)r["files"]) {
                    var row=Row(name,"导入  ›");
                    row.Click+=async (_,__)=>await ImportUsb(name);
                    UsbFiles.Children.Add(row);
                }
                ShowPane(Phone);
                if(UsbFiles.Children.Count==0) Problem("未找到扫描副本，请先在手机上导出。");
            } catch(Exception ex) { ShowPane(Phone); Problem(ex.Message); }
            finally { End(); }
        }
        async Task ImportUsb(string name)
        {
            Begin("正在复制扫描，请保持数据线连接");
            try {
                using var engine=new Engine(new {action="usb-import",name});
                var r=await engine.Read() ?? throw new IOException("导入未完成，请检查数据线。");
                ShowPane(Phone);
                Pick((string)r["path"],false);
                if(visible==Ready) {current.Name=name;Review();}
            } catch(Exception ex) { ShowPane(Phone);Problem(ex.Message); }
            finally { End(); }
        }
        async void Share(object sender,RoutedEventArgs e)
        {
            await StartSharingAsync(resetCode: false, interactive: true);
        }
        async void ResetCode(object sender,RoutedEventArgs e)
        {
            if(!Ask("更换配对码？","更换后需要用新配对码重新配对手机，既有家庭数据保留。")) return;
            await StartSharingAsync(resetCode: true, interactive: true);
        }
        async Task StartSharingAsync(bool resetCode, bool interactive)
        {
            if(busy) return;
            if(server!=null && !resetCode) {
                if(interactive) await LoadRooms();
                return;
            }
            if(resetCode && server!=null) {
                pollTimer.Stop();
                server.Dispose();
                server=null;
                bonjourActive=false;
            }
            if(interactive) Begin("正在开启共享");
            try {
                server=new Engine(new {action="share", reset_code=resetCode});
                var r=await server.Read() ?? throw new Exception("无法开启共享，请检查端口 8765 是否被占用。");
                phone.Token=(string)r["code"];
                int port=r.ContainsKey("port") ? Convert.ToInt32(r["port"]) : 8765;
                phone.Host=$"http://127.0.0.1:{port}";
                bonjourActive=r.ContainsKey("bonjour") && Convert.ToBoolean(r["bonjour"]);
                var addrs=((System.Collections.IEnumerable)r["addresses"]).Cast<string>().ToArray();
                string addrText=addrs.Length>0 ? string.Join("\n", addrs) : phone.Host;
                string autoHint=bonjourActive ? "已开启自动发现 · iPhone 打开 iRoom 即可发现本机\n" : "";
                PairInfo.Text=autoHint+addrText+"\n配对码  "+phone.Token;
                Sharing.Content="●  局域网已在线 · "+phone.Token;
                Sharing.Visibility=When(visible!=Working && visible!=Recent && (current!=phone || visible==Recent));
                pollTimer.Start();
            } catch(Exception ex) {
                server?.Dispose(); server=null; bonjourActive=false;
                if(interactive) { ShowPane(Phone); Problem(ex.Message); }
                return;
            } finally { if(interactive) End(); }
            if(interactive) await LoadRooms();
            else await PollLocalServerAsync();
        }
        async Task PollLocalServerAsync()
        {
            if(polling || server==null || string.IsNullOrEmpty(phone.Host) || string.IsNullOrEmpty(phone.Token)) return;
            polling=true;
            try {
                string host=phone.Host, token=phone.Token;
                var jsonText=await Task.Run(()=>{
                    try {
                        var req=(HttpWebRequest)WebRequest.Create(host+"/api/state");
                        req.Timeout=2000;
                        req.Headers["Authorization"]="Bearer "+token;
                        using var resp=(HttpWebResponse)req.GetResponse();
                        if(resp.StatusCode!=HttpStatusCode.OK) return null;
                        using var sr=new StreamReader(resp.GetResponseStream());
                        return sr.ReadToEnd();
                    } catch { return null; }
                });
                if(string.IsNullOrEmpty(jsonText)) return;
                var parsed=new JavaScriptSerializer().Deserialize<Json>(jsonText);
                int rev=Convert.ToInt32(parsed["revision"]);
                var all=ParseRooms(parsed);
                var trainable=all.Where(x=>x.ContainsKey("frames") && x["frames"]!=null).ToArray();
                bool changed=phone.Revision!=rev || phone.Rooms==null || phone.Rooms.Length!=trainable.Length || phone.AllRooms==null || phone.AllRooms.Length!=all.Length;
                if(changed) {
                    phone.Revision=rev;
                    phone.AllRooms=all;
                    phone.Rooms=trainable;
                    if(!busy && current==phone && (visible==Rooms || visible==Phone)) ListRooms();
                    if(!busy && visible==Result && current==local && current.Result!=null) {
                        bool published=(string)current.Result["stage"]=="published";
                        PushLocalBtn.Visibility=When(!published && phone.AllRooms!=null && phone.AllRooms.Length>0);
                    }
                }
            } finally { polling=false; }
        }
        void Logout(object sender,RoutedEventArgs e)
        {
            if(current==phone) {
                if(!Ask("关闭共享？","手机会断开连接。本机数据会保留，下次开启后可自动重连。")) return;
                pollTimer.Stop();
                server.Dispose(); server=null; bonjourActive=false; phone=current=new Selection(); PairInfo.Clear();
            } else { nas=current=new Selection(); Code.Clear(); }
            Resume();
        }
        async void Reload(object sender,RoutedEventArgs e) => await LoadRooms();
        async Task LoadRooms()
        {
            Begin("正在读取房间");
            try {
                using(var engine=new Engine(new {action="rooms",address=current.Host,code=current.Token})) {
                    var r=await engine.Read() ?? throw new Exception("没有收到家庭数据，请重试。");
                    current.Rooms=ParseRooms(r);
                    current.Revision=(int)r["revision"];
                }
                ListRooms();
            } catch(Exception ex) { Resume(); Problem(ex.Message); }
            finally { End(); }
        }
        internal static Json[] ParseRooms(Json r) => ((System.Collections.IEnumerable)r["rooms"]).Cast<Json>().ToArray();
        void ListRooms()
        {
            bool share=current==phone;
            RoomTitle.Text=share?"局域网手机与房间":"选择要重建的房间";
            PairHint.Text=share?(bonjourActive?"iPhone 打开 iRoom 即可自动发现并连接本机（支持多台 Studio / NAS 自动同步，不丢数据）。":"在 iPhone 上输入下方地址和配对码，同步后房间会自动出现。"):current.Host;
            PairInfo.Visibility=When(share);
            ResetCodeBtn.Visibility=When(share);
            SyncPeerBtn.Visibility=When(current==nas);
            Disconnect.Content=share?"关闭共享":"断开连接";
            RoomList.Children.Clear();
            if(!(current.Rooms?.Length>0))
                RoomList.Children.Add(new TextBlock{Text="还没有可重建的房间。请在手机扫描时开启高清实景。",Style=(Style)FindResource("Note")});
            else foreach(var r in current.Rooms) {
                var row=Row((string)r["name"],r["splat"]!=null?"已有实景  ›":"待重建  ›");
                row.Click+=(_,__)=>{current.Room=(string)r["id"]; current.Name=(string)r["name"]; current.Replace=r["splat"]!=null; Review();};
                RoomList.Children.Add(row);
            }
            ShowPane(Rooms);
        }
        static Button Row(string title,string detail)
        {
            var grid=new DockPanel{Width=424};
            var note=new TextBlock{Text=detail,Foreground=Brushes.SlateGray,FontSize=13};
            DockPanel.SetDock(note,Dock.Right); grid.Children.Add(note);
            grid.Children.Add(new TextBlock{Text=title,TextAlignment=TextAlignment.Left,TextWrapping=TextWrapping.NoWrap,
                TextTrimming=TextTrimming.CharacterEllipsis,Margin=new Thickness(0,0,16,0)});
            return new Button{Content=grid,Padding=new Thickness(12),HorizontalAlignment=HorizontalAlignment.Center};
        }
        async void Train(object sender,RoutedEventArgs e) => await Run(false);
        async void Confirm(object sender,RoutedEventArgs e)
        {
            if(Ask("发布到「"+current.Name+"」？",(current.Replace?"这会替换房间当前的实景。":"发布后，手机刷新即可查看。")+"\n"+current.Host))
                await Run(true);
        }
        void Cancel(object sender,RoutedEventArgs e)
        {
            cancelling=true;
            Stage.Text="正在取消重建";
            Stop.IsEnabled=false;
            active?.Stop();
        }
        void Advance(Json r)
        {
            if(cancelling) return;
            string stage=(string)r["stage"];
            if(stage=="folder") { current.Folder=(string)r["path"]; return; }
            Stage.Text=stage switch {
                "download"=>"正在下载扫描文件",
                "prepare"=>r.ContainsKey("message") && r["message"]!=null ? (string)r["message"] : "正在核对照片与标定",
                "train"=>"正在重建空间",
                "convert"=>"正在生成实景", "publishing"=>"正在发布并校验", _=>"正在准备扫描文件"
            };
            stats="";
            Progress.IsIndeterminate=true;
            if(stage=="prepare" && r.ContainsKey("progress") && r["progress"]!=null) {
                double ratio=Math.Max(0.0, Math.Min(1.0, Convert.ToDouble(r["progress"])));
                Progress.IsIndeterminate=false; Progress.Value=100*ratio;
                stats=$"准备 {ratio:P0}    ·    ";
            } else if(stage=="train" && r.ContainsKey("iteration")) {
                double totalSteps=r.ContainsKey("steps") ? Convert.ToDouble(r["steps"]) : Steps;
                double ratio=Math.Min(1.0, Convert.ToDouble(r["iteration"])/Math.Max(1.0, totalSteps));
                Progress.IsIndeterminate=false; Progress.Value=100*ratio;
                stats=$"最近进度 {ratio:P0}    ·    ";
            } else if(stage=="download" && r.ContainsKey("received")) {
                Progress.IsIndeterminate=false;
                Progress.Value=100*Convert.ToDouble(r["received"])/Convert.ToDouble(r["total"]);
                stats=$"{Progress.Value:N0}%    ·    ";
            }
            UpdateTime();
        }
        async Task Run(bool publish, bool restore=false)
        {
            if(busy) return;
            Begin(publish?"正在发布":restore?"正在检查结果":"正在准备重建",!publish && !restore);
            try {
                var request=new {action=publish?"publish":restore?"reopen":"train",address=current.Host,code=current.Token,
                    revision=current.Revision,room=current.Room,archive=current.Archive,steps=Steps,
                    folder=current.Folder,confirm=publish,replace=publish && current.Replace,
                    auto_publish=!publish && !restore && current!=local && AutoPublishBox.IsChecked==true};
                using(active=new Engine(request)) {
                    Json r;
                    while((r=await active.Read())!=null) {
                        string stage=(string)r["stage"];
                        if(stage=="cancelled") { Review(); Problem("已取消。已生成的文件保留在重建记录中。"); return; }
                        if(stage==(publish?"published":"complete")) { Finish(r);return; }
                        if(stage=="failed" || (publish && stage=="complete")) continue;
                        Advance(r);
                    }
                    throw new Exception("重建服务意外退出，请重新打开任务。");
                }
            } catch(Exception ex) { Resume(); Problem(ex.Message); }
            finally { End(); }
        }
        internal Task PreviewTask = Task.CompletedTask;
        async Task Preview(string folder)
        {
            Hint.Text="正在生成预览…";
            try {
                await Cloud.LoadFile(Path.Combine(folder,"room.splat"));
                if(current.Folder==folder) Hint.Text="点云预览   ·   拖动旋转，滚轮缩放";
            } catch(Exception ex) when (ex is IOException || ex is InvalidDataException || ex is UnauthorizedAccessException) {
                if(current.Folder==folder) Hint.Text="无法加载预览，请检查本机文件。";
            }
        }
        void Finish(Json r)
        {
            current.Result=r;
            if((string)r["stage"]=="published") current.Rooms=null;
            bool published=(string)r["stage"]=="published";
            Done.Text=published?"已发布到「"+current.Name+"」":"重建完成";
            Summary.Text=published?"在 iPhone 上刷新家庭数据即可查看。":current.Name+"   ·   已保存到这台电脑";
            Publish.Visibility=When(!published && current!=local);
            PushLocalBtn.Visibility=When(!published && current==local && phone.AllRooms!=null && phone.AllRooms.Length>0);

            ShowPane(Result);
            PreviewTask=Preview(current.Folder);
        }
        async void PushLocal(object sender,RoutedEventArgs e)
        {
            if(busy || string.IsNullOrEmpty(current.Folder)) return;
            await PollLocalServerAsync();
            var rooms=phone.AllRooms;
            if(rooms==null || rooms.Length==0) { Problem("尚未收到手机同步的房间。请先在 iPhone 上连接本机同步房间。"); return; }
            var dlg=new Window {
                Title="推送实景到手机房间", Width=380, SizeToContent=SizeToContent.Height,
                WindowStartupLocation=WindowStartupLocation.CenterOwner, Owner=this, ResizeMode=ResizeMode.NoResize,
                Background=Brushes.White
            };
            var sp=new StackPanel { Margin=new Thickness(20) };
            sp.Children.Add(new TextBlock { Text="选择目标手机房间：", FontWeight=FontWeights.SemiBold, TextAlignment=TextAlignment.Left, Margin=new Thickness(0,0,0,10) });
            var lb=new ListBox { MaxHeight=220, Margin=new Thickness(0,0,0,16) };
            foreach(var r in rooms) {
                bool hasSplat=r.ContainsKey("splat") && r["splat"]!=null;
                lb.Items.Add(new ListBoxItem { Content=(string)r["name"]+(hasSplat?" · 已有实景（将替换）":""), Tag=r });
            }
            lb.SelectedIndex=0;
            sp.Children.Add(lb);
            var btns=new StackPanel { Orientation=Orientation.Horizontal, HorizontalAlignment=HorizontalAlignment.Right };
            var cancel=new Button { Content="取消", Margin=new Thickness(0,0,8,0) };
            cancel.Click+=(_,__)=>{ dlg.DialogResult=false; dlg.Close(); };
            var ok=new Button { Content="确认推送", Style=(Style)FindResource("Primary"), MinWidth=100, Height=36, Margin=new Thickness(0) };
            ok.Click+=(_,__)=>{ dlg.DialogResult=true; dlg.Close(); };
            btns.Children.Add(cancel); btns.Children.Add(ok);
            sp.Children.Add(btns);
            dlg.Content=sp;
            if(dlg.ShowDialog()!=true || lb.SelectedItem is not ListBoxItem chosen) return;
            var targetRoom=(Json)chosen.Tag;
            bool replace=targetRoom.ContainsKey("splat") && targetRoom["splat"]!=null;
            Begin("正在推送到手机房间");
            try {
                using var engine=new Engine(new {
                    action="publish-local", address=phone.Host, code=phone.Token,
                    room=(string)targetRoom["id"], revision=phone.Revision,
                    folder=current.Folder, confirm=true, replace
                });
                Json r;
                while((r=await engine.Read())!=null) {
                    if((string)r["stage"]=="published") { Finish(r); return; }
                    Advance(r);
                }
                throw new Exception("推送服务意外退出，请重试。");
            } catch(Exception ex) { Resume(); Problem(ex.Message); }
            finally { End(); }
        }
        async void Reopen(object sender,RoutedEventArgs e)
        {
            var dialog=new OpenFileDialog{InitialDirectory=Runs,Filter="重建任务|job.json"};
            if(dialog.ShowDialog(this)!=true) return;
            current.Folder=Path.GetDirectoryName(dialog.FileName);
            await Run(false,true);
        }
        Selection previous;
        void History(object sender,RoutedEventArgs e)
        {
            JobList.Children.Clear();
            foreach(string dir in Directory.GetDirectories(Runs).OrderByDescending(x=>x).Take(20)) {
                try {
                    var r=new JavaScriptSerializer().Deserialize<Json>(File.ReadAllText(Path.Combine(dir,"job.json")));
                    var state=(string)r["stage"] switch {"complete"=>"已完成","published"=>"已发布","cancelled"=>"已取消",_=>"未完成"};
                    var name=r.ContainsKey("name")?(string)r["name"]:"本机重建";
                    var row=Row(name,$"{Directory.GetCreationTime(dir):MM/dd HH:mm}   ·   {state}   ›");
                    row.Click+=(_,__)=>{
                        if(!File.Exists(Path.Combine(dir,"room.splat"))) {OpenFolder(dir);return;}
                        previous=current;
                        current=new Selection{Name=name,Folder=dir};
                        Finish(r);
                        Publish.Visibility=Visibility.Collapsed;
                        Sources.Visibility=Past.Visibility=Sharing.Visibility=Visibility.Collapsed;
                    };
                    JobList.Children.Add(row);
                } catch(Exception ex) when (ex is IOException || ex is ArgumentException || ex is InvalidOperationException || ex is System.Collections.Generic.KeyNotFoundException) { }
            }
            if(JobList.Children.Count==0) JobList.Children.Add(new TextBlock{Text="还没有重建记录",Margin=new Thickness(0,40,0,40)});
            ShowPane(Recent);
        }
        void Walk(object sender,RoutedEventArgs e)
        {
            var viewer=new WalkWindow(current.Folder){Owner=this};
            viewer.ShowDialog();
        }
        void Open(object sender,RoutedEventArgs e) => OpenFolder(visible==Recent?Runs:current.Folder);
        void OpenFolder(string path)
        {
            if(!Directory.Exists(path)) { Problem("任务目录已移动或删除。");return; }
            try { Process.Start(new ProcessStartInfo(path){UseShellExecute=true}); }
            catch(Win32Exception ex) { Problem(ex.Message); }
        }
        void ClosingWindow(object sender,CancelEventArgs e)
        {
            if(busy) { e.Cancel=true; MessageBox.Show(this,"请先取消重建或等待当前操作完成。"); return; }
            pollTimer.Stop();
            server?.Dispose();
        }
    }
}
