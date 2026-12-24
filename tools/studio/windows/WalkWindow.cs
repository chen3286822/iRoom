using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.Wpf;
using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using System.Windows;

namespace Studio
{
    // In-memory origin, no listening socket or filesystem directory mapping.
    internal sealed class WalkWindow : Window
    {
        const string Origin="https://walk.iroom.invalid/";
        readonly WebView2 view=new WebView2();
        readonly string folder;
        readonly TaskCompletionSource<bool> rendered=new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        bool closed,testing;
        public WalkWindow(string path, bool test=false)
        {
            testing=test;
            folder=path;
            Title="实景漫游 · iRoom Studio";
            Width=Math.Min(1180,SystemParameters.WorkArea.Width-20);
            Height=Math.Min(800,SystemParameters.WorkArea.Height-24);
            MinHeight=400; MinWidth=560;
            WindowStartupLocation=WindowStartupLocation.CenterOwner;
            Content=view;
            Loaded+=Initialize;
            Closed+=(_,__)=>{closed=true; rendered.TrySetResult(false);view.Dispose();};
        }
        async void Initialize(object sender,RoutedEventArgs e)
        {
            try {
                if(!File.Exists(Path.Combine(folder,"room.splat")))throw new IOException("模型文件已移除。");
                var profile=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"iRoomStudio","WebView");
                var env=await CoreWebView2Environment.CreateAsync(null,profile);
                if(closed)return;
                await view.EnsureCoreWebView2Async(env);
                if(closed)return;
                var web=view.CoreWebView2;
                web.Settings.AreDevToolsEnabled=false;
                web.Settings.AreDefaultContextMenusEnabled=false;
                web.Settings.IsZoomControlEnabled=false;
                web.Settings.AreHostObjectsAllowed=false;
                web.NavigationStarting+=(_,a)=>a.Cancel=a.Uri!=Origin+"studio-walk.html";
                web.NewWindowRequested+=(_,a)=>a.Handled=true;
                web.AddWebResourceRequestedFilter("*",CoreWebView2WebResourceContext.All);
                web.WebResourceRequested+=Resource;
                web.WebMessageReceived+=(_,a)=>{
                    if(a.Source!=Origin+"studio-walk.html")return;
                    switch(a.TryGetWebMessageAsString()) {
                        case "ready": rendered.TrySetResult(true);break;
                        case "failed": rendered.TrySetResult(false);break;
                        case "exit": Close();break;
                        case "fullscreen":
                            bool full=WindowStyle==WindowStyle.None;
                            WindowState=WindowState.Normal;
                            WindowStyle=full?WindowStyle.SingleBorderWindow:WindowStyle.None;
                            if(!full)WindowState=WindowState.Maximized;
                            web.PostWebMessageAsJson(full?"false":"true");
                            break;
                    }
                };
                web.Navigate(Origin+"studio-walk.html");
                view.Focus();
            } catch(Exception ex) {
                if(closed)return;
                if(!testing) MessageBox.Show(this,ex is WebView2RuntimeNotFoundException?
                    "请安装 Microsoft Edge WebView2 运行时后再进入漫游。":ex.Message,"无法打开漫游");
                Close();
            }
        }
        void Resource(object sender,CoreWebView2WebResourceRequestedEventArgs e)
        {
            var env=view.CoreWebView2.Environment;
            var web=Path.Combine(AppDomain.CurrentDomain.BaseDirectory,"StudioCore","_internal","web");
            string path=null,type="application/octet-stream";
            switch(e.Request.Uri) {
                case Origin+"studio-walk.html":path=Path.Combine(web,"studio-walk.html");type="text/html; charset=utf-8";break;
                case Origin+"studio-walk.js":path=Path.Combine(web,"studio-walk.js");type="text/javascript";break;
                case Origin+"splat.js":path=Path.Combine(web,"splat.js");type="text/javascript";break;
                case Origin+"pose.json":path=Path.Combine(folder,"dataset","transforms.json");type="application/json";break;
                case Origin+"room.splat":path=Path.Combine(folder,"room.splat");break;
            }
            if(path!=null && File.Exists(path)) {
                try {
                    e.Response=env.CreateWebResourceResponse(File.OpenRead(path),200,"OK",
                        "Content-Type: "+type+"\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff");
                    return;
                } catch(IOException) {} catch(UnauthorizedAccessException) {}
            }
            e.Response=env.CreateWebResourceResponse(null,404,"Not Found","Cache-Control: no-store");
        }
        internal async Task Check(string screenshot)
        {
            ShowActivated=false;
            ShowInTaskbar=false;
            Left=-15000;Top=-15000;
            WindowStartupLocation=WindowStartupLocation.Manual;
            Show();
            try {
                if(await Task.WhenAny(rendered.Task,Task.Delay(20000))!=rendered.Task || !await rendered.Task)
                    throw new Exception("Walkthrough did not render");
                await Task.Delay(350);
                var web=view.CoreWebView2;
                async Task<byte[]> Capture() {
                    using var file=new MemoryStream();
                    await web.CapturePreviewAsync(CoreWebView2CapturePreviewImageFormat.Png,file);
                    return file.ToArray();
                }
                var initial=await Capture();
                File.WriteAllBytes(screenshot,initial);
                await web.ExecuteScriptAsync("window.dispatchEvent(new KeyboardEvent('keydown',{code:'ArrowUp'}))");
                await Task.Delay(420);
                await web.ExecuteScriptAsync("window.dispatchEvent(new KeyboardEvent('keyup',{code:'ArrowUp'}))");
                await Task.Delay(200);
                if(initial.SequenceEqual(await Capture())) throw new Exception("Walkthrough did not move");
                await web.ExecuteScriptAsync("document.querySelector('#reset').click()");
                await Task.Delay(350);
                if(!initial.SequenceEqual(await Capture())) throw new Exception("Walkthrough did not reset");
            } finally {if(!closed)Close();}
        }
    }
}
