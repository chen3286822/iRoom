using System;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace Studio
{
    public partial class MainWindow
    {
        // Render the actual controls for visual regression without capturing the desktop.
        void CheckUi(string folder)
        {
            Directory.CreateDirectory(folder);
            void Save(string name) => Snapshot(folder,name);
            var json = new System.Web.Script.Serialization.JavaScriptSerializer();
            var parsed = json.Deserialize<System.Collections.Generic.Dictionary<string,object>>(
                @"{""rooms"":[{""name"":""客厅"",""id"":""one"",""splat"":null}],""revision"":1}");
            if((string)ParseRooms(parsed)[0]["name"]!="客厅") throw new Exception("Invalid room list");
            SelectSources(Save);
            Width=MinWidth;
            Height=MinHeight;
            Page.Measure(new Size(620,465));
            Page.Arrange(new Rect(0,0,620,465));
            Details(null,null);
            Page.UpdateLayout();
            if(!StartButton.IsVisible || StartButton.TranslatePoint(new Point(0,StartButton.ActualHeight),Page).Y>Page.ActualHeight)
                throw new Exception("Start action outside the window");
            Save("compact-options");
            Back(null,null);
            Page.UpdateLayout();
            if(Scroll.ScrollableWidth>0 || Sources.ActualWidth<425) throw new Exception("Narrow window");
            Save("compact");
        }
        void Snapshot(string folder,string name)
            {
                Page.UpdateLayout();
                const double scale=1.5;
                var bitmap=new RenderTargetBitmap((int)Math.Ceiling(Page.ActualWidth*scale),
                    (int)Math.Ceiling(Page.ActualHeight*scale),96*scale,96*scale,PixelFormats.Pbgra32);
                bitmap.Render(Page);
                var png=new PngBitmapEncoder();
                png.Frames.Add(BitmapFrame.Create(bitmap));
                using(var output=File.Create(Path.Combine(folder,name+".png"))) png.Save(output);
            }
        void SelectSources(Action<string> Snapshot)
        {
            void Select(RadioButton tab, StackPanel pane)
            {
                tab.IsChecked=true; Switch(tab,null); Page.UpdateLayout();
                if(visible!=pane) throw new Exception("Wrong source");
                double? top=null;
                foreach(var radio in new[]{FileTab,NasTab,PhoneTab}) {
                    var y=radio.TranslatePoint(new Point(),Page).Y;
                    if(top.HasValue && Math.Abs(top.Value-y)>0.1 || Math.Abs(radio.ActualHeight-36)>1)
                        throw new Exception("Source alignment");
                    top=y;
                }
            }
            Select(FileTab,Import);
            Snapshot("home");
            Select(NasTab,Connect);
            Address.Text="http://192.168.1.10:8765";
            Snapshot("nas");
            Select(PhoneTab,Phone);
            Snapshot("phone");
            Select(NasTab,Connect);
            if(Address.Text!="http://192.168.1.10:8765") throw new Exception("Address lost");
            Select(FileTab,Import);
            Sample(null,null);
            if(Steps!=100 || visible!=Ready) throw new Exception("Sample selection");
            Snapshot("review");
            Details(null,null); Snapshot("options");
            Select(NasTab,Connect);
            Select(FileTab,Ready);
            if(Steps!=100) throw new Exception("Quality lost");
            History(null,null); Back(null,null);
            if(visible!=Ready) throw new Exception("Back state");
        }
    }
}
