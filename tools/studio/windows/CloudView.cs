using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace Studio
{
    // A bounded preview of the actual IRGS centers, not a full Gaussian renderer.
    public sealed class CloudView : Image
    {
        const int W=1060,H=432;
        struct Sample { public double X,Y,Z; public int Color; }
        readonly WriteableBitmap bitmap=new WriteableBitmap(W,H,96,96,PixelFormats.Bgr32,null);
        readonly int[] rgb=new int[W*H];
        readonly double[] depth=new double[W*H];
        Sample[] points;
        Point last;
        double yaw, pitch, zoom;
        int generation;
        public CloudView()
        {
            Source=bitmap;
            Cursor=Cursors.Hand;
            MouseLeftButtonDown+=(_,e)=>{ last=e.GetPosition(this); CaptureMouse(); };
            MouseLeftButtonUp+=(_,e)=>ReleaseMouseCapture();
            MouseMove+=(_,e)=>{
                if(!IsMouseCaptured)return;
                var pos=e.GetPosition(this);
                yaw+=(pos.X-last.X)*.012;
                pitch=Math.Min(1.55,Math.Max(-1.55,pitch+(pos.Y-last.Y)*.01));
                last=pos;
                Draw();
            };
            MouseWheel+=(_,e)=>{ zoom=Math.Max(.35,Math.Min(6,zoom*Math.Pow(1.15,e.Delta/120.0))); Draw(); e.Handled=true; };
        }

        static Sample[] Read(string file)
        {
            using var input=new FileStream(file,FileMode.Open,FileAccess.Read,FileShare.Read,65536);
            using var reader=new BinaryReader(input);
            if(reader.ReadUInt32()!=0x53475249) throw new InvalidDataException();
            int version=reader.ReadInt32();
            int count=reader.ReadInt32();
            int size;
            long expectedLen;
            if(version==1 || version==2) {
                size=version==1 ? 32 : 128;
                expectedLen=32L+count*(long)size;
            } else if(version==3) {
                int texRes=reader.ReadInt32();
                int flags=reader.ReadInt32();
                if((texRes!=0 && texRes!=4 && texRes!=8 && texRes!=16) || (flags & ~1)!=0) throw new InvalidDataException();
                size=(flags & 1)!=0 ? 128 : 32;
                long raw=32L+count*(long)size+count*(long)texRes*texRes*3L;
                long rem=raw%32L;
                expectedLen=rem==0 ? raw : raw+(32L-rem);
            } else {
                throw new InvalidDataException();
            }
            if(count<1 || input.Length!=expectedLen || input.Length>268435456) throw new InvalidDataException();
            int n=Math.Min(count,95000);
            var data=new Sample[n];
            // Read sequentially in 1 MiB chunks. Seeking twice per sample is
            // expensive for large models on external drives.
            input.Position=32;
            int batch=1048576/size;
            var buffer=new byte[batch*size];
            int iSample=0;
            for(int first=0; first<count; first+=batch) {
                int end=Math.Min(first+batch,count);
                int length=(end-first)*size;
                for(int done=0;done<length;) {
                    int got=input.Read(buffer,done,length-done);
                    if(got==0) throw new EndOfStreamException();
                    done+=got;
                }
                while(iSample<n) {
                    int vertex=(int)(iSample*(long)count/n);
                    if(vertex>=end) break;
                    int i=(vertex-first)*size;
                    data[iSample++]=new Sample {
                        X=BitConverter.ToSingle(buffer,i), Y=BitConverter.ToSingle(buffer,i+4),
                        Z=BitConverter.ToSingle(buffer,i+8),
                        Color=buffer[i+28]<<16 | buffer[i+29]<<8 | buffer[i+30]
                    };
                }
            }
            double Range(Func<Sample,double> axis,out double center)
            {
                var sorted=data.Select(axis).OrderBy(x=>x).ToArray();
                var a=sorted[n/50]; var b=sorted[n-1-n/50];
                center=(a+b)*.5; return b-a;
            }
            var dx=Range(p=>p.X,out double cx);
            var dy=Range(p=>p.Y,out double cy);
            var dz=Range(p=>p.Z,out double cz);
            double scale=Math.Min(W*.74/Math.Max(.01,dx+dz*.35),H*.84/Math.Max(.01,dy+dz*.34));
            for(int i=0;i<n;i++) {
                data[i].X=(data[i].X-cx)*scale;
                data[i].Y=(data[i].Y-cy)*scale;
                data[i].Z=(data[i].Z-cz)*scale;
            }
            return data;
        }
        public async Task LoadFile(string path)
        {
            int id=++generation;
            points=null; Source=null;
            var data=await Task.Run(()=>Read(path));
            if(id!=generation)return;
            points=data; Source=bitmap; yaw=-.38; pitch=.31; zoom=1; Draw();
        }
        void Draw()
        {
            if(points==null)return;
            double a=Math.Cos(yaw), b=Math.Sin(yaw), c=Math.Cos(pitch), d=Math.Sin(pitch);
            for(int k=0;k<rgb.Length;k++) { rgb[k]=0x142329; depth[k]=double.NegativeInfinity; }
            int r=points.Length<5000?4:2;
            foreach(var p in points) {
                double z=p.Z*a-p.X*b;
                int x=(int)(W*.5+zoom*(p.X*a+p.Z*b)), y=(int)(H*.5-zoom*(p.Y*c-z*d));
                if(x<r || x>=W-r || y<r || y>=H-r)continue;
                double distance=z*c+p.Y*d;
                for(int j=-r;j<=r;j++) for(int i=-r;i<=r;i++) {
                    if(i*i+j*j>r*r) continue;
                    int k=(y+j)*W+x+i;
                    if(distance<=depth[k])continue;
                    depth[k]=distance; rgb[k]=p.Color;
                }
            }
            bitmap.WritePixels(new Int32Rect(0,0,W,H),rgb,W*4,0);
        }
    }
}
