using System;
using System.Windows;
using System.Windows.Media;

namespace Studio
{
    // Isometric cutaway in room coordinates. Render once at the display's DPI.
    public sealed class RoomArt : FrameworkElement
    {
        DrawingContext dc;
        Random rng;
        static Brush Ink(string hex) => new SolidColorBrush((Color)ColorConverter.ConvertFromString("#" + hex));
        static Point P(double x, double y, double z) => new Point(171 + (x-y)*26, 114 + (x+y)*12 - z*29);
        void Face(string color, params Point[] p)
        {
            var g = new StreamGeometry();
            using (var c = g.Open()) {
                c.BeginFigure(p[0], true, true);
                for (int i=1; i<p.Length; i++) c.LineTo(p[i],true,false);
            }
            dc.DrawGeometry(Ink(color),null,g);
        }
        void Line(string hex, double width, Point a, Point b) => dc.DrawLine(new Pen(Ink(hex),width), a,b);
        void Box(double x,double y,double z,double w,double d,double h,string top,string left,string right)
        {
            var a=P(x,y,z+h); var b=P(x+w,y,z+h); var c=P(x+w,y+d,z+h); var e=P(x,y+d,z+h);
            Face(left,e,c,P(x+w,y+d,z),P(x,y+d,z));
            Face(right,b,c,P(x+w,y+d,z),P(x+w,y,z));
            Face(top,a,b,c,e);
        }
        void Dot(Point p, Brush brush, double r) => dc.DrawEllipse(brush,null,p,r,r);
        protected override void OnRender(DrawingContext ctx)
        {
            dc=ctx; rng=new Random(21);
            dc.PushTransform(new ScaleTransform(ActualWidth/342,ActualHeight/252));
            for(int i=-2;i<=12;i++) {
                Line("306DB3AE",.6,P(i*.5,-.8,0),P(i*.5,5.7,0));
                Line("306DB3AE",.6,P(-.8,i*.5,0),P(5.7,i*.5,0));
            }
            Box(0,0,-.24,5,5,.24,"F9E9CC","CBAF91","B09579");
            for(int i=1;i<13;i++) Line("CCD4BFA0",.65,P(0,i*.38,0),P(5,i*.38,0));
            Box(0,0,0,.16,5,3.5,"FFFFFF","ACCCC6","D1E5DF");
            Box(.16,0,0,4.84,.16,3.5,"FFFFFF","EEF6EE","98C4BC");
            // Two tall windows with transoms.
            for(int i=0;i<2;i++) {
                double y=1.68+i*1.3;
                Box(.16,y,.55,.055,1.22,2.5,"FFFFFF","FFFFFF","FCFFFC");
                Box(.22,y+.065,.65,.01,1.09,2.28,"FFFFFF","FFFFFF","A9DAD9");
                Box(.24,y,2.22,.025,1.22,.065,"FFFFFF","FFFFFF","FFFFFF");
                Face("89FFFFFF",P(.24,y+.08,2.9),P(.24,y+.8,2.9),P(.24,y+.08,1.45));
                Face("64FFFFFF",P(.25,y+.02,.01),P(.25,y+1.1,.01),P(3.25,y+1.5,.01),P(3.25,y+.42,.01));
            }
            Box(.7,1.6,.012,3.55,2.65,.035,"EEEDE3","D7CBB8","D7CBB8");
            for (int i=0;i<3;i++) Line("92C4C3AC",1.1,P(.8,3.91+i*.09,.06),P(4.15,3.91+i*.09,.06));
            Box(1.65,.17,1.87,1.75,.08,1.23,"B19570","B19570","977858");
            Box(1.72,.252,1.94,1.61,.015,1.09,"FFFFFF","FFF8E6","FFFFFF");
            Dot(P(2.75,.28,2.65),Ink("F0B570"),6);
            Face("61A696",P(1.8,.29,2.03),P(2.38,.29,2.64),P(3.26,.29,2.03));
            Face("286F69",P(2.4,.3,2.03),P(2.94,.3,2.48),P(3.26,.3,2.03));
            Box(.82,.57,.08,3.43,1.38,.43,"73B6A6","307971","255F5A");
            Box(.82,.48,.49,3.43,.36,.9,"91D2C0","60A898","307972");
            for(int i=0;i<3;i++) {
                Box(1.1+i*.97,.84,.54,.93,.3,.72,"94D0B9","75BBA9","529B8D");
                Box(1.1+i*.97,1.14,.49,.93,.81,.25,"A1D5C0","65AA99","4D9584");
            }
            foreach(double x in new[]{.77,3.99}) Box(x,.66,.48,.32,1.35,.54,"88C8B5","529D8E","3A8175");
            Box(1.28,1.13,.76,.57,.25,.55,"FFF1CD","EFAF71","CA8556");
            Box(3.27,1.14,.76,.55,.25,.5,"FFF7E4","FFF0D4","E4DAC0");
            foreach(double x in new[]{1.98,3.25}) foreach(double y in new[]{2.72,3.32})
                Box(x,y,.06,.085,.085,.48,"98765B","855E44","815C42");
            Box(1.82,2.6,.54,1.7,.94,.105,"F1C893","CF9865","B27B52");
            Box(2.08,2.84,.65,.51,.37,.07,"486F70","F8F4E6","406969");
            Box(2.16,2.84,.72,.44,.3,.04,"FFFAED","E6DDD0","D0C8A6");
            Box(3.02,2.93,.65,.19,.19,.2,"FAF9E7","F3F3DA","C5C3A9");
            Box(.62,3.76,.05,.53,.53,.61,"A58060","FFFAE5","DAC9B3");
            var leaf=new[]{"3D8262","77AC71","569E82","247365"};
            for(int i=0;i<19;i++) {
                double x=.9+rng.NextDouble()-.5, y=4+rng.NextDouble()-.5, z=1+rng.NextDouble();
                var p=P(x,y,z);
                Line("457A55",1,P(.9,4,.65),p);
                dc.PushTransform(new RotateTransform(i*61,p.X,p.Y));
                dc.DrawEllipse(Ink(leaf[i%4]),null,p,4,10);
                dc.Pop();
            }
            // A slice of the wall dissolves into a scan grid.
            var teal=Ink("378A85"); var mint=Ink("7DBFB1");
            for(int i=0;i<530;i++) {
                double x=3.68+rng.NextDouble()*2, z=rng.NextDouble()*3.65;
                var p=P(x,.2+rng.NextDouble()*.36,z);
                Dot(p,i%3==0?teal:mint,.36+rng.NextDouble()*.74);
            }
            Line("478E8A",1,P(5,0,3.5),P(5,0,0));
            dc.Pop();
            dc=null;
        }
    }
}
