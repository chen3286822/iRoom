using System;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using Json = System.Collections.Generic.Dictionary<string, object>;

namespace Studio
{
    // Use a private pipe for every request. Pairing details never enter the command line.
    internal sealed class Engine : IDisposable
    {
        private readonly Process process;
        private readonly JavaScriptSerializer codec = new JavaScriptSerializer();
        public Engine(object request)
        {
            var exe = Path.Combine(AppDomain.CurrentDomain.BaseDirectory,"StudioCore","StudioCore.exe");
            process = Process.Start(new ProcessStartInfo(exe) {
                CreateNoWindow=true, UseShellExecute=false, RedirectStandardInput=true,
                RedirectStandardOutput=true, RedirectStandardError=true
            });
            process.BeginErrorReadLine();
            var data = System.Text.Encoding.UTF8.GetBytes(codec.Serialize(request)+"\n");
            process.StandardInput.BaseStream.Write(data,0,data.Length);
            process.StandardInput.BaseStream.Flush();
        }

        public async Task<Json> Read()
        {
            var line = await process.StandardOutput.ReadLineAsync();
            if (line == null) return null;
            var value = codec.Deserialize<Json>(line);
            if ((string)value["stage"] == "error")
                throw new InvalidOperationException((string)value["message"]);
            return value;
        }
        public void Stop()
        {
            try { process.StandardInput.Close(); }
            catch (IOException) { }
        }
        public void Dispose() { Stop(); process.Dispose(); }
    }
}
