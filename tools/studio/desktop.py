"""Thin Tk frontend. Training, HTTP and publication live in core."""

import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from tools.studio.core import (
    Cancelled,
    Client,
    Job,
    LocalServer,
    Source,
    bundled_brush,
    data_dir,
    process_options,
)

STAGES = {
    "ready": "准备任务",
    "copy": "复制采集包",
    "download": "下载并校验采集包",
    "prepare": "核对相机和照片",
    "train": "GPU 训练中",
    "convert": "转换并校验模型",
    "complete": "重建完成",
    "publishing": "上传、回读并核对家庭版本",
    "published": "已发布，手机可刷新",
    "cancelled": "已取消",
    "failed": "任务未完成",
}


def hardware():
    try:
        return (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                text=True,
                timeout=3,
                **process_options(),
            )
            .strip()
            .splitlines()[0]
        )
    except (OSError, subprocess.SubprocessError, IndexError):
        return "Apple Metal" if sys.platform == "darwin" else "由 Brush 自动选择 GPU"


class Desktop:
    def __init__(self, root):
        self.root = root
        root.title("iRoom Studio")
        root.minsize(740, 570)
        root.geometry("800x630")
        root.configure(bg="#f0f5f4")
        self.runs = data_dir() / "runs"
        self.runs.mkdir(parents=True, exist_ok=True)
        self.busy = False
        self.server = self.job = self.client = self.archive = None
        self.events = queue.Queue()
        self.rooms = []
        self.steps = tk.StringVar(value="30000")
        self.address = tk.StringVar(value="http://")
        self.token = tk.StringVar()
        self.message = tk.StringVar(value="选择 iPhone 导出的 .iroomscan，或连接家庭服务。")
        self.progress = tk.StringVar()
        self.local = tk.StringVar(value="局域网共享默认关闭。开启后可从手机配对并同步扫描。")
        self.font = "Microsoft YaHei UI" if os.name == "nt" else "PingFang SC"
        root.option_add("*Font", (self.font, 10))
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", font=(self.font, 10), background="white", foreground="#183b3b")
        style.configure("TButton", padding=(13, 7), background="#e8f0ef", borderwidth=0)
        style.map("TButton", background=[("active", "#d5e6e3")])
        style.configure("Go.TButton", background="#066c60", foreground="white", padding=(18, 10))
        style.map(
            "Go.TButton",
            background=[("disabled", "#ccd9d6"), ("active", "#005448")],
            foreground=[("disabled", "#58726f")],
        )
        style.configure("TNotebook.Tab", padding=(19, 9))
        style.map("TNotebook.Tab", background=[("selected", "#ffffff")], foreground=[("selected", "#00685e")])
        style.configure("TProgressbar", background="#068a78", troughcolor="#e3eeec")
        header = tk.Frame(root, bg="#113d3a", padx=26, pady=17)
        header.pack(fill="x")
        tk.Label(header, text="iRoom  Studio", bg="#113d3a", fg="white", font=(self.font, 19, "bold")).pack(
            side="left"
        )
        tk.Label(header, text=hardware(), bg="#113d3a", fg="#bee8df").pack(side="right")
        tabs = self.tabs = ttk.Notebook(root)
        tabs.pack(fill="x", padx=24, pady=(19, 0))
        file, nas, local = [ttk.Frame(tabs, padding=16) for _ in range(3)]
        for pane, name in zip((file, nas, local), ("本地文件", "云端", "连接iPhone")):
            tabs.add(pane, text=name)
        self.path = tk.StringVar(value="尚未选择采集包")
        ttk.Button(file, text="选择 .iroomscan", command=self.choose).pack(side="left")
        ttk.Label(file, textvariable=self.path, wraplength=450).pack(side="left", padx=15)
        row = self.connection = ttk.Frame(nas)
        row.pack(fill="x")
        ttk.Label(row, text="服务地址").pack(side="left")
        ttk.Entry(row, textvariable=self.address, width=29).pack(side="left", padx=8, fill="x", expand=True)
        ttk.Label(row, text="配对码").pack(side="left")
        ttk.Entry(row, show="●", textvariable=self.token, width=13).pack(side="left", padx=8)
        ttk.Button(row, text="连接 / 刷新", command=self.connect).pack(side="left")
        ttk.Label(nas, text="仅连接可信网络。HTTP 未加密，配对码只保留在本次会话。").pack(
            anchor="w", pady=(8, 0)
        )
        self.share = ttk.Button(local, text="开启局域网共享", command=self.toggle)
        self.share.pack(side="left")
        ttk.Button(local, text="刷新", command=self.refresh_local).pack(side="right")
        ttk.Label(local, textvariable=self.local, wraplength=405).pack(side="left", padx=12)
        body = ttk.Frame(root, padding=20)
        body.pack(fill="both", expand=True, padx=24, pady=(12, 20))
        line = ttk.Frame(body)
        line.pack(fill="x")
        ttk.Label(line, text="房间").pack(side="left")
        self.room = ttk.Combobox(line, state="readonly", width=35)
        self.room.pack(side="left", padx=(10, 20), fill="x", expand=True)
        ttk.Label(line, text="训练步数").pack(side="left")
        self.count = ttk.Combobox(
            line,
            state="readonly",
            textvariable=self.steps,
            values=("100", "5000", "15000", "30000", "60000"),
            width=9,
        )
        self.count.pack(side="left", padx=(10, 0))
        self.space = tk.StringVar()
        ttk.Label(body, textvariable=self.space, foreground="#53716e").pack(anchor="w", pady=(14, 19))
        ttk.Separator(body).pack(fill="x")
        ttk.Label(body, textvariable=self.message, font=(self.font, 13, "bold"), wraplength=665).pack(
            anchor="w", pady=(17, 8)
        )
        ttk.Label(body, textvariable=self.progress, foreground="#53716e", wraplength=665).pack(anchor="w")
        self.bar = ttk.Progressbar(body, maximum=100)
        self.bar.pack(fill="x", pady=(15, 12))
        buttons = ttk.Frame(body)
        buttons.pack(side="bottom", fill="x", pady=4)
        self.start = ttk.Button(buttons, text="开始高清重建", style="Go.TButton", command=self.train)
        self.start.pack(side="left")
        self.cancel = ttk.Button(buttons, text="取消训练", command=self.stop, state="disabled")
        self.cancel.pack(side="left", padx=9)
        self.publish = ttk.Button(buttons, text="发布到房间", command=self.confirm, state="disabled")
        self.publish.pack(side="right")
        self.restore = ttk.Button(buttons, text="载入任务", command=self.reopen)
        self.restore.pack(side="right", padx=(0, 8))
        ttk.Button(buttons, text="打开输出目录", command=self.open_dir).pack(side="right", padx=9)
        tabs.bind("<<NotebookTabChanged>>", self.reset)
        self.address.trace_add("write", self.reset)
        self.token.trace_add("write", self.reset)
        self.room.bind("<<ComboboxSelected>>", self.detach)
        self.reset()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(100, self.poll)

    def detach(self, *_):
        self.publish.configure(state="disabled")
        if not self.busy:
            self.job = None
            self.progress.set("")
            self.bar.configure(value=0)
            self.message.set("训练结果保存在本机，发布前需要确认。")

    def reset(self, *_):
        self.detach()
        self.client = None
        self.rooms = []
        self.room.set("整个采集包" if self.tabs.index("current") == 0 else "连接服务后选择有采集包的房间")
        self.room.configure(values=())
        self.space.set(
            f"原始位姿   ·   SH3   ·   种子 42   ·   IRGS v2   ·   可用空间 {shutil.disk_usage(self.runs).free / 1024**3:.1f} GiB"
        )

    def choose(self):
        if self.busy:
            return
        name = filedialog.askopenfilename(filetypes=[("iRoom 采集包", "*.iroomscan")])
        if name:
            self.detach()
            self.archive = Path(name)
            self.path.set(self.archive.name)

    def toggle(self):
        if self.busy:
            return
        if self.server:
            self.server.close()
            self.server = None
            self.share.configure(text="开启局域网共享")
            self.local.set("已关闭共享，本机家庭数据保留。")
            self.reset()
        elif messagebox.askyesno(
            "开启共享", "允许可信局域网内持有配对码的设备读写本机家庭？HTTP 传输未加密。"
        ):
            try:
                self.server = LocalServer(data_dir() / "home", share=True)
                ips = socket.gethostbyname_ex(socket.gethostname())[2]
                self.local.set(
                    "  ".join(f"http://{ip}:8765" for ip in ips[:3]) + "\n配对码  " + self.server.code
                )
                self.share.configure(text="关闭共享")
                self.refresh_local()
            except OSError as error:
                messagebox.showerror("共享失败", str(error))

    def refresh_local(self):
        if self.server and not self.busy:
            self.load(self.server.client)

    def connect(self):
        if self.busy:
            return
        try:
            self.load(Client(self.address.get().strip(), self.token.get().strip()))
        except ValueError as error:
            messagebox.showerror("地址或配对码不完整", str(error))

    def load(self, client):
        self.reset()
        self.message.set("正在读取家庭…")
        self.client = client
        self.launch(lambda: (client, client.state()))

    def train(self):
        if self.busy:
            return
        try:
            if self.tabs.index("current") == 0:
                if not self.archive:
                    self.choose()
                if not self.archive:
                    return
                source = Source(archive=self.archive)
            else:
                if self.room.current() < 0 or not self.client:
                    raise ValueError("请先连接服务并选择房间")
                room = self.rooms[self.room.current()]
                source = Source.selected(self.client, self.state, room["id"])
                if source.baseline[2] and not messagebox.askyesno(
                    "重新训练", "此房间已有实景。是否另存一份本地重建结果？原模型保持不变。"
                ):
                    return
            self.job = Job(source, self.runs, bundled_brush(), int(self.steps.get()), self.events.put)
            self.launch(self.job.run, True)
        except Exception as error:
            messagebox.showerror("无法开始", str(error))

    def reopen(self):
        if self.busy:
            return
        if not self.client or self.room.current() < 0:
            messagebox.showinfo("载入待发布任务", "请先连接原服务并选择对应房间，再选择之前完成的 job.json。")
            return
        path = filedialog.askopenfilename(initialdir=self.runs, filetypes=[("iRoom 任务", "job.json")])
        if not path:
            return
        try:
            source = Source.selected(self.client, self.state, self.rooms[self.room.current()]["id"])
            self.job = Job.reopen(Path(path).parent, source, self.events.put)
            self.publish.configure(state="normal")
            self.progress.set(str(self.job.folder))
        except Exception as error:
            messagebox.showerror("无法载入", str(error))

    def confirm(self):
        if self.job and not self.busy:
            name = self.room.get()
            if messagebox.askyesno(
                "确认发布",
                f"{name}\n{self.job.source.client.base}\n\n回读校验通过后将更新此房间的实景关联。是否继续？",
            ):
                self.launch(lambda: self.job.publish(replace=True))

    def launch(self, work, cancellable=False):
        self.busy = True
        self.since = time.monotonic()
        for widget in self.connection.winfo_children():
            widget.state(["disabled"])
        self.start.configure(state="disabled")
        self.publish.configure(state="disabled")
        self.cancel.configure(state="normal" if cancellable else "disabled")
        self.room.configure(state="disabled")
        self.count.configure(state="disabled")
        for i in range(3):
            if i != self.tabs.index("current"):
                self.tabs.tab(i, state="disabled")
        self.bar.configure(mode="indeterminate")
        self.bar.start(12)

        def run():
            try:
                self.events.put(("done", work()))
            except Exception as exc:
                self.events.put(("error", exc))

        threading.Thread(target=run, daemon=True).start()

    def stop(self):
        self.job.stop.set()
        self.message.set("正在取消，等待当前文件操作结束…")
        self.cancel.configure(state="disabled")

    def poll(self):
        while not self.events.empty():
            event = self.events.get_nowait()
            if isinstance(event, dict):
                self.message.set(STAGES[event["stage"]])
                if event.get("total"):
                    self.progress.set(
                        f"{event['received'] / 1048576:.1f} / {event['total'] / 1048576:.1f} MiB"
                    )
                continue
            kind, result = event
            self.busy = False
            for widget in self.connection.winfo_children():
                widget.state(["!disabled"])
            for i in range(3):
                self.tabs.tab(i, state="normal")
            self.start.configure(state="normal")
            self.room.configure(state="readonly")
            self.count.configure(state="readonly")
            self.cancel.configure(state="disabled")
            self.bar.stop()
            self.bar.configure(mode="determinate", value=0)
            if (
                self.job
                and self.job.info["stage"] == "complete"
                and self.job.source.client is self.client
                and self.client
            ):
                self.publish.configure(state="normal")
            if kind == "error":
                self.message.set("已取消" if isinstance(result, Cancelled) else "操作未完成")
                self.progress.set(str(result))
            elif result:
                client, state = result
                if client is not self.client:
                    continue
                self.state = state
                self.rooms = [r for r in state["rooms"] if r.get("frames")]
                self.room.configure(
                    values=[
                        r["name"] + ("  ·  已有实景" if r.get("splat") else "  ·  待重建") for r in self.rooms
                    ]
                )
                if self.rooms:
                    self.room.current(0)
                else:
                    self.room.set("尚无高清采集包")
                self.message.set(f"{state['home']}  ·  {len(self.rooms)} 间可训练")
            elif self.job:
                data = self.job.info
                self.bar.configure(value=100)
                mode = "IRGS v2" if data["mode"] == "irgs2" else "IRGS v1（无高阶球谐）"
                self.progress.set(
                    f"{mode}   ·   {data['count']:,} 个高斯点   ·   用时 {time.monotonic() - self.since:.1f} 秒"
                )
        if self.busy and self.job and self.job.info["stage"] == "train":
            info = self.job.info
            step = info.get("iteration", 0)
            label = f"最近报告 {step:,} / {info['steps']:,} 步" if step else f"目标 {info['steps']:,} 步"
            if step:
                self.bar.stop()
                self.bar.configure(mode="determinate", value=100 * step / info["steps"])
            self.progress.set(
                f"{info['frames']} 张照片   ·   {label}   ·   已导出 {info['checkpoint']} 步   ·   {int(time.monotonic() - self.since)} 秒"
            )
        self.root.after(120, self.poll)

    def open_dir(self):
        path = self.job.folder if self.job else self.runs
        if os.name == "nt":
            os.startfile(path)
        else:
            subprocess.Popen(["open", str(path)])

    def close(self):
        if self.busy:
            messagebox.showinfo("操作进行中", "请先取消训练或等待当前操作结束。")
            return
        if self.server:
            self.server.close()
        self.root.destroy()


def main():
    if os.name == "nt" and not getattr(sys, "frozen", False):
        app = Path(__file__).resolve().parents[2] / "artifacts/studio/dist/0.3.0/iRoom Studio/iRoom Studio.exe"
        if not app.exists():
            raise SystemExit("请先运行 python -m tools.studio.build")
        raise SystemExit(subprocess.call([str(app), *sys.argv[1:]]))
    if len(sys.argv) == 3 and sys.argv[1] == "--smoke":
        root = tk.Tk()
        root.withdraw()
        ui = Desktop(root)
        root.update()
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            server = LocalServer(Path(temp), port=0)
            try:
                if server.client.state()["rooms"]:
                    raise RuntimeError("Expected an empty test household")
            finally:
                server.close()
        ui.steps.set("100")
        ui.archive = Path(sys.argv[2])
        ui.train()
        while ui.busy:
            root.update()
            time.sleep(0.05)
        ui.close()
        if not ui.job or ui.job.info["stage"] != "complete":
            raise SystemExit(1)
        return
    if len(sys.argv) > 1 and not getattr(sys, "frozen", False):
        from tools.studio.protocol import main as cli

        cli()
        return
    root = tk.Tk()
    Desktop(root)
    root.mainloop()


if __name__ == "__main__":
    main()
