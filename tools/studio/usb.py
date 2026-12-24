"""Read only iRoom's user-exported Documents via Apple USB file sharing."""
import ctypes as c
from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import sys
import tempfile
import uuid

from tools.studio.scan import HEADER, LIMIT, read_header

BUNDLE = b"local.iroom.Twin"


def libraries():
    if sys.platform != "win32":
        raise RuntimeError("请通过 Finder 文件共享导入。")
    folder = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2] / "artifacts/studio/cache")) / "usb"
    with os.add_dll_directory(str(folder)):
        lib = c.CDLL(str(folder / "imobiledevice.dll"))
        plist = c.CDLL(str(folder / "plist.dll"))
    plist.plist_dict_get_item.restype = c.c_void_p
    plist.plist_dict_get_item.argtypes = [c.c_void_p, c.c_char_p]
    return lib, plist


@contextmanager
def documents():
    lib, plist = libraries()
    ptr = c.c_void_p
    names = c.POINTER(c.c_char_p)()
    count = c.c_int()
    if lib.idevice_get_device_list(c.byref(names), c.byref(count)):
        raise RuntimeError("无法连接 Apple 设备服务。请安装或打开 Windows 的「Apple 设备」。")
    with ExitStack() as close:
        close.callback(lib.idevice_device_list_free, names)
        if count.value == 0:
            raise RuntimeError("未发现 iPhone。请使用支持数据传输的线缆，解锁并信任此电脑。")
        if count.value != 1:
            raise RuntimeError("请只连接一台 iPhone 后重试。")
        device, house, response, afc = ptr(), ptr(), ptr(), ptr()
        if lib.idevice_new(c.byref(device), names[0]):
            raise RuntimeError("设备已断开，请重新连接。")
        close.callback(lib.idevice_free, device)
        if lib.house_arrest_client_start_service(device, c.byref(house), b"iRoomStudio"):
            raise RuntimeError("请解锁 iPhone，确认信任电脑，再点读取。")
        close.callback(lib.house_arrest_client_free, house)
        if lib.house_arrest_send_command(house, b"VendDocuments", BUNDLE) or \
                lib.house_arrest_get_result(house, c.byref(response)) or not response.value:
            raise RuntimeError("未能打开 iRoom 的共享文稿。请检查 iPhone 连接。")
        close.callback(plist.plist_free, response)
        if plist.plist_dict_get_item(response, b"Error") or not plist.plist_dict_get_item(response, b"Status"):
            raise RuntimeError("请安装支持文件共享的 iRoom，并在手机上选择「导出到电脑」。")
        if lib.afc_client_new_from_house_arrest_client(house, c.byref(afc)):
            raise RuntimeError("未能读取共享文稿，请重连 iPhone。")
        close.callback(lib.afc_client_free, afc)
        yield lib, afc


def files(lib, afc):
    for prefix in (b"/Documents/", b"/"):
        items = c.POINTER(c.c_char_p)()
        if lib.afc_read_directory(afc, prefix, c.byref(items)):
            continue
        try:
            result = {}
            for i in range(10000):
                entry = items[i]
                if not entry:
                    break
                if b"/" in entry or b"\\" in entry or not entry.lower().endswith(b".iroomscan"):
                    continue
                result[entry.decode("utf8")] = prefix + entry
            if result:
                return result
        finally:
            lib.afc_dictionary_free(items)
    return {}


def import_scan(lib, afc, name, folder):
    path = files(lib, afc).get(name)
    if not path:
        raise ValueError("扫描文件已移除，请重新读取。")
    handle = c.c_uint64()
    if lib.afc_file_open(afc, path, 1, c.byref(handle)):
        raise OSError("无法读取文件，请解锁 iPhone。")
    try:
        folder.mkdir(exist_ok=True, parents=True)
        target = folder / (uuid.uuid4().hex + ".iroomscan")
        block = c.create_string_buffer(256 * 1024)
        with tempfile.TemporaryDirectory(dir=folder) as staging:
            part = Path(staging) / "transfer"
            with part.open("xb") as out:
                while True:
                    read = c.c_uint32()
                    if lib.afc_file_read(afc, handle, block, len(block), c.byref(read)):
                        raise OSError("传输中断，请检查数据线并重新读取。")
                    if not read.value:
                        break
                    if out.tell()+read.value > LIMIT+HEADER.size:
                        raise ValueError("扫描文件超过容量限制。")
                    out.write(block[:read.value])
            with part.open("rb") as src:
                read_header(src)
            part.replace(target)
        return target
    finally:
        lib.afc_file_close(afc, handle)
