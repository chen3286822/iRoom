"""Zero-dependency RFC 6762 / 6763 mDNS (Bonjour) service advertiser for Windows/Linux.

Broadcasts `_iroom._tcp.local.` so iPhone's `NetServiceBrowser` (`StudioDiscovery`)
automatically discovers Windows iRoom Studio on the LAN — identical to macOS `NetService`.
"""

from __future__ import annotations

import socket
import struct
import threading
import time

MDNS_ADDR = "224.0.0.251"
MDNS_PORT = 5353
SERVICE_TYPE = "_iroom._tcp.local."
DNS_SD_META = "_services._dns-sd._udp.local."

TYPE_A = 1
TYPE_PTR = 12
TYPE_TXT = 16
TYPE_SRV = 33
TYPE_ANY = 255
CLASS_IN = 1
CLASS_FLUSH = 0x8001


def _encode_name(name: str) -> bytes:
    parts = [p for p in name.strip(".").split(".") if p]
    out = bytearray()
    for p in parts:
        raw = p.encode("utf-8")[:63]
        out.append(len(raw))
        out.extend(raw)
    out.append(0)
    return bytes(out)


def _decode_name(data: bytes, offset: int) -> tuple[str, int]:
    labels = []
    jumped = False
    orig_next = offset
    seen = set()
    while offset < len(data):
        if offset in seen:
            break
        seen.add(offset)
        length = data[offset]
        if length == 0:
            offset += 1
            if not jumped:
                orig_next = offset
            break
        if (length & 0xC0) == 0xC0:
            if offset + 1 >= len(data):
                break
            ptr = ((length & 0x3F) << 8) | data[offset + 1]
            if not jumped:
                orig_next = offset + 2
                jumped = True
            offset = ptr
            continue
        offset += 1
        labels.append(data[offset : offset + length].decode("utf-8", "replace"))
        offset += length
        if not jumped:
            orig_next = offset
    return (".".join(labels) + "." if labels else "."), orig_next


def _pack_rr(name: str, rtype: int, rclass: int, ttl: int, rdata: bytes) -> bytes:
    return _encode_name(name) + struct.pack("!HHIH", rtype, rclass, ttl, len(rdata)) + rdata


def _pack_txt(txt: dict[str, str] | None) -> bytes:
    if not txt:
        return b"\x00"
    out = bytearray()
    for key, value in sorted(txt.items()):
        entry = f"{key}={value}".encode("utf-8")[:255]
        if entry:
            out.append(len(entry))
            out.extend(entry)
    return bytes(out) if out else b"\x00"


def build_response_packet(
    instance_name: str,
    host_fqdn: str,
    port: int,
    ipv4_list: list[str],
    ttl: int = 120,
    include_meta: bool = False,
    txt: dict[str, str] | None = None,
) -> bytes:
    """Build an RFC 6762 mDNS response packet advertising `_iroom._tcp.local.`."""
    service_fqdn = f"{instance_name}.{SERVICE_TYPE}"
    answers = []
    if include_meta:
        answers.append(_pack_rr(DNS_SD_META, TYPE_PTR, CLASS_IN, ttl, _encode_name(SERVICE_TYPE)))
    answers.append(_pack_rr(SERVICE_TYPE, TYPE_PTR, CLASS_IN, ttl, _encode_name(service_fqdn)))
    answers.append(
        _pack_rr(
            service_fqdn,
            TYPE_SRV,
            CLASS_FLUSH,
            ttl,
            struct.pack("!HHH", 0, 0, int(port)) + _encode_name(host_fqdn),
        )
    )
    answers.append(_pack_rr(service_fqdn, TYPE_TXT, CLASS_FLUSH, ttl, _pack_txt(txt)))
    for ip in ipv4_list:
        try:
            packed_ip = socket.inet_aton(ip)
        except OSError:
            continue
        answers.append(_pack_rr(host_fqdn, TYPE_A, CLASS_FLUSH, ttl, packed_ip))

    # DNS header: ID=0, Flags=0x8400 (Response + Authoritative), QD=0, AN=len(answers), NS=0, AR=0
    header = struct.pack("!HHHHHH", 0, 0x8400, 0, len(answers), 0, 0)
    return header + b"".join(answers)


def parse_questions(packet: bytes) -> list[tuple[str, int]]:
    """Parse DNS/mDNS question section into `(qname_lower, qtype)` tuples."""
    if len(packet) < 12:
        return []
    _, flags, qdcount, _, _, _ = struct.unpack("!HHHHHH", packet[:12])
    if (flags & 0x8000) != 0:
        return []  # Ignore responses
    offset = 12
    questions = []
    for _ in range(qdcount):
        if offset >= len(packet):
            break
        qname, offset = _decode_name(packet, offset)
        if offset + 4 > len(packet):
            break
        qtype, _ = struct.unpack("!HH", packet[offset : offset + 4])
        offset += 4
        questions.append((qname.lower(), qtype))
    return questions


def lan_ipv4_addresses() -> list[str]:
    """Return usable non-loopback, non-link-local IPv4 addresses on this machine."""
    found: list[str] = []
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            if not ip.startswith(("127.", "169.254.")) and ip not in found:
                found.append(ip)
    except OSError:
        pass
    # Also probe default outbound route IP in case hostname resolves only to a VPN/virtual adapter
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 80))
            primary = s.getsockname()[0]
            if primary and not primary.startswith(("127.", "169.254.")):
                if primary in found:
                    found.remove(primary)
                found.insert(0, primary)
    except OSError:
        pass
    return found


class MdnsAdvertiser:
    """Background mDNS responder broadcasting `_iroom._tcp.local.` to LAN iPhones."""

    def __init__(
        self,
        instance_name: str,
        port: int,
        ipv4_list: list[str] | None = None,
        txt: dict[str, str] | None = None,
    ):
        clean_name = instance_name.replace(".", "-").strip() or "iRoom Studio"
        self.instance_name = clean_name
        host_base = socket.gethostname().split(".")[0] or "iroom-studio"
        self.host_fqdn = f"{host_base}.local."
        self.service_fqdn = f"{self.instance_name}.{SERVICE_TYPE}".lower()
        self.port = int(port)
        self.ipv4_list = list(ipv4_list) if ipv4_list is not None else lan_ipv4_addresses()
        self.txt = dict(txt) if txt else {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._socks: list[socket.socket] = []

    def _open_sockets(self) -> list[socket.socket]:
        socks: list[socket.socket] = []
        # Single listening socket bound to 0.0.0.0:5353 joining multicast on each IPv4 interface
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            except OSError:
                pass
        sock.bind(("", MDNS_PORT))
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 255)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
        joined = False
        for ip in self.ipv4_list:
            try:
                mreq = socket.inet_aton(MDNS_ADDR) + socket.inet_aton(ip)
                sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
                joined = True
            except OSError:
                continue
        if not joined:
            mreq = struct.pack("4s4s", socket.inet_aton(MDNS_ADDR), socket.inet_aton("0.0.0.0"))
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
        sock.settimeout(0.5)
        socks.append(sock)
        return socks

    def _send_multicast_per_interface(self, ttl: int = 120, include_meta: bool = False):
        if not self._socks:
            return
        sock = self._socks[0]
        if self.ipv4_list:
            for ip in self.ipv4_list:
                # Advertise ONLY this interface's IP on its subnet so LAN iPhones never
                # receive virtual adapter IPs (WSL / VMware / Hyper-V) as the primary A record.
                pkt = build_response_packet(
                    self.instance_name,
                    self.host_fqdn,
                    self.port,
                    [ip],
                    ttl=ttl,
                    include_meta=include_meta,
                    txt=self.txt,
                )
                try:
                    sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(ip))
                    sock.sendto(pkt, (MDNS_ADDR, MDNS_PORT))
                except OSError:
                    continue
        else:
            pkt = build_response_packet(
                self.instance_name,
                self.host_fqdn,
                self.port,
                [],
                ttl=ttl,
                include_meta=include_meta,
                txt=self.txt,
            )
            try:
                sock.sendto(pkt, (MDNS_ADDR, MDNS_PORT))
            except OSError:
                pass

    def _matches(self, qname: str, qtype: int) -> tuple[bool, bool]:
        if qname == DNS_SD_META and qtype in (TYPE_PTR, TYPE_ANY):
            return True, True
        if qname == SERVICE_TYPE and qtype in (TYPE_PTR, TYPE_ANY):
            return True, False
        if qname == self.service_fqdn and qtype in (TYPE_SRV, TYPE_TXT, TYPE_ANY):
            return True, False
        if qname == self.host_fqdn.lower() and qtype in (TYPE_A, TYPE_ANY):
            return True, False
        return False, False

    def _serve(self):
        # Initial RFC 6762 burst announcements
        for _ in range(3):
            if self._stop.is_set():
                return
            self._send_multicast_per_interface(ttl=120)
            if self._stop.wait(1.0):
                return

        last_announce = time.monotonic()
        sock = self._socks[0]
        while not self._stop.is_set():
            try:
                data, _ = sock.recvfrom(4096)
            except socket.timeout:
                if time.monotonic() - last_announce >= 15.0:
                    self._send_multicast_per_interface(ttl=120)
                    last_announce = time.monotonic()
                continue
            except OSError:
                break
            questions = parse_questions(data)
            matched = False
            want_meta = False
            for qname, qtype in questions:
                ok, meta = self._matches(qname, qtype)
                if ok:
                    matched = True
                    want_meta = want_meta or meta
            if matched:
                self._send_multicast_per_interface(ttl=120, include_meta=want_meta)

    def start(self) -> bool:
        if not self.ipv4_list:
            return False
        try:
            self._socks = self._open_sockets()
        except OSError:
            return False
        self._thread = threading.Thread(target=self._serve, name="iroom-mdns", daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._stop.set()
        if self._socks:
            self._send_multicast_per_interface(ttl=0)
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        for s in self._socks:
            try:
                s.close()
            except OSError:
                pass
        self._socks.clear()
