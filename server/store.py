import json
import os
import socket
import sqlite3
import threading
import uuid
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timezone

from . import enhance, geometry
from .scene import array, check_edit, check_pose, identifier, require, text, validate_rooms

MEDIA_EXTS = ("jpg", "png", "json", "glb", "usdz", "zip", "ply", "splat")


def _now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _persistent_node_id(folder):
    path = folder / ".node_id"
    if path.is_file():
        value = path.read_text(encoding="utf8").strip()
        if value and len(value) <= 80:
            return value
    value = uuid.uuid4().hex
    tmp = path.with_suffix(".tmp")
    tmp.write_text(value + "\n", encoding="utf8")
    tmp.replace(path)
    return value


def _merge_room(local, incoming):
    """Merge two versions of the same room ID without losing independent splat or inventory updates."""
    loc_ts = local.get("updatedAt") or ""
    inc_ts = incoming.get("updatedAt") or ""
    if inc_ts > loc_ts:
        merged = deepcopy(incoming)
        other = local
    else:
        merged = deepcopy(local)
        other = incoming

    # Never drop an existing capture package if one side lacks it.
    if not merged.get("frames") and other.get("frames"):
        merged["frames"] = other["frames"]

    # Choose splat independently from furniture/inventory edits.
    loc_splat, inc_splat = local.get("splat"), incoming.get("splat")
    loc_sts = local.get("splatUpdatedAt") or ""
    inc_sts = incoming.get("splatUpdatedAt") or ""
    if loc_splat and inc_splat:
        if inc_sts > loc_sts:
            merged["splat"] = inc_splat
            merged["splatUpdatedAt"] = inc_sts
        else:
            merged["splat"] = loc_splat
            if loc_sts:
                merged["splatUpdatedAt"] = loc_sts
    elif inc_splat:
        merged["splat"] = inc_splat
        if inc_sts:
            merged["splatUpdatedAt"] = inc_sts
    elif loc_splat:
        merged["splat"] = loc_splat
        if loc_sts:
            merged["splatUpdatedAt"] = loc_sts
    return merged


class Conflict(Exception):
    pass


def by_id(rows, uid):
    for row in rows:
        if row["id"] == uid:
            return row
    raise ValueError("记录不存在，请刷新后重试")


def proposal(room, title, poses):
    require(isinstance(poses, dict) and poses, "请先移动家具")
    for key, pose in poses.items():
        identifier(key)
        check_pose(pose)
    geometry.validate(room, poses)
    return dict(id=uuid.uuid4().hex, roomId=room["id"], title=text(title), poses=poses,
                applied=False, archived=False)


class Store:
    def __init__(self, folder, assistant, generator3d=None, role="studio", node_name=None):
        self.ai = assistant
        self.generator3d = generator3d or enhance.Generator3D()
        self.folder = folder
        self.role = role if role in ("studio", "nas") else "studio"
        self.node_name = node_name or socket.gethostname().split(".")[0] or "iRoom"
        self._lock = threading.RLock()
        folder.mkdir(parents=True, exist_ok=True)
        self.node_id = _persistent_node_id(folder)
        self.db = folder / "home.sqlite3"
        with closing(sqlite3.connect(self.db)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS home (id INTEGER PRIMARY KEY, revision INTEGER);
                INSERT OR IGNORE INTO home VALUES (1, 0);
                CREATE TABLE IF NOT EXISTS rooms (id TEXT PRIMARY KEY, scene TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS layouts (id TEXT PRIMARY KEY, roomId TEXT, plan TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS deleted_rooms (id TEXT PRIMARY KEY, deleted_at TEXT NOT NULL);
            """)

    def media(self, uid, ext=None):
        name = identifier(uid)
        for suffix in ([ext] if ext else MEDIA_EXTS):
            path = self.folder / f"{name}.{suffix}"
            if path.is_file():
                return path
        raise ValueError("附件不存在或格式不匹配")

    def media_map(self):
        found = {}
        if not self.folder.is_dir():
            return found
        valid = set(MEDIA_EXTS)
        for entry in os.scandir(self.folder):
            if not entry.is_file() or "." not in entry.name or entry.name.startswith("."):
                continue
            stem, ext = entry.name.rsplit(".", 1)
            if ext in valid:
                found[stem] = ext
        return found

    def media_ids(self):
        return sorted(self.media_map().keys())

    def read(self):
        with self._lock, closing(sqlite3.connect(self.db)) as db:
            db.execute("BEGIN")
            version = db.execute("SELECT revision FROM home").fetchone()[0]
            rooms = [json.loads(row[0]) for row in db.execute("SELECT scene FROM rooms ORDER BY rowid")]
            layouts = [json.loads(row[0]) for row in db.execute("SELECT plan FROM layouts ORDER BY rowid")]
            deleted = dict(db.execute("SELECT id, deleted_at FROM deleted_rooms").fetchall())
        return dict(home="我的家", floor="一层", revision=version, rooms=rooms, layouts=layouts,
                    deletedRooms=deleted, nodeId=self.node_id, nodeName=self.node_name, role=self.role,
                    ai=bool(self.ai.provider), provider=self.ai.provider,
                    gen3d=bool(self.generator3d.url), gen3dProvider=self.generator3d.provider)

    def save(self, state):
        deleted = state.get("deletedRooms", {})
        with self._lock, closing(sqlite3.connect(self.db)) as db, db:
            changed = db.execute("UPDATE home SET revision=revision+1 WHERE revision=?", (state["revision"],))
            if not changed.rowcount:
                raise Conflict()
            db.execute("DELETE FROM rooms")
            db.execute("DELETE FROM layouts")
            db.execute("DELETE FROM deleted_rooms")
            db.executemany("INSERT INTO rooms VALUES (?,?)",
                           [(r["id"], json.dumps(r, allow_nan=False)) for r in state["rooms"]])
            db.executemany("INSERT INTO layouts VALUES (?,?,?)",
                           [(p["id"], p["roomId"], json.dumps(p, allow_nan=False)) for p in state["layouts"]])
            db.executemany("INSERT INTO deleted_rooms VALUES (?,?)", list(deleted.items()))
        state["revision"] += 1
        return state

    def sync(self, data):
        """Idempotently merge peer rooms, layouts, and tombstones into this node."""
        require(isinstance(data, dict))
        inc_rooms = array(data.get("rooms", []), 200)
        inc_layouts = array(data.get("layouts", []), 1000)
        inc_deleted = data.get("deletedRooms") or {}
        require(isinstance(inc_deleted, dict) and len(inc_deleted) <= 2000, "删除记录格式不正确")

        with self._lock:
            state = self.read()
            local_rooms = state["rooms"]
            local_layouts = state["layouts"]
            local_deleted = dict(state.get("deletedRooms") or {})

            merged_deleted = dict(local_deleted)
            for rid, ts in inc_deleted.items():
                identifier(rid)
                require(isinstance(ts, str) and 0 < len(ts) <= 64, "删除时间戳无效")
                if ts > merged_deleted.get(rid, ""):
                    merged_deleted[rid] = ts

            merged_by_id = {}
            order = []
            for room in local_rooms:
                rid = room["id"]
                if rid in merged_deleted:
                    continue
                merged_by_id[rid] = deepcopy(room)
                order.append(rid)

            now = _now_iso()
            for raw_room in inc_rooms:
                require(isinstance(raw_room, dict))
                rid = identifier(raw_room.get("id"))
                if rid in merged_deleted:
                    continue
                room = deepcopy(raw_room)
                if not room.get("updatedAt"):
                    room["updatedAt"] = now
                if room.get("splat") and not room.get("splatUpdatedAt"):
                    room["splatUpdatedAt"] = room["updatedAt"]
                if rid in merged_by_id:
                    merged_by_id[rid] = _merge_room(merged_by_id[rid], room)
                else:
                    merged_by_id[rid] = room
                    order.append(rid)

            final_rooms = [merged_by_id[rid] for rid in order]
            validate_rooms(final_rooms, self.media, local_rooms)
            valid_room_ids = set(merged_by_id.keys())

            merged_layouts = {}
            layout_order = []
            for plan in local_layouts:
                if plan.get("roomId") not in valid_room_ids:
                    continue
                merged_layouts[plan["id"]] = deepcopy(plan)
                layout_order.append(plan["id"])

            for plan in inc_layouts:
                require(isinstance(plan, dict))
                pid = identifier(plan.get("id"))
                rid = identifier(plan.get("roomId"))
                if rid not in valid_room_ids:
                    continue
                poses = plan.get("poses")
                require(isinstance(poses, dict) and poses, "布局位姿无效")
                for key, pose in poses.items():
                    identifier(key)
                    check_pose(pose)
                item = dict(
                    id=pid,
                    roomId=rid,
                    title=text(plan.get("title")),
                    poses=poses,
                    applied=bool(plan.get("applied", False)),
                    archived=bool(plan.get("archived", False)),
                )
                if pid in merged_layouts:
                    cur = merged_layouts[pid]
                    cur["applied"] = bool(cur.get("applied")) or item["applied"]
                    cur["archived"] = bool(cur.get("archived")) or item["archived"]
                else:
                    merged_layouts[pid] = item
                    layout_order.append(pid)

            final_layouts = [merged_layouts[pid] for pid in layout_order]

            if (final_rooms == local_rooms
                    and final_layouts == local_layouts
                    and merged_deleted == local_deleted):
                return state

            state["rooms"] = final_rooms
            state["layouts"] = final_layouts
            state["deletedRooms"] = merged_deleted
            return self.save(state)

    def update(self, action, data):
        if action == "sync":
            return self.sync(data)
        if action == "recognize":
            require(data.get("consent") is True, "请确认本次照片发送")
            return self.ai.recognize(data["kind"], self.media(data["photo"], "jpg").read_bytes())
        with self._lock:
            state = self.read()
            if state["revision"] != data.get("revision"):
                raise Conflict()
            rooms, plans = state["rooms"], state["layouts"]
            deleted = dict(state.get("deletedRooms") or {})
            now = _now_iso()
            if action in ("rooms", "room"):
                pending = rooms.copy()
                if action == "rooms":
                    batch = array(data["rooms"])
                    require(batch and len({r["group"] for r in batch}) == 1, "一次只能提交一组扫描")
                    require(not any(r["group"] == batch[0]["group"] for r in rooms), "扫描组已保存")
                    for r in batch:
                        if not r.get("updatedAt"):
                            r["updatedAt"] = now
                        if r.get("splat") and not r.get("splatUpdatedAt"):
                            r["splatUpdatedAt"] = now
                    pending.extend(batch)
                else:
                    edited = data["room"]
                    original = by_id(rooms, edited["id"])
                    check_edit(original, edited)
                    edited["updatedAt"] = now
                    if original.get("splat") and not edited.get("splat"):
                        edited["splat"] = original["splat"]
                        if original.get("splatUpdatedAt"):
                            edited["splatUpdatedAt"] = original["splatUpdatedAt"]
                    elif edited.get("splat") and not edited.get("splatUpdatedAt"):
                        edited["splatUpdatedAt"] = original.get("splatUpdatedAt") or now
                    pending[rooms.index(original)] = edited
                validate_rooms(pending, self.media, rooms)
                state["rooms"] = pending
            elif action == "delete":
                target_room = by_id(rooms, data["roomId"])
                rooms.remove(target_room)
                state["layouts"] = [p for p in plans if p["roomId"] != data["roomId"]]
                deleted[target_room["id"]] = now
                state["deletedRooms"] = deleted
            elif action == "rename":
                target_room = by_id(rooms, data["roomId"])
                target_room["name"] = text(data.get("name"))
                target_room["updatedAt"] = now
                validate_rooms(rooms, self.media, rooms)
            elif action == "splat":
                target = by_id(rooms, data["roomId"])
                splat_id = identifier(data["splat"])
                matched_ext = None
                for ext in ("splat", "ply"):
                    try:
                        self.media(splat_id, ext)
                        matched_ext = ext
                        break
                    except ValueError:
                        continue
                require(matched_ext is not None, "附件不存在或格式不匹配")
                target["splat"] = splat_id
                target["splatUpdatedAt"] = now
                validate_rooms(rooms, self.media, rooms)
            elif action == "split":
                original = by_id(rooms, data["roomId"])
                name_a = text(data.get("nameA"))
                name_b = text(data.get("nameB"))
                room_a, room_b = geometry.split(original, data["a"], data["b"], name_a, name_b)
                room_a["updatedAt"] = now
                room_b["updatedAt"] = now
                index = rooms.index(original)
                pending = rooms.copy()
                pending[index:index + 1] = [room_a, room_b]
                validate_rooms(pending, self.media, rooms)
                state["rooms"] = pending
                deleted[original["id"]] = now
                state["deletedRooms"] = deleted
                for p in plans:
                    if p["roomId"] == original["id"]:
                        p["archived"] = True
            elif action in ("layout", "suggest"):
                room = by_id(rooms, data["roomId"])
                if action == "layout":
                    options = [data]
                else:
                    goal = text(data["goal"])
                    options = geometry.suggest(room, goal)
                    if data.get("consent") is True and len(options) > 1:
                        summary = [{"title": p["title"], "moves": [
                            {"category": by_id(room["furniture"], k)["category"], "pose": pose}
                            for k, pose in p["poses"].items()]} for p in options]
                        result = self.ai.ask('返回最符合目标的方案下标 {"index":0}，从零开始。' +
                                             json.dumps({"goal": goal, "options": summary}, ensure_ascii=False))
                        index = result.get("index")
                        require(type(index) is int and 0 <= index < len(options), "AI 选择无效")
                        options.insert(0, options.pop(index))
                plans[:0] = [proposal(room, option["title"], option["poses"]) for option in options]
            elif action in ("archive", "apply"):
                plan = by_id(plans, data["layoutId"])
                require(not plan["archived"], "方案已归档")
                if action == "archive":
                    plan["archived"] = True
                else:
                    require(not plan["applied"], "方案已应用")
                    room = by_id(rooms, plan["roomId"])
                    geometry.validate(room, plan["poses"])
                    undo = {}
                    for key, pose in plan["poses"].items():
                        f = by_id(room["furniture"], key)
                        undo[key], f["pose"] = f["pose"], pose
                    room["updatedAt"] = now
                    for p in plans:
                        if p["roomId"] == room["id"]:
                            p["archived"] = True
                    plan["applied"] = True
                    plans.insert(0, dict(id=uuid.uuid4().hex, roomId=room["id"], title="应用前的布局",
                                         poses=undo, archived=False, applied=False))
            elif action == "stitch":
                require(data.get("consent") is True, "请确认本次发送结构摘要")
                group = by_id(rooms, data["otherId"])["group"]
                moved = {r["id"] for r in rooms if r["group"] == group}
                require(by_id(rooms, data["baseId"])["group"] != group, "已在同一坐标系")
                merged = geometry.stitch(deepcopy(rooms), data["baseId"], data["otherId"], self.ai.ask)
                for r in merged:
                    if r["id"] in moved:
                        r["updatedAt"] = now
                validate_rooms(merged, self.media, rooms)
                state["rooms"] = merged
                for p in plans:
                    if p["roomId"] in moved:
                        p["archived"] = True
            elif action == "compose":
                group = by_id(rooms, data["otherId"])["group"]
                moved = {r["id"] for r in rooms if r["group"] == group}
                require(by_id(rooms, data["baseId"])["group"] != group, "已在同一坐标系")
                portal_pair = None
                if data.get("basePortalId") or data.get("otherPortalId"):
                    portal_pair = (identifier(data["basePortalId"]), identifier(data["otherPortalId"]))
                offset = data.get("offset") if portal_pair is None else None
                merged = geometry.compose(deepcopy(rooms), data["baseId"], data["otherId"],
                                          offset=offset, portal_pair=portal_pair)
                for r in merged:
                    if r["id"] in moved:
                        r["updatedAt"] = now
                validate_rooms(merged, self.media, rooms)
                state["rooms"] = merged
                for p in plans:
                    if p["roomId"] in moved:
                        p["archived"] = True
            elif action == "detach":
                target = by_id(rooms, data["roomId"])
                same_group = [r for r in rooms if r["group"] == target["group"]]
                require(len(same_group) > 1, "该房间已在独立扫描组中")
                existing = {r["group"] for r in rooms}
                new_group = uuid.uuid4().hex
                while new_group in existing:
                    new_group = uuid.uuid4().hex
                target["group"] = new_group
                target["updatedAt"] = now
            elif action == "enhance":
                original = by_id(rooms, data["roomId"])
                consent = data.get("consent") is True
                enhanced, _ = enhance.enhance_room(original, self, consent=consent)
                enhanced["updatedAt"] = now
                pending = rooms.copy()
                pending[rooms.index(original)] = enhanced
                validate_rooms(pending, self.media, rooms)
                state["rooms"] = pending
            elif action == "generate3d":
                require(data.get("consent") is True, "请确认本次照片发送给 3D 生成服务")
                room = by_id(rooms, data["roomId"])
                furniture = by_id(room["furniture"], data["furnitureId"])
                photo_id = data.get("photo") or furniture.get("photo")
                require(photo_id, "该家具尚未拍摄参考照片")
                photo_bytes = self.media(photo_id, "jpg").read_bytes()
                glb_bytes = self.generator3d.generate_glb(photo_bytes)
                uid = uuid.uuid4().hex
                (self.folder / f"{uid}.glb").write_bytes(glb_bytes)
                furniture["generatedModel"] = uid
                if not furniture.get("photo"):
                    furniture["photo"] = photo_id
                room["updatedAt"] = now
                validate_rooms(rooms, self.media, rooms)
            else:
                raise ValueError("未知操作")
            return self.save(state)

