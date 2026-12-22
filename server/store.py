import json
import sqlite3
import uuid
from contextlib import closing
from copy import deepcopy

from . import enhance, geometry
from .scene import array, check_edit, check_pose, identifier, require, text, validate_rooms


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
    def __init__(self, folder, assistant, generator3d=None):
        self.ai = assistant
        self.generator3d = generator3d or enhance.Generator3D()
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.db = folder / "home.sqlite3"
        with closing(sqlite3.connect(self.db)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS home (id INTEGER PRIMARY KEY, revision INTEGER);
                INSERT OR IGNORE INTO home VALUES (1, 0);
                CREATE TABLE IF NOT EXISTS rooms (id TEXT PRIMARY KEY, scene TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS layouts (id TEXT PRIMARY KEY, roomId TEXT, plan TEXT NOT NULL);
            """)

    def media(self, uid, ext=None):
        name = identifier(uid)
        for suffix in ([ext] if ext else ("jpg", "png", "json", "glb", "usdz", "zip", "ply", "splat")):
            path = self.folder / f"{name}.{suffix}"
            if path.is_file():
                return path
        raise ValueError("附件不存在或格式不匹配")

    def read(self):
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("BEGIN")
            version = db.execute("SELECT revision FROM home").fetchone()[0]
            rooms = [json.loads(row[0]) for row in db.execute("SELECT scene FROM rooms ORDER BY rowid")]
            layouts = [json.loads(row[0]) for row in db.execute("SELECT plan FROM layouts ORDER BY rowid")]
        return dict(home="我的家", floor="一层", revision=version, rooms=rooms, layouts=layouts,
                    ai=bool(self.ai.provider), provider=self.ai.provider,
                    gen3d=bool(self.generator3d.url), gen3dProvider=self.generator3d.provider)

    def save(self, state):
        with closing(sqlite3.connect(self.db)) as db, db:
            changed = db.execute("UPDATE home SET revision=revision+1 WHERE revision=?", (state["revision"],))
            if not changed.rowcount:
                raise Conflict()
            db.execute("DELETE FROM rooms")
            db.execute("DELETE FROM layouts")
            db.executemany("INSERT INTO rooms VALUES (?,?)",
                           [(r["id"], json.dumps(r, allow_nan=False)) for r in state["rooms"]])
            db.executemany("INSERT INTO layouts VALUES (?,?,?)",
                           [(p["id"], p["roomId"], json.dumps(p, allow_nan=False)) for p in state["layouts"]])
        state["revision"] += 1
        return state

    def update(self, action, data):
        if action == "recognize":
            require(data.get("consent") is True, "请确认本次照片发送")
            return self.ai.recognize(data["kind"], self.media(data["photo"], "jpg").read_bytes())
        state = self.read()
        if state["revision"] != data.get("revision"):
            raise Conflict()
        rooms, plans = state["rooms"], state["layouts"]
        if action in ("rooms", "room"):
            pending = rooms.copy()
            if action == "rooms":
                batch = array(data["rooms"])
                require(batch and len({r["group"] for r in batch}) == 1, "一次只能提交一组扫描")
                require(not any(r["group"] == batch[0]["group"] for r in rooms), "扫描组已保存")
                pending.extend(batch)
            else:
                edited = data["room"]
                original = by_id(rooms, edited["id"])
                check_edit(original, edited)
                pending[rooms.index(original)] = edited
            validate_rooms(pending, self.media, rooms)
            state["rooms"] = pending
        elif action == "delete":
            rooms.remove(by_id(rooms, data["roomId"]))
            state["layouts"] = [p for p in plans if p["roomId"] != data["roomId"]]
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
            validate_rooms(rooms, self.media, rooms)
        elif action == "split":
            original = by_id(rooms, data["roomId"])
            name_a = text(data.get("nameA"))
            name_b = text(data.get("nameB"))
            room_a, room_b = geometry.split(original, data["a"], data["b"], name_a, name_b)
            index = rooms.index(original)
            pending = rooms.copy()
            pending[index:index + 1] = [room_a, room_b]
            validate_rooms(pending, self.media, rooms)
            state["rooms"] = pending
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
        elif action == "enhance":
            original = by_id(rooms, data["roomId"])
            consent = data.get("consent") is True
            enhanced, _ = enhance.enhance_room(original, self, consent=consent)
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
            validate_rooms(rooms, self.media, rooms)
        else:
            raise ValueError("未知操作")
        return self.save(state)

