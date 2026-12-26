import math
import re
import unicodedata
from datetime import datetime, timezone
from difflib import SequenceMatcher


def require(ok, message="场景数据格式不正确"):
    if not ok:
        raise ValueError(message)


def text(value):
    require(isinstance(value, str) and 0 < len(value.strip()) <= 120, "名称不能为空或超过 120 字")
    return value.strip()


def identifier(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", value), "无效的资源 ID")
    return value


def array(value, limit=1000):
    require(isinstance(value, list) and len(value) <= limit)
    return value


def numeric(row, fields):
    require(isinstance(row, dict))
    for key in fields:
        v = row.get(key)
        require(type(v) in (int, float) and math.isfinite(v) and abs(v) < 100000, "无效坐标或尺寸")


def check_pose(pose):
    numeric(pose, ("x", "y", "z", "yaw"))


def items(room):
    for f in room["furniture"]:
        for container in f["containers"]:
            yield from container["items"]


def validate_rooms(rooms, media, previous):
    seen = set()
    old = {i["id"]: i for room in previous for i in items(room)}

    def node(row, named=True):
        require(isinstance(row, dict))
        uid = identifier(row.get("id"))
        require(uid not in seen, "重复的场景节点 ID")
        seen.add(uid)
        if named:
            row["name"] = text(row.get("name"))

    def attachment(row, field, ext):
        if row.get(field) is not None:
            media(identifier(row[field]), ext)

    def any_attachment(row, field, exts):
        if row.get(field) is not None:
            uid = identifier(row[field])
            for ext in exts:
                try:
                    media(uid, ext)
                    return
                except ValueError:
                    continue
            raise ValueError("附件不存在或格式不匹配")

    def terms(row, field):
        row[field] = [text(s) for s in array(row.get(field, []), 80)]

    for room in array(rooms, 200):
        node(room)
        identifier(room["group"])
        for field in ("usdz", "structure", "raw"):
            attachment(room, field, "json" if field == "raw" else "usdz")
        any_attachment(room, "frames", ("zip",))
        any_attachment(room, "splat", ("splat", "ply"))
        for ts_field in ("updatedAt", "splatUpdatedAt"):
            if room.get(ts_field) is not None:
                require(isinstance(room[ts_field], str) and 0 < len(room[ts_field]) <= 64, "时间戳格式不正确")
        attachment(room, "floorTexture", "jpg")
        if room.get("floorAO") is not None:
            attachment(room, "floorAO", "png")
        if room.get("appearance") is not None:
            from .enhance import validate_appearance
            room["appearance"] = validate_appearance(room["appearance"])
        require(len(array(room["polygon"])) >= 3, "未得到有效房间轮廓，请补扫")
        for p in room["polygon"]:
            numeric(p, ("x", "z"))
        for obj in array(room["surfaces"]) + array(room["furniture"]):
            check_pose(obj["pose"])
            s = obj["size"]
            numeric(s, ("width", "height", "depth"))
            require(s["width"] > 0 and s["height"] > 0 and s["depth"] >= 0, "无效尺寸")
        for s in room["surfaces"]:
            node(s, False)
            require(s["kind"] in ("wall", "door", "opening", "window"))
            attachment(s, "texture", "jpg")
        for f in room["furniture"]:
            node(f)
            text(f["category"])
            require(f["size"]["depth"] > 0)
            require(type(f.setdefault("movable", True)) is bool)
            terms(f, "aliases")
            terms(f, "attributes")
            attachment(f, "model", "usdz")
            attachment(f, "generatedModel", "glb")
            attachment(f, "generatedUsdz", "usdz")
            attachment(f, "photo", "jpg")
            attachment(f, "frontTexture", "jpg")
            if f.get("asset") is not None:
                from .enhance import FURNITURE_ASSETS
                require(isinstance(f["asset"], str) and f["asset"] in FURNITURE_ASSETS, "不支持的家具模型库资源")
            if f.get("assetYaw") is not None:
                require(type(f["assetYaw"]) in (int, float) and math.isfinite(f["assetYaw"]), "无效的模型旋转角度")
            for c in array(f.setdefault("containers", [])):
                node(c)
                for i in array(c.setdefault("items", [])):
                    node(i)
                    terms(i, "aliases")
                    attachment(i, "photo", "jpg")
                    if i.get("confidence") is not None:
                        numeric(i, ("confidence",))
                        require(0 <= i["confidence"] <= 1)
                    last = old.get(i["id"], {})
                    if last and all(last.get(k) == i.get(k) for k in ("name", "aliases", "photo", "confidence")):
                        i["confirmedAt"] = last["confirmedAt"]
                    else:
                        i["confirmedAt"] = datetime.now(timezone.utc).isoformat(timespec="seconds")


def check_edit(before, after):
    def structure(room):
        return ({k: room.get(k) for k in ("id", "group", "polygon", "surfaces", "raw", "usdz", "structure")},
                {f["id"]: (f["category"], f["size"], f["pose"]) for f in room["furniture"]})
    require(structure(before) == structure(after), "扫描结构不能直接修改，请从布局预览保存位姿")


def normalize(word):
    word = unicodedata.normalize("NFKC", word).casefold()
    word = re.sub(r"[\W_]+", "", word)
    for source, target in (("衣橱", "衣柜"), ("沙發", "沙发"), ("passport", "护照"),
                           ("sofa", "沙发"), ("couch", "沙发"), ("写字台", "书桌"), ("电脑桌", "书桌"),
                           ("遥控板", "遥控器"), ("充电头", "充电器"), ("钥匙串", "钥匙")):
        word = word.replace(source, target)
    return word


def search(state, query):
    q = re.sub(r"^(?:请问|帮我|我想|找一下|找找|找|我的|家里|whereis|my)+|"
               r"(?:放在|放|在)?(?:哪里|哪儿|哪|什么地方|哪个房间)(?:呢|了|啊)?$", "", normalize(query))
    if not q:
        return []
    matches = []

    def add(room, f, row, path, terms):
        score = 110 if normalize(row["name"]) == q else 0
        for term in terms:
            t = normalize(term)
            if not t:
                continue
            if t == q:
                score = max(score, 100)
            elif q in t:
                score = max(score, 80)
            elif len(t) > 1 and t in q:
                score = max(score, 50)
            elif min(len(t), len(q)) >= 3 and SequenceMatcher(None, q, t).ratio() >= .66:
                score = max(score, 55)
        if score:
            matches.append((score, dict(id=row["id"], path=" / ".join(path), roomId=room["id"], furnitureId=f["id"])))

    for room in state["rooms"]:
        for f in room["furniture"]:
            path = [state["home"], state["floor"], room["name"], f["name"]]
            add(room, f, f, path, [f["name"], f["category"], *f["aliases"], *f["attributes"],
                                  room["name"] + f["name"], "".join(f["attributes"]) + f["name"]])
            for c in f["containers"]:
                for i in c["items"]:
                    add(room, f, i, path + [c["name"], i["name"]], [i["name"], *i["aliases"], c["name"] + i["name"]])
    # 只有完整查询词没有命中时，才使用局部词和近似匹配。
    threshold = 80 if any(score >= 80 for score, _ in matches) else 0
    ranked = sorted(matches, key=lambda pair: -pair[0])
    return [hit for score, hit in ranked if score >= threshold][:80]
