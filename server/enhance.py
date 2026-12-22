"""Route A enhancement pipeline for scanned rooms:
- Bundled PBR material estimation (VLM with explicit consent, or offline keyframe/heuristic fallback)
- High-detail furniture asset matching from RoomPlan category, name, and attributes
- ARKit keyframe projection & cropping to produce clean furniture reference photos
- Optional external Image-to-3D PBR generator hook (TRELLIS.2 / Hunyuan3D compatible HTTP API)
- Universal arbitrary-polygon floor ambient occlusion + daylight map baker (zero heavy native deps)
"""

import base64
import io
import json
import math
import os
import re
import struct
import urllib.request
import uuid
from datetime import datetime, timezone
from urllib.parse import urlsplit

from .ai import NoRedirect
from .scene import identifier, require

try:
    from PIL import Image, ImageDraw, ImageFilter
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

FLOOR_MATERIALS = ("oakFloor", "stoneFloor")
WALL_MATERIALS = ("plasterWall",)

FURNITURE_ASSETS = {
    "bed": "双人床",
    "buffet": "餐边柜 / 矮柜",
    "chair": "餐椅",
    "coffee": "茶几",
    "console": "电视柜 / 地柜",
    "desk": "书桌",
    "dining": "餐桌",
    "dishwasher": "洗碗机",
    "double": "双台盆洗手台",
    "drawer": "床头柜 / 抽屉柜",
    "fridge": "双门冰箱",
    "kitchen": "厨房水槽",
    "lounge": "单人休闲椅",
    "office": "办公椅",
    "oven": "嵌入式烤箱",
    "shelf": "书架 / 置物架",
    "sink": "洗手台",
    "sofa": "布艺沙发",
    "stove": "燃气灶",
    "toilet": "马桶",
    "tub": "浴缸",
    "tv": "电视",
    "vanity": "镜柜 / 浴室柜",
    "wardrobe": "衣柜 / 高柜",
    "washer": "洗衣机",
}

_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def valid_hex_color(value):
    return isinstance(value, str) and bool(_HEX_RE.fullmatch(value.strip()))


def _clamp_rgb(r, g, b, lo=110, hi=248):
    return (
        max(lo, min(hi, int(round(r)))),
        max(lo, min(hi, int(round(g)))),
        max(lo, min(hi, int(round(b)))),
    )


def _rgb_hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _normalize_tint(r, g, b, target_luma=205):
    """Keep surface tint bright and natural so lighting maps don't double-darken."""
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    if luma < 8:
        return _rgb_hex((target_luma, target_luma, target_luma))
    scale = max(0.7, min(2.2, target_luma / luma))
    # Pull saturation gently toward neutral to avoid tinted indoor white-balance casts.
    nr, ng, nb = r * scale, g * scale, b * scale
    avg = (nr + ng + nb) / 3.0
    nr = avg + (nr - avg) * 0.55
    ng = avg + (ng - avg) * 0.55
    nb = avg + (nb - avg) * 0.55
    return _rgb_hex(_clamp_rgb(nr, ng, nb, 130, 250))


def is_valid_glb(data):
    if len(data) < 20:
        return False
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    return magic == b"glTF" and version == 2 and length <= len(data)


def validate_appearance(value):
    """Validate optional Room.appearance dict in-place-safe way."""
    if value is None:
        return None
    require(isinstance(value, dict), "材质外观格式不正确")
    out = {}
    if "floor" in value and value["floor"] is not None:
        f = value["floor"]
        require(isinstance(f, dict), "地板材质格式不正确")
        mat = f.get("material", "oakFloor")
        require(mat in FLOOR_MATERIALS, "不支持的地板材质")
        entry = {"material": mat}
        if f.get("tint") is not None:
            require(valid_hex_color(f["tint"]), "颜色格式须为 #RRGGBB")
            entry["tint"] = f["tint"].lower()
        out["floor"] = entry
    if "wall" in value and value["wall"] is not None:
        w = value["wall"]
        require(isinstance(w, dict), "墙面材质格式不正确")
        mat = w.get("material", "plasterWall")
        require(mat in WALL_MATERIALS, "不支持的墙面材质")
        entry = {"material": mat}
        if w.get("tint") is not None:
            require(valid_hex_color(w["tint"]), "颜色格式须为 #RRGGBB")
            entry["tint"] = w["tint"].lower()
        out["wall"] = entry
    if "ceiling" in value and value["ceiling"] is not None:
        c = value["ceiling"]
        require(isinstance(c, dict), "天花材质格式不正确")
        entry = {"material": "plasterWall"}
        if c.get("tint") is not None:
            require(valid_hex_color(c["tint"]), "颜色格式须为 #RRGGBB")
            entry["tint"] = c["tint"].lower()
        out["ceiling"] = entry
    if isinstance(value.get("source"), str) and value["source"] in ("auto", "heuristic", "ai", "manual"):
        out["source"] = value["source"]
    if isinstance(value.get("updatedAt"), str):
        out["updatedAt"] = value["updatedAt"][:40]
    return out


def validate_frames_manifest(data):
    """Validate optional frames.json keyframe manifest."""
    require(isinstance(data, dict), "关键帧清单格式不正确")
    frames = data.get("frames")
    require(isinstance(frames, list) and len(frames) <= 200, "关键帧数量不正确")
    valid = []
    for row in frames:
        if not isinstance(row, dict):
            continue
        photo = row.get("photo")
        pose = row.get("pose")
        intr = row.get("intrinsics")
        w, h = row.get("width"), row.get("height")
        if not isinstance(photo, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", photo):
            continue
        if not isinstance(pose, list) or len(pose) != 16:
            continue
        if not isinstance(intr, list) or len(intr) != 9:
            continue
        if not all(type(v) in (int, float) and math.isfinite(v) for v in pose + intr):
            continue
        if type(w) not in (int, float) or type(h) not in (int, float) or w <= 0 or h <= 0:
            continue
        valid.append({
            "photo": photo,
            "pose": [float(v) for v in pose],
            "intrinsics": [float(v) for v in intr],
            "width": float(w),
            "height": float(h),
        })
    return valid


def match_furniture_asset(furniture, room_name="", floor_y=None):
    """Map RoomPlan category + semantic name/attributes to a bundled high-detail GLB/USDZ asset."""
    cat = (furniture.get("category") or "").casefold()
    text = " ".join([
        furniture.get("name") or "",
        " ".join(furniture.get("aliases") or []),
        " ".join(furniture.get("attributes") or []),
    ]).casefold()
    size = furniture.get("size") or {}
    pose = furniture.get("pose") or {}
    w = float(size.get("width") or 0)
    h = float(size.get("height") or 0)
    d = float(size.get("depth") or 0)
    footprint_max = max(w, d)
    bottom_y = float(pose["y"]) - h / 2.0 if "y" in pose else None
    is_wall_mounted = floor_y is not None and bottom_y is not None and bottom_y > floor_y + 0.45

    def has(*words):
        return any(word in text for word in words)

    if cat == "sofa":
        return "sofa", 0.0
    if cat == "bed":
        return "bed", 0.0
    if cat == "television":
        return "tv", 0.0
    if cat == "refrigerator":
        return "fridge", 0.0
    if cat == "washerdryer":
        return "washer", 0.0
    if cat == "stove":
        return "stove", 0.0
    if cat == "oven":
        return "oven", 0.0
    if cat == "dishwasher":
        return "dishwasher", 0.0
    if cat == "toilet":
        return "toilet", 0.0
    if cat == "bathtub":
        return "tub", 0.0
    if cat == "sink":
        if has("双台盆", "双人", "double") or footprint_max >= 1.15:
            return "double", 0.0
        if "厨" in room_name or has("厨房", "洗菜"):
            return "kitchen", 0.0
        return "sink", 0.0
    if cat == "table":
        if has("茶几", "coffee", "矮桌") or h <= 0.54:
            return "coffee", 0.0
        if has("书桌", "写字台", "电脑桌", "办公桌", "梳妆", "desk") or "书房" in room_name:
            return "desk", 0.0
        return "dining", 0.0
    if cat == "chair":
        if has("办公", "工学", "电脑椅", "转椅", "office") or "书房" in room_name:
            return "office", 0.0
        if has("休闲", "扶手", "单人沙发", "阅读椅", "lounge", "arm"):
            return "lounge", 0.0
        return "chair", 0.0
    if cat == "storage":
        if has("衣柜", "衣橱", "wardrobe", "高柜", "储物柜") and h >= 1.6 and not is_wall_mounted:
            return "wardrobe", 0.0
        if has("书架", "书柜", "置物架", "货架", "shelf"):
            return "shelf", 0.0
        if is_wall_mounted:
            # 吊柜不要套用落地餐边柜/衣柜模型，避免造型和高度严重失真。
            return None, 0.0
        if "厨" in room_name and not has("餐边", "酒柜", "buffet"):
            # 厨房橱柜造型与木纹餐边柜差异大，留空由渲染端绘制简约平板柜体。
            return None, 0.0
        if has("浴柜", "镜柜", "浴室柜", "vanity") or any(k in room_name for k in ("卫", "厕", "浴")):
            return "vanity", 0.0
        if has("电视柜", "视听柜", "地柜", "console") or h <= 0.58 and footprint_max >= 1.2:
            return "console", 0.0
        if has("床头柜", "床边柜", "小抽屉", "nightstand") or (footprint_max <= 0.65 and h <= 0.72):
            return "drawer", 0.0
        if h >= 1.75:
            return "wardrobe", 0.0
        return "buffet", 0.0
    return None, 0.0


def _avg_region_rgb(image, top_frac, bottom_frac, left_frac=0.15, right_frac=0.85):
    w, h = image.size
    box = (
        int(w * left_frac),
        int(h * top_frac),
        max(int(w * left_frac) + 1, int(w * right_frac)),
        max(int(h * top_frac) + 1, int(h * bottom_frac)),
    )
    crop = image.crop(box).resize((24, 24)).convert("RGB")
    pixels = list(crop.get_flattened_data() if hasattr(crop, "get_flattened_data") else crop.getdata())
    # Robust trimmed mean to reduce highlight/shadow outliers.
    pixels.sort(key=lambda p: 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
    trim = len(pixels) // 6
    core = pixels[trim:len(pixels) - trim] or pixels
    n = len(core)
    return (
        sum(p[0] for p in core) / n,
        sum(p[1] for p in core) / n,
        sum(p[2] for p in core) / n,
    )


def estimate_appearance(room, frames, load_photo, ai=None, consent=False):
    """Estimate realistic PBR surface materials & color tints for a room."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    wet_room = any(k in (room.get("name") or "") for k in ("厨", "卫", "厕", "浴"))
    default_floor = "stoneFloor" if wet_room else "oakFloor"
    floor_tint = "#d8d8d4" if wet_room else "#ead7bf"
    wall_tint = "#f2ede4"
    ceil_tint = "#faf9f6"
    source = "heuristic"

    # Pick a representative middle keyframe if available.
    sample_photo = None
    if frames:
        mid = frames[len(frames) // 2]
        try:
            sample_photo = load_photo(mid["photo"])
        except ValueError:
            sample_photo = None

    if consent and ai is not None and ai.provider and sample_photo is not None:
        try:
            result = ai.ask(
                "分析这张室内照片的地板、墙面、天花材质和主色调。"
                "地板 material 只能选 oakFloor（木地板）或 stoneFloor（瓷砖/石材）。"
                "墙面和天花 material 固定为 plasterWall。tint 为 #RRGGBB（亮度自然偏亮，避免暗沉阴影色）。"
                '返回格式：{"floor":{"material":"oakFloor","tint":"#e8d4bc"},'
                '"wall":{"material":"plasterWall","tint":"#f2ede4"},'
                '"ceiling":{"tint":"#faf9f6"}}',
                sample_photo,
            )
            parsed = validate_appearance({
                "floor": result.get("floor"),
                "wall": result.get("wall"),
                "ceiling": result.get("ceiling"),
                "source": "ai",
                "updatedAt": now,
            })
            if parsed and "floor" in parsed and "wall" in parsed:
                parsed.setdefault("ceiling", {"material": "plasterWall", "tint": ceil_tint})
                return parsed
        except ValueError:
            pass

    if sample_photo is not None and HAS_PIL:
        try:
            with Image.open(io.BytesIO(sample_photo)) as img:
                fr, fg, fb = _avg_region_rgb(img, 0.72, 0.96)
                wr, wg, wb = _avg_region_rgb(img, 0.22, 0.58)
                warmth = fr - fb
                if wet_room or warmth < 6:
                    default_floor = "stoneFloor" if (wet_room or warmth < -2) else "oakFloor"
                else:
                    default_floor = "oakFloor"
                floor_tint = _normalize_tint(fr, fg, fb, target_luma=212 if default_floor == "oakFloor" else 218)
                wall_tint = _normalize_tint(wr, wg, wb, target_luma=238)
                source = "auto"
        except Exception:
            pass

    return {
        "floor": {"material": default_floor, "tint": floor_tint},
        "wall": {"material": "plasterWall", "tint": wall_tint},
        "ceiling": {"material": "plasterWall", "tint": ceil_tint},
        "source": source,
        "updatedAt": now,
    }


def _mat4_mul_vec(m, x, y, z, w=1.0):
    # Column-major 4x4 (ARKit simd_float4x4 serialized by column)
    return (
        m[0] * x + m[4] * y + m[8] * z + m[12] * w,
        m[1] * x + m[5] * y + m[9] * z + m[13] * w,
        m[2] * x + m[6] * y + m[10] * z + m[14] * w,
    )


def _world_to_cam_arkit(pose, wx, wy, wz):
    # Inverse of rigid transform T = [R | t]: p_cam = R^T (p_world - t)
    dx = wx - pose[12]
    dy = wy - pose[13]
    dz = wz - pose[14]
    cx = pose[0] * dx + pose[1] * dy + pose[2] * dz
    cy = pose[4] * dx + pose[5] * dy + pose[6] * dz
    cz = pose[8] * dx + pose[9] * dy + pose[10] * dz
    return cx, cy, cz


def _project_point(pose, intr, wx, wy, wz):
    """Project world point into ARKit image pixels.
    In ARKit camera coordinates, camera looks down -Z, +X right, +Y up.
    Intrinsics are column-major 3x3: fx=m[0], fy=m[4], cx=m[6], cy=m[7].
    """
    cx, cy, cz = _world_to_cam_arkit(pose, wx, wy, wz)
    if cz >= -0.25:
        return None
    depth = -cz
    fx, fy = intr[0], intr[4]
    px0, py0 = intr[6], intr[7]
    # ARKit camera image has +X right, +Y down relative to camera +X right, +Y up.
    u = fx * (cx / depth) + px0
    v = fy * (-cy / depth) + py0
    return u, v, depth


def _furniture_corners(furniture):
    p = furniture["pose"]
    s = furniture["size"]
    hx, hy, hz = s["width"] / 2, s["height"] / 2, s["depth"] / 2
    yaw = p["yaw"]
    c, sn = math.cos(yaw), math.sin(yaw)
    corners = []
    for lx in (-hx, hx):
        for ly in (-hy, hy):
            for lz in (-hz, hz):
                corners.append((
                    p["x"] + lx * c + lz * sn,
                    p["y"] + ly,
                    p["z"] - lx * sn + lz * c,
                ))
    return corners


def select_furniture_photo(furniture, frames, load_photo):
    """Pick the best keyframe showing a furniture piece and crop a padded JPEG."""
    if not HAS_PIL or not frames:
        return None
    corners = _furniture_corners(furniture)
    best = None
    for frame in frames:
        w, h = frame["width"], frame["height"]
        pts = [_project_point(frame["pose"], frame["intrinsics"], *pt) for pt in corners]
        if any(pt is None for pt in pts):
            continue
        us = [pt[0] for pt in pts]
        vs = [pt[1] for pt in pts]
        avg_depth = sum(pt[2] for pt in pts) / len(pts)
        u0, u1 = max(0.0, min(us)), min(w, max(us))
        v0, v1 = max(0.0, min(vs)), min(h, max(vs))
        bw, bh = u1 - u0, v1 - v0
        if bw < w * 0.08 or bh < h * 0.08:
            continue
        # Penalize heavily clipped projections.
        raw_area = max(1.0, (max(us) - min(us)) * (max(vs) - min(vs)))
        visible_ratio = (bw * bh) / raw_area
        if visible_ratio < 0.55:
            continue
        cx, cy = (u0 + u1) / 2, (v0 + v1) / 2
        center_dist = math.hypot((cx / w) - 0.5, (cy / h) - 0.5)
        area_frac = (bw * bh) / (w * h)
        # Prefer fully visible, decently sized, centered, close-but-not-cramped shots.
        ideal_area = 1.0 - min(1.0, abs(area_frac - 0.35) / 0.45)
        score = visible_ratio * 2.0 + ideal_area * 1.4 - center_dist * 1.2 - min(1.0, avg_depth / 8.0) * 0.4
        if best is None or score > best[0]:
            best = (score, frame, (u0, v0, u1, v1))

    if best is None:
        return None
    _, frame, (u0, v0, u1, v1) = best
    try:
        raw = load_photo(frame["photo"])
        with Image.open(io.BytesIO(raw)) as img:
            img = img.convert("RGB")
            iw, ih = img.size
            sx = iw / frame["width"]
            sy = ih / frame["height"]
            pad_x = (u1 - u0) * 0.16 * sx
            pad_y = (v1 - v0) * 0.16 * sy
            crop_box = (
                max(0, int(u0 * sx - pad_x)),
                max(0, int(v0 * sy - pad_y)),
                min(iw, int(u1 * sx + pad_x)),
                min(ih, int(v1 * sy + pad_y)),
            )
            if crop_box[2] - crop_box[0] < 48 or crop_box[3] - crop_box[1] < 48:
                return None
            cropped = img.crop(crop_box)
            cropped.thumbnail((1024, 1024))
            buf = io.BytesIO()
            cropped.save(buf, format="JPEG", quality=88)
            return buf.getvalue()
    except Exception:
        return None


def bake_floor_ao(room, resolution=256):
    """Bake a soft transparent floor AO + window daylight tint PNG for any polygon room.
    Compatible with both iOS RealityKit overlay and Web Three.js floor overlay.
    """
    if not HAS_PIL:
        return None
    poly = room.get("polygon") or []
    if len(poly) < 3:
        return None
    xs = [p["x"] for p in poly]
    zs = [p["z"] for p in poly]
    min_x, max_x = min(xs), max(xs)
    min_z, max_z = min(zs), max(zs)
    span_x = max(0.1, max_x - min_x)
    span_z = max(0.1, max_z - min_z)

    def to_px(x, z):
        u = (x - min_x) / span_x
        v = (z - min_z) / span_z
        return (u * (resolution - 1), v * (resolution - 1))

    # Build RGB brightness map (white = no occlusion, dark = shadow) then invert to alpha.
    occ = Image.new("L", (resolution, resolution), 0)
    draw = ImageDraw.Draw(occ)

    # Subtle room perimeter wall AO so wall-floor joints feel grounded.
    pts = [to_px(p["x"], p["z"]) for p in poly]
    draw.polygon(pts, outline=135, width=max(4, resolution // 28))

    # Soft contact shadows beneath floor-standing furniture.
    walls = [s["pose"]["y"] - s["size"]["height"] / 2 for s in room.get("surfaces", []) if s.get("kind") == "wall"]
    floor_y = sorted(walls)[len(walls) // 2] if walls else 0.0
    for f in room.get("furniture") or []:
        p, s = f["pose"], f["size"]
        if p["y"] - s["height"] / 2 > floor_y + 0.14:
            continue
        c, sn = math.cos(p["yaw"]), math.sin(p["yaw"])
        hx = s["width"] * 0.56
        hz = s["depth"] * 0.56
        rect = [
            to_px(p["x"] + ax * hx * c + az * hz * sn, p["z"] + az * hz * c - ax * hx * sn)
            for ax, az in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        # Taller/bulkier items cast slightly darker grounded occlusion.
        strength = int(max(95, min(195, 110 + s["height"] * 38)))
        draw.polygon(rect, fill=strength)

    # Two-pass blur produces crisp core + soft ambient falloff.
    tight = occ.filter(ImageFilter.GaussianBlur(radius=max(3, resolution * 0.025)))
    wide = occ.filter(ImageFilter.GaussianBlur(radius=max(8, resolution * 0.075)))

    rgba = Image.new("RGBA", (resolution, resolution), (28, 24, 20, 0))
    tp = tight.load()
    wp = wide.load()
    out = rgba.load()

    # Window glow softens occlusion near windows.
    windows = [s["pose"] for s in room.get("surfaces", []) if s.get("kind") == "window"]
    win_px = [to_px(w["x"], w["z"]) for w in windows]
    rad_sq = (resolution * 0.55) ** 2

    for y in range(resolution):
        for x in range(resolution):
            alpha = int(min(185, tp[x, y] * 0.58 + wp[x, y] * 0.42))
            if win_px and alpha > 0:
                min_d2 = min((x - wx) ** 2 + (y - wy) ** 2 for wx, wy in win_px)
                if min_d2 < rad_sq:
                    alpha = int(alpha * (0.68 + 0.32 * (min_d2 / rad_sq)))
            out[x, y] = (24, 21, 18, alpha)

    buf = io.BytesIO()
    rgba.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def enhance_room(room, store, consent=False):
    """Apply Route A enhancements to a room copy and return summary metadata."""
    updated = json.loads(json.dumps(room))
    frames = []
    if updated.get("frames"):
        try:
            raw = store.media(updated["frames"], "json").read_bytes()
            frames = validate_frames_manifest(json.loads(raw))
        except (ValueError, json.JSONDecodeError):
            try:
                import zipfile
                with zipfile.ZipFile(store.media(updated["frames"], "zip")) as zf:
                    if "frames.json" in zf.namelist():
                        frames = validate_frames_manifest(json.loads(zf.read("frames.json")))
            except Exception:
                frames = []

    def load_photo(uid):
        try:
            return store.media(uid, "jpg").read_bytes()
        except ValueError:
            if updated.get("frames"):
                import zipfile
                with zipfile.ZipFile(store.media(updated["frames"], "zip")) as zf:
                    name = f"{uid}.jpg"
                    if name in zf.namelist():
                        return zf.read(name)
            raise

    # 1. Surface PBR material & tint estimation (preserve client-baked appearance unless AI consent requested).
    existing_app = updated.get("appearance")
    if existing_app and existing_app.get("source") in ("auto", "ai", "manual") and not consent:
        appearance = existing_app
    else:
        appearance = estimate_appearance(updated, frames, load_photo, ai=store.ai, consent=consent)
        updated["appearance"] = appearance

    # 2. Auto-match high-detail library assets & crop reference photos from keyframes.
    wall_bottoms = [
        s["pose"]["y"] - s["size"]["height"] / 2
        for s in updated.get("surfaces", []) if s.get("kind") == "wall"
    ]
    floor_y = sorted(wall_bottoms)[len(wall_bottoms) // 2] if wall_bottoms else None
    matched = 0
    cropped_photos = 0
    for f in updated["furniture"]:
        if not f.get("model") and not f.get("generatedModel") and not f.get("sampleAsset") and not f.get("asset"):
            asset_id, yaw = match_furniture_asset(f, updated.get("name", ""), floor_y=floor_y)
            if asset_id:
                f["asset"] = asset_id
                f["assetYaw"] = yaw
                matched += 1
        if not f.get("photo") and frames:
            jpeg = select_furniture_photo(f, frames, load_photo)
            if jpeg:
                uid = uuid.uuid4().hex
                (store.folder / f"{uid}.jpg").write_bytes(jpeg)
                f["photo"] = uid
                cropped_photos += 1

    # 3. Bake soft arbitrary-polygon floor ambient occlusion PNG (preserve client-baked AO if already present).
    ao_bytes = None
    if not updated.get("floorAO"):
        ao_bytes = bake_floor_ao(updated)
        if ao_bytes:
            ao_id = uuid.uuid4().hex
            (store.folder / f"{ao_id}.png").write_bytes(ao_bytes)
            updated["floorAO"] = ao_id

    return updated, {
        "matchedAssets": matched,
        "croppedPhotos": cropped_photos,
        "appearanceSource": appearance.get("source"),
        "floorAO": bool(updated.get("floorAO")),
    }


class Generator3D:
    """Opt-in external Image-to-3D PBR endpoint (TRELLIS.2 / Hunyuan3D compatible HTTP API).

    Expected request JSON:
      {"image": "data:image/jpeg;base64,...", "format": "glb", "model": "<optional>"}
    Supported responses:
      - Raw binary `model/gltf-binary` GLB bytes
      - JSON `{"glb": "<base64>"}` or `{"data": "<base64>"}`
    """

    def __init__(self):
        base = (os.getenv("IROOM_3D_BASE") or "").strip().rstrip("/")
        self.key = (os.getenv("IROOM_3D_KEY") or "").strip()
        self.model = (os.getenv("IROOM_3D_MODEL") or "trellis-2").strip()
        self.url = None
        self.provider = None
        if base:
            target = urlsplit(base)
            if target.scheme != "https" and not (
                target.scheme == "http" and target.hostname in ("127.0.0.1", "localhost", "::1")
            ):
                raise ValueError("外部 3D 生成服务必须使用 HTTPS 或本地回环地址")
            self.url = base if base.endswith("/generate") else base + "/generate"
            self.provider = f"{target.hostname} · {self.model}"

    def generate_glb(self, photo_bytes):
        if not self.url:
            raise ValueError("尚未配置图生 3D 服务（IROOM_3D_BASE）")
        encoded = base64.b64encode(photo_bytes).decode("ascii")
        payload = {
            "image": "data:image/jpeg;base64," + encoded,
            "format": "glb",
            "model": self.model,
        }
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        request = urllib.request.Request(self.url, json.dumps(payload).encode(), headers)
        try:
            with urllib.request.build_opener(NoRedirect).open(request, timeout=180) as response:
                ctype = (response.headers.get("Content-Type") or "").lower()
                raw = response.read(64 * 1024 * 1024)
            if "json" in ctype:
                body = json.loads(raw)
                b64 = body.get("glb") or body.get("data")
                require(isinstance(b64, str), "3D 服务未返回 GLB 数据")
                glb = base64.b64decode(b64)
            else:
                glb = raw
            require(is_valid_glb(glb), "3D 服务返回的 GLB 文件无效")
            return glb
        except ValueError:
            raise
        except (OSError, KeyError, TypeError) as error:
            raise ValueError("图生 3D 服务不可用或返回错误，请检查服务配置") from error
