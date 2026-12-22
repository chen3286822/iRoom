"""房间几何（米）。在 x,z 平面计算，绕 Y 正向旋转会使平面角减小。"""

import copy
import json
import math
import uuid
from collections import deque
from dataclasses import dataclass


_EPS = 1e-7
_PASSAGE = 0.60
_CLEARANCE = {"door": 0.85, "opening": 0.75, "window": 0.30}


def _number(value):
    if type(value) not in (float, int) or not -1e6 <= value <= 1e6:
        raise ValueError("坐标、角度和尺寸必须是有效数值")
    return float(value)


def _point(p):
    if not isinstance(p, dict):
        raise ValueError("坐标格式无效")
    return _number(p.get("x")), _number(p.get("z"))


def _pose(p):
    point = _point(p)
    return point, _number(p.get("y")), _number(p.get("yaw"))


def _size(obj, surface=False):
    size = obj.get("size")
    if not isinstance(size, dict):
        raise ValueError("缺少尺寸")
    w, h, d = (_number(size.get(k)) for k in ("width", "height", "depth"))
    if min(w, h) <= _EPS or d < 0 or (not surface and d <= _EPS):
        raise ValueError("家具或墙面尺寸无效")
    return w, h, d


def _objects(room, key):
    items = room.get(key, [])
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        raise ValueError("房间数据格式无效")
    return items


def _add(a, b):
    return a[0] + b[0], a[1] + b[1]


def _sub(a, b):
    return a[0] - b[0], a[1] - b[1]


def _mul(a, k):
    return a[0] * k, a[1] * k


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _normal(v):
    return -v[1], v[0]


def _unit(v):
    return _mul(v, 1 / math.hypot(*v))


def _rotate(p, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return p[0] * c + p[1] * s, -p[0] * s + p[1] * c


def _angle(yaw):
    return (yaw + math.pi) % math.tau - math.pi


def _edges(poly):
    return zip(poly, poly[1:] + poly[:1])


def _distance(p, a, b):
    v, u = _sub(b, a), _sub(p, a)
    t = min(1, max(0, _dot(u, v) / _dot(v, v)))
    return math.hypot(*_sub(u, _mul(v, t)))


def _crosses(a, b, c, d):
    ab, cd = _sub(b, a), _sub(d, c)
    s, t = _cross(ab, _sub(c, a)), _cross(ab, _sub(d, a))
    u, v = _cross(cd, _sub(a, c)), _cross(cd, _sub(b, c))
    return min(s, t) < -_EPS < _EPS < max(s, t) and min(u, v) < -_EPS < _EPS < max(u, v)


def _polygon(room):
    if not isinstance(room, dict):
        raise ValueError("房间数据格式无效")
    poly = []
    for p in _objects(room, "polygon"):
        point = _point(p)
        if not poly or math.dist(poly[-1], point) > _EPS:
            poly.append(point)
    if len(poly) > 1 and math.dist(poly[-1], poly[0]) <= _EPS:
        poly.pop()
    area = sum(_cross(a, b) for a, b in _edges(poly))
    if len(poly) < 3 or abs(area) < _EPS:
        raise ValueError("房间轮廓没有有效面积")
    edges = list(_edges(poly))
    for i, (a, b) in enumerate(edges):
        for j, (c, d) in enumerate(edges):
            if j != i and j != (i + 1) % len(poly) and _distance(b, c, d) < _EPS:
                raise ValueError("房间轮廓自交或折返")
            if j > i and _crosses(a, b, c, d):
                raise ValueError("房间轮廓自交")
    return poly if area > 0 else poly[::-1]


def _inside(p, poly, boundary=True):
    x, z = p
    inside = False
    for a, b in _edges(poly):
        if (min(a[0], b[0]) - _EPS <= x <= max(a[0], b[0]) + _EPS
                and min(a[1], b[1]) - _EPS <= z <= max(a[1], b[1]) + _EPS
                and abs(_cross(_sub(p, a), _sub(b, a))) <= _EPS):
            return boundary
        if (a[1] > z) != (b[1] > z):
            if x < a[0] + (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]):
                inside = not inside
    return inside


def _bounds(poly):
    xs, zs = zip(*poly)
    return min(xs), min(zs), max(xs), max(zs)


class _Box:
    """两条局部轴和半尺寸。碰边允许，穿入内部不允许。"""

    def __init__(self, center, yaw, width, depth):
        self.center = center
        self.u = _rotate((1, 0), yaw)
        self.v = _normal(self.u)
        self.w, self.d = width / 2, depth / 2
        self.axes = ((self.u, self.w), (self.v, self.d))
        self.corners = [_add(center, _add(_mul(self.u, i), _mul(self.v, j)))
                        for i in (-self.w, self.w) for j in (-self.d, self.d)]

    def radius(self, axis):
        return self.w * abs(_dot(axis, self.u)) + self.d * abs(_dot(axis, self.v))

    def overlaps(self, other):
        delta = _sub(other.center, self.center)
        for box, target in ((self, other), (other, self)):
            for axis, half in box.axes:
                if abs(_dot(delta, axis)) >= half + target.radius(axis) - _EPS:
                    return False
        return True

    def cuts(self, a, b):
        # 线段与矩形的分离轴：矩形的两轴和线段法线。
        p, q = _sub(a, self.center), _sub(b, self.center)
        for axis, half in self.axes:
            s, t = _dot(p, axis), _dot(q, axis)
            if min(s, t) >= half - _EPS or max(s, t) <= -half + _EPS:
                return False
        n = _normal(_unit(_sub(b, a)))
        return abs(_dot(p, n)) < self.radius(n) - _EPS

    def distance(self, point):
        p = _sub(point, self.center)
        return math.hypot(max(0, abs(_dot(p, self.u)) - self.w),
                          max(0, abs(_dot(p, self.v)) - self.d))


def _furniture_box(item, pose):
    p, _, yaw = _pose(pose)
    w, _, d = _size(item)
    return _Box(p, yaw, w, d)


def _samples(low, high, count):
    step = (high - low) / count
    return [low + step * (i + 0.5) for i in range(count)]


class _Layout:
    def __init__(self, room):
        self.poly = _polygon(room)
        self.edges = list(_edges(self.poly))
        self.items = {}
        self.original = {}
        for item in _objects(room, "furniture"):
            key = item.get("id")
            if not isinstance(key, str) or not key or key in self.items:
                raise ValueError("家具编号无效或重复")
            self.items[key] = item
            self.original[key] = _furniture_box(item, item.get("pose"))
        self.reserved = []
        self.walls = []
        self.solids = []
        self.windows = []
        self.entries = []
        self.grid = None
        for surface in _objects(room, "surfaces"):
            kind = surface.get("kind")
            p, _, yaw = _pose(surface.get("pose"))
            w, _, d = _size(surface, True)
            if kind == "wall":
                wall = _Box(p, yaw, w, d)
                if d > _EPS:
                    self.solids.append(wall)
                for sign in (-1, 1):
                    face = _add(p, _mul(wall.v, sign * wall.d))
                    axis = _mul(wall.u, sign * wall.w)
                    self.walls.append((_sub(face, axis), _add(face, axis)))
            elif isinstance(kind, str) and kind in _CLEARANCE:
                # 扫描面法线可能反向，两侧均预留净距。
                zone = _Box(p, yaw, w + 0.2, d + 2 * _CLEARANCE[kind])
                self.reserved.append(zone)
                if kind == "window":
                    self.windows.append(zone)
                else:
                    if w < _PASSAGE - _EPS:
                        raise ValueError("门或开口宽度不足 60 厘米")
                    self.entries.append((zone, w))
            else:
                raise ValueError("墙面类型无效")

    def violation(self, box):
        if (not all(_inside(p, self.poly) for p in box.corners)
                or any(box.overlaps(wall) for wall in self.solids)
                or any(box.cuts(a, b) for a, b in self.edges + self.walls)):
            return "家具超出房间或穿过墙体"
        if any(box.overlaps(zone) for zone in self.reserved):
            return "家具挡住门窗或开口，净距不足"

    def check(self, boxes):
        placed = []
        for box in boxes.values():
            error = self.violation(box)
            if error:
                raise ValueError(error)
            if any(box.overlaps(other) for other in placed):
                raise ValueError("家具之间存在重叠")
            placed.append(box)
        if not self.connected(placed):
            raise ValueError("门或开口无法通过至少 60 厘米宽的通道连通室内主要空间")

    def _make_grid(self):
        x0, z0, x1, z1 = _bounds(self.poly)
        step = max(0.15, (x1 - x0) / 120, (z1 - z0) / 120)
        xs = _samples(x0, x1, math.ceil((x1 - x0) / step))
        zs = _samples(z0, z1, math.ceil((z1 - z0) / step))
        # 相邻网格中心之间的整段路径也要容纳直径 60cm 的圆。
        radius = math.hypot(_PASSAGE / 2, step / 2)
        cells = {}
        for i, x in enumerate(xs):
            for j, z in enumerate(zs):
                p = (x, z)
                if (_inside(p, self.poly) and all(wall.distance(p) >= radius for wall in self.solids)
                        and all(_distance(p, a, b) >= radius for a, b in self.edges + self.walls)):
                    cells[i, j] = p
        starts = []
        for zone, width in self.entries:
            starts.append({key for key, p in cells.items()
                           if abs(_dot(_sub(p, zone.center), zone.u)) <= max(step, (width - _PASSAGE) / 2)
                           and abs(_dot(_sub(p, zone.center), zone.v)) <= zone.d})
        return cells, starts, radius

    def connected(self, boxes):
        if not self.entries:
            return True
        if self.grid is None:
            self.grid = self._make_grid()
        cells, starts, radius = self.grid
        free = {key for key, p in cells.items() if all(b.distance(p) >= radius for b in boxes)}
        if not free or not starts[0].intersection(free):
            return False
        # 入口的可达区域必须相连且覆盖主要活动区，不只检查门前一小块。
        required = len(free) * 0.8
        queue = deque([next(iter(starts[0] & free))])
        seen = set(queue)
        while queue:
            i, j = queue.popleft()
            for k in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if k in free and k not in seen:
                    seen.add(k)
                    queue.append(k)
        return len(seen) >= required and all(seen & start for start in starts)


def validate(room, poses):
    """校验局部位姿覆盖后的整间房。固定家具和没有改动的家具仍作为障碍。"""
    scene = _Layout(room)
    if not isinstance(poses, dict):
        raise ValueError("家具位姿必须是对象")
    boxes = scene.original.copy()
    for key, pose in poses.items():
        if key not in scene.items:
            raise ValueError("家具不属于当前房间")
        item = scene.items[key]
        if item.get("movable") is not True:
            raise ValueError("不能移动固定家具")
        if not isinstance(pose, dict) or set(pose) != {"x", "y", "z", "yaw"}:
            raise ValueError("家具位姿字段无效")
        if _pose(pose)[1] != item["pose"]["y"]:
            raise ValueError("不能改变家具的高度")
        boxes[key] = _furniture_box(item, pose)
    scene.check(boxes)


_CATEGORIES = {
    "table": ("桌子", "桌", "餐桌", "书桌", "茶几", "写字台", "desk"),
    "desk": ("书桌", "写字台", "办公桌", "电脑桌"),
    "chair": ("椅子", "椅"),
    "sofa": ("沙发",),
    "bed": ("床",),
    "storage": ("柜子", "柜", "书架"),
    "television": ("电视",),
    "refrigerator": ("冰箱",),
}


def _targets(scene, goal):
    matches = {}
    for key, item in scene.items.items():
        category = item.get("category", "").casefold()
        terms = [item.get("name", ""), *item.get("aliases", [])]
        direct = max((len(t) for t in terms if t and t.casefold() in goal), default=0)
        indirect = [t for t in (category, *_CATEGORIES.get(category, ())) if t and t in goal]
        specific = max((len(t) for t in indirect if any(t in name.casefold() for name in terms)), default=0)
        matches[key] = (max(direct, specific), direct, bool(indirect))
    best = max(matches.values(), default=(0, 0, False))
    if not any(best) and any(t in goal for terms in _CATEGORIES.values() for t in terms):
        raise ValueError("没有找到目标家具")
    targets = [k for k, rank in matches.items()
               if rank == best and scene.items[k].get("movable") is True]
    if not targets:
        raise ValueError("没有符合目标的可移动家具")
    return targets


def _activity_center(scene):
    # 凹多边形的包围盒中心可能在房外。选一个远离边界的室内活动中心。
    x0, z0, x1, z1 = _bounds(scene.poly)
    mid = ((x0 + x1) / 2, (z0 + z1) / 2)
    points = [(x, z) for x in _samples(x0, x1, 17) for z in _samples(z0, z1, 17)
              if _inside((x, z), scene.poly)]
    return max(points, default=scene.poly[0], key=lambda p:
               min(_distance(p, a, b) for a, b in scene.edges + scene.walls) - 0.1 * math.dist(p, mid))


def _wall_gap(box, edges):
    return min(min(min(_distance(p, a, b) for p in box.corners), box.distance(a), box.distance(b))
               for a, b in edges)


def _cost(scene, box, mode, center):
    if mode == "window":
        return min(box.distance(win.center) + 0.15 * abs(_dot(_sub(box.center, win.center), win.u))
                   + 0.1 * abs(_dot(box.u, win.v)) for win in scene.windows)
    gap = _wall_gap(box, scene.edges + scene.walls)
    if mode == "wall":
        return gap
    return gap * 0.4 - box.distance(center)


def _placements(scene, item, mode):
    current, y, yaw = _pose(item["pose"])
    w, _, d = _size(item)
    # 沿每条真实边摆放，包含两端和当前位置的投影；无需假设墙与世界坐标轴对齐。
    for a, b in scene.edges + scene.walls:
        length = math.dist(a, b)
        u = _unit(_sub(b, a))
        v = _normal(u)
        for turn, along, depth in ((0, w, d), (math.pi / 2, d, w)):
            angle = turn - math.atan2(u[1], u[0])
            if math.cos(angle - yaw) < 0:
                angle += math.pi
            low, high = along / 2, length - along / 2
            if high < low:
                continue
            closest = min(high, max(low, _dot(_sub(current, a), u)))
            offsets = [closest, low, high, *_samples(low, high, min(13, 1 + int(length / 0.4)))]
            for t in offsets:
                p = _add(_add(a, _mul(u, t)), _mul(v, depth / 2))
                yield dict(x=p[0], y=y, z=p[1], yaw=_angle(angle))

    if mode == "window":
        for win in scene.windows:
            for turn, along, depth in ((0, w, d), (math.pi / 2, d, w)):
                angle = turn - math.atan2(win.u[1], win.u[0])
                if math.cos(angle - yaw) < 0:
                    angle += math.pi
                for sign in (-1, 1):
                    for t in (0, -0.30, 0.30, -win.w, win.w, -win.w - along / 2, win.w + along / 2):
                        p = _add(_add(win.center, _mul(win.u, t)), _mul(win.v, sign * (win.d + depth / 2)))
                        yield dict(x=p[0], y=y, z=p[1], yaw=_angle(angle))
    if mode != "wall":
        x0, z0, x1, z1 = _bounds(scene.poly)
        for x in _samples(x0, x1, min(12, 1 + int((x1 - x0) / 0.4))):
            for z in _samples(z0, z1, min(12, 1 + int((z1 - z0) / 0.4))):
                for angle in (yaw, yaw + math.pi / 2):
                    yield dict(x=x, y=y, z=z, yaw=_angle(angle))


def suggest(room, goal):
    """按目标搜索、打分，再对候选执行与手调相同的整房校验。"""
    if not isinstance(goal, str):
        raise ValueError("布局目标必须是文字")
    goal = goal.casefold()
    mode = "window" if "窗" in goal or "window" in goal else (
        "wall" if "墙" in goal or "wall" in goal else "space")
    scene = _Layout(room)
    keys = _targets(scene, goal)
    if mode == "window" and not scene.windows:
        raise ValueError("未扫描到窗户，无法生成靠窗方案")
    center = _activity_center(scene) if mode == "space" else None
    ranked = []
    for key in keys:
        item = scene.items[key]
        old = scene.original[key]
        before = _cost(scene, old, mode, center)
        others = [b for k, b in scene.original.items() if k != key]
        invalid = scene.violation(old) or any(old.overlaps(b) for b in others)
        seen = set()
        for pose in _placements(scene, item, mode):
            stamp = tuple(round(v, 5) for v in pose.values())
            if stamp in seen:
                continue
            seen.add(stamp)
            box = _furniture_box(item, pose)
            travel = math.dist(box.center, old.center)
            if travel < 0.05 and abs(_dot(old.u, box.u)) > 0.999:
                continue
            if any(box.overlaps(b) for b in others) or scene.violation(box):
                continue
            improvement = before - _cost(scene, box, mode, center)
            if not invalid and improvement < 0.01:
                continue
            score = improvement - 0.01 * travel - 0.03 * (1 - abs(_dot(old.u, box.u)))
            ranked.append((score, key, pose, box))

    label = {"window": "靠窗", "wall": "靠墙", "space": "腾出活动空间"}[mode]
    results = []
    ranked.sort(key=lambda row: -row[0])

    def offer(moves):
        boxes = {**scene.original, **{k: b for k, (p, b) in moves.items()}}
        try:
            scene.check(boxes)
        except ValueError:
            return False
        title = f"{label} · 移动 {len(moves)} 件（{len(results) + 1}）"
        results.append({"title": title, "poses": {k: p for k, (p, b) in moves.items()}})
        return True

    if mode == "space" and len(keys) > 1:
        # 优先疏散活动中心附近的多件家具，再保留只移动一件的低成本备选。
        moves = {}
        for score, key, pose, box in ranked:
            if score <= 0 or len(moves) == 3:
                break
            if key not in moves and not any(box.overlaps(other) for _, other in moves.values()):
                moves[key] = (pose, box)
        if len(moves) > 1:
            offer(moves)

    chosen = []
    for _, key, pose, box in ranked:
        if any(key == k and math.dist(box.center, b.center) < 0.35 for k, b in chosen):
            continue
        if offer({key: (pose, box)}):
            chosen.append((key, box))
        if len(results) == 3:
            break
    if not results:
        raise ValueError("没有找到满足目标和通行要求的安全布局，请调整目标或补扫")
    return results


def _overlap(first, second):
    """简单多边形有公共内部；共墙、共顶点不是重叠。两轮廓均已统一绕序。"""
    x0, z0, x1, z1 = _bounds(first)
    u0, v0, u1, v1 = _bounds(second)
    if min(x1, u1) - max(x0, u0) <= _EPS or min(z1, v1) - max(z0, v0) <= _EPS:
        return False
    for a, b in _edges(first):
        ab = _sub(b, a)
        for c, d in _edges(second):
            if _crosses(a, b, c, d):
                return True
            # 两条共线边同向，表示两间房的内部在同一侧。
            s, t = _sub(c, a), _sub(d, a)
            if abs(_cross(ab, s)) <= _EPS and abs(_cross(ab, t)) <= _EPS:
                if min(_dot(ab, t), _dot(ab, ab)) > max(0, _dot(ab, s)) + _EPS:
                    return True
    for poly, other in ((first, second), (second, first)):
        for a, b in _edges(poly):
            if _inside(a, other, False):
                return True
            # 端点恰好压在凹角时，按边上的顶点分段，检查每段内部。
            points = [a] + sorted((p for p in other if _distance(p, a, b) < _EPS),
                                  key=lambda p: math.dist(p, a)) + [b]
            for p, q in zip(points, points[1:]):
                if _inside(_mul(_add(p, q), 0.5), other, False):
                    return True
    return False


@dataclass(frozen=True)
class _Portal:
    kind: str
    center: tuple
    inward: tuple
    axis: tuple
    width: float
    height: float
    floor: float

    def summary(self):
        return [self.kind, round(self.width, 3), round(self.height, 3)]


def _portals(room, poly, siblings):
    portals = []
    surfaces = _objects(room, "surfaces")
    # 与 iOS 渲染的楼面一致，只有缺少墙面时才以门槛为准。
    levels = sorted(_pose(s.get("pose"))[1] - _size(s, True)[1] / 2
                    for s in surfaces if s.get("kind") == "wall")
    for surface in surfaces:
        kind = surface.get("kind")
        if kind not in ("door", "opening"):
            continue
        p, y, yaw = _pose(surface.get("pose"))
        w, h, _ = _size(surface, True)
        floor = levels[len(levels) // 2] if levels else y - h / 2
        if w < _PASSAGE or h < 1.70 or abs(y - h / 2 - floor) > 0.15:
            continue
        axis = _rotate((1, 0), yaw)
        # 用轮廓绕序确定室内一侧，不能依赖扫描面可能翻转的法线。
        a, b = min(_edges(poly), key=lambda e: _distance(p, *e))
        tangent = _unit(_sub(b, a))
        inward = _normal(tangent)
        if _distance(p, a, b) > 0.08 or abs(_dot(axis, tangent)) < math.cos(math.radians(5)):
            continue
        center = _sub(p, _mul(inward, _dot(_sub(p, a), inward)))
        # 整个门洞要落在同一段外边界上，且不能已通往本组另一间房。
        valid = True
        for i in range(9):
            q = _add(center, _mul(tangent, (w - 0.06) * (i / 8 - 0.5)))
            out = _sub(q, _mul(inward, 0.08))
            if (not _inside(_add(q, _mul(inward, 0.08)), poly, False)
                    or _inside(out, poly) or any(_inside(out, other) for other in siblings)):
                valid = False
                break
        if valid:
            portals.append(_Portal(kind, center, inward, axis, w, h, floor))
    return portals


@dataclass(frozen=True)
class _Transform:
    source: tuple
    target: tuple
    yaw: float
    dy: float

    def point(self, p):
        return _add(self.target, _rotate(_sub(p, self.source), self.yaw))

    def apply(self, room, group):
        room["group"] = group
        for vertex in room["polygon"]:
            vertex["x"], vertex["z"] = self.point(_point(vertex))
        for obj in _objects(room, "surfaces") + _objects(room, "furniture"):
            p, y, yaw = _pose(obj.get("pose"))
            x, z = self.point(p)
            obj["pose"] = dict(x=x, y=y + self.dy, z=z, yaw=_angle(yaw + self.yaw))


def _match(a, b, fixed, moving):
    dw, dh = abs(a.width - b.width), abs(a.height - b.height)
    if dw > min(0.10, 0.10 * min(a.width, b.width)) or dh > 0.12:
        return None
    if a.kind != b.kind and (dw > 0.04 or dh > 0.06):
        return None
    # 先让两个房间的室内方向相反，再检验真实扫描面的宽轴是否一致。
    yaw = math.atan2(-_cross(a.inward, b.inward), -_dot(a.inward, b.inward))
    transform = _Transform(b.center, a.center, yaw, a.floor - b.floor)
    alignment = abs(_dot(a.axis, _rotate(b.axis, yaw)))
    error = math.degrees(math.acos(min(1, alignment)))
    if error > 5:
        return None
    for poly in moving:
        projected = [transform.point(p) for p in poly]
        if any(_overlap(projected, other) for other in fixed):
            return None
    score = dw + dh * 0.5 + 0.005 * error
    summary = {"a": a.summary(), "b": b.summary(), "axisErrorDegrees": round(error, 2)}
    return score, transform, summary


def stitch(rooms, base_id, other_id, ask):
    """只允许模型从本地校验后的候选编号中选取，绝不采用模型提供的坐标。"""
    if not isinstance(rooms, list) or not all(isinstance(r, dict) for r in rooms):
        raise ValueError("房间列表无效")

    def group(room_id):
        matches = [r for r in rooms if r.get("id") == room_id]
        if len(matches) != 1 or not matches[0].get("group"):
            raise ValueError("房间不存在或扫描组无效")
        room = matches[0]
        poly = _polygon(room)
        siblings = [_polygon(r) for r in rooms if r is not room and r.get("group") == room["group"]]
        return room["group"], [poly, *siblings], _portals(room, poly, siblings)

    base, fixed, first = group(base_id)
    other, moving, second = group(other_id)
    if base == other:
        raise ValueError("两间房已在同一扫描组中")
    if len(first) * len(second) > 128:
        raise ValueError("门洞组合过多，无法可靠判断，请补扫")
    candidates = []
    for a in first:
        for b in second:
            match = _match(a, b, fixed, moving)
            if match:
                candidates.append(match)
    if not candidates:
        raise ValueError("没有尺寸和朝向匹配且两组房间不重叠的门洞或开口")
    ranking = sorted(range(len(candidates)), key=lambda i: candidates[i][0])
    best = ranking[0]
    if len(ranking) > 1 and candidates[ranking[1]][0] - candidates[best][0] < 0.04:
        raise ValueError("有多组相似的门洞或开口，无法唯一判断，请连续补扫")
    summaries = [dict(candidate=i, **row[2]) for i, row in enumerate(candidates)]
    prompt = (
        "审核同层两个扫描组的连接口。候选均已在本地对齐室内法线至反向，并排除房间重叠。"
        "a,b 为[类型,宽米,高米]，axisErrorDegrees 为对齐后宽轴夹角误差。"
        "按类型、尺寸和朝向选择唯一可靠的匹配。不能确定则 candidate 返回 null。"
        '只返回 JSON {"candidate":整数编号或null,"confidence":0到1的数值}。候选：'
        + json.dumps(summaries, separators=(",", ":"))
    )
    try:
        result = ask(prompt)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("模型调用失败，未拼接房间") from exc
    if not isinstance(result, dict):
        raise ValueError("模型未返回有效的匹配结果")
    index, confidence = result.get("candidate"), result.get("confidence")
    if (type(index) is not int or index != best
            or type(confidence) not in (int, float) or not 0.85 <= confidence <= 1):
        raise ValueError("模型未确认唯一的最佳几何匹配或置信度不足，请补扫")
    transform = candidates[index][1]
    output = copy.deepcopy(rooms)
    for room in output:
        if room.get("group") == other:
            transform.apply(room, base)
    return output


def _poly_area(poly):
    return abs(sum(_cross(a, b) for a, b in _edges(poly))) / 2


def _poly_centroid(poly):
    twice = sum(_cross(a, b) for a, b in _edges(poly))
    if abs(twice) <= _EPS:
        return sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly)
    cx = sum((a[0] + b[0]) * _cross(a, b) for a, b in _edges(poly)) / (3 * twice)
    cz = sum((a[1] + b[1]) * _cross(a, b) for a, b in _edges(poly)) / (3 * twice)
    return cx, cz


def _clean_ring(points):
    ring = []
    for p in points:
        if not ring or math.dist(ring[-1], p) > 1e-4:
            ring.append(p)
    if len(ring) > 1 and math.dist(ring[-1], ring[0]) <= 1e-4:
        ring.pop()
    # 移除共线冗余中间点，避免微小抖动造成自交或零面积退化。
    changed = True
    while changed and len(ring) >= 3:
        changed = False
        n = len(ring)
        for i in range(n):
            a, b, c = ring[(i - 1) % n], ring[i], ring[(i + 1) % n]
            ab, bc = _sub(b, a), _sub(c, b)
            if abs(_cross(ab, bc)) <= 1e-5 * max(1.0, math.hypot(*ab) * math.hypot(*bc)) and _dot(ab, bc) >= 0:
                ring.pop(i)
                changed = True
                break
    return ring


def _find_cut_chord(poly, a, b):
    length = math.dist(a, b)
    if length < 0.2:
        raise ValueError("切分线太短，请拉长一些再确认")
    d = _unit(_sub(b, a))
    # 找无限直线与多边形边界的所有交点，并记录落在哪条边上。
    hits = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        pq = _sub(q, p)
        denom = _cross(d, pq)
        if abs(denom) <= 1e-8:
            continue
        pa = _sub(p, a)
        t = _cross(pa, pq) / denom
        s = _cross(pa, d) / denom
        if -1e-5 <= s <= 1.0 + 1e-5:
            s = min(1.0, max(0.0, s))
            pt = _add(p, _mul(pq, s))
            hits.append((t, pt, i, s))
    hits.sort(key=lambda item: item[0])
    # 合并穿过同一顶点的重复交点。
    unique = []
    for item in hits:
        if not unique or abs(item[0] - unique[-1][0]) > 1e-4:
            unique.append(item)
    if len(unique) < 2:
        raise ValueError("切分线需要穿过房间内部两侧边界")
    mid_t = length / 2
    chords = []
    for u, v in zip(unique, unique[1:]):
        span = v[0] - u[0]
        if span < 0.2:
            continue
        mid = _add(a, _mul(d, (u[0] + v[0]) / 2))
        if _inside(mid, poly, boundary=False):
            overlap = max(0.0, min(v[0], length) - max(u[0], 0.0))
            dist_mid = 0.0 if u[0] <= mid_t <= v[0] else min(abs(mid_t - u[0]), abs(mid_t - v[0]))
            chords.append((overlap > 0, -dist_mid, overlap, u, v))
    if not chords:
        raise ValueError("切分线没有穿过房间内部")
    chords.sort(key=lambda c: (c[0], c[1], c[2]), reverse=True)
    return chords[0][3], chords[0][4]


def _insert_and_split(poly, u, v):
    # 在多边形环上按边位置顺序插入两个端点（避免浮点误差影响环序）。
    ring = list(poly)
    points = []
    for idx in range(len(ring)):
        points.append(("p", idx, ring[idx]))
        on_edge = []
        for tag, hit in (("u", u), ("v", v)):
            _, pt, edge, s = hit
            if edge == idx:
                if math.dist(pt, ring[idx]) <= 1e-4:
                    on_edge.append((0.0, tag, ring[idx], True))
                elif math.dist(pt, ring[(idx + 1) % len(ring)]) <= 1e-4:
                    on_edge.append((1.0, tag, ring[(idx + 1) % len(ring)], True))
                else:
                    on_edge.append((s, tag, pt, False))
        on_edge.sort(key=lambda row: row[0])
        for _, tag, pt, snapped in on_edge:
            points.append((tag, idx, pt))
    # 找出 u 和 v 在扩展列表中的唯一位置。
    u_pos = next(i for i, item in enumerate(points) if item[0] == "u")
    v_pos = next(i for i, item in enumerate(points) if item[0] == "v")
    if u_pos == v_pos:
        raise ValueError("切分端点重合")
    if u_pos > v_pos:
        u_pos, v_pos = v_pos, u_pos
    pts = [item[2] for item in points]
    first = _clean_ring(pts[u_pos:v_pos + 1])
    second = _clean_ring(pts[v_pos:] + pts[:u_pos + 1])
    return first, second


def _split_surface_segment(surface, p0, p1):
    """若墙体明显跨越切分线，按交点拆成两段；返回 (side, segment_dict) 列表。"""
    center, y, yaw = _pose(surface.get("pose"))
    w, h, d = _size(surface, True)
    axis = _rotate((1, 0), yaw)
    chord = _sub(p1, p0)
    chord_len = math.hypot(*chord)
    if chord_len <= _EPS:
        return []
    e0 = _sub(center, _mul(axis, w / 2))
    e1 = _add(center, _mul(axis, w / 2))
    s0 = _cross(chord, _sub(e0, p0))
    s1 = _cross(chord, _sub(e1, p0))
    # 只有墙段两端明确落在切分线两侧，且交点落在切分弦范围内时才切墙。
    if s0 * s1 < -(_EPS * chord_len) ** 2:
        denom = _cross(chord, _sub(e1, e0))
        if abs(denom) > 1e-8:
            t = _cross(_sub(e0, p0), _sub(e1, e0)) / denom
            alpha = _cross(_sub(e0, p0), chord) / denom
            if -0.15 <= t <= 1.15 and 0.05 < alpha < 0.95:
                split_pt = _add(e0, _mul(_sub(e1, e0), alpha))
                parts = []
                for start, end, side in ((e0, split_pt, 1 if s0 > 0 else -1), (split_pt, e1, 1 if s1 > 0 else -1)):
                    seg_w = math.dist(start, end)
                    if seg_w >= 0.08:
                        mid = _mul(_add(start, end), 0.5)
                        seg = copy.deepcopy(surface)
                        seg["pose"] = dict(x=mid[0], y=y, z=mid[1], yaw=yaw)
                        seg["size"] = dict(width=seg_w, height=h, depth=d)
                        parts.append((side, seg))
                if parts:
                    return parts
    return None


def split(room, a, b, name_a, name_b):
    """按 2D 切分线段将单个房间拆分为两个共享同一 group 的有效房间。"""
    if not isinstance(room, dict):
        raise ValueError("房间数据格式无效")
    poly = _polygon(room)
    pa, pb = _point(a), _point(b)
    u, v = _find_cut_chord(poly, pa, pb)
    p0, p1 = u[1], v[1]
    raw_1, raw_2 = _insert_and_split(poly, u, v)
    if len(raw_1) < 3 or len(raw_2) < 3:
        raise ValueError("切分后轮廓顶点不足，请调整切分线")
    poly_1 = _polygon({"polygon": [{"x": x, "z": z} for x, z in raw_1]})
    poly_2 = _polygon({"polygon": [{"x": x, "z": z} for x, z in raw_2]})
    if _poly_area(poly_1) < 0.25 or _poly_area(poly_2) < 0.25:
        raise ValueError("切分后的房间面积过小（需大于 0.25 平方米）")

    line_vec = _sub(pb, pa)
    c1 = _poly_centroid(poly_1)
    side_1 = _cross(line_vec, _sub(c1, pa))
    if side_1 >= 0:
        poly_a, poly_b = poly_1, poly_2
    else:
        poly_a, poly_b = poly_2, poly_1

    def side_of(point):
        in_a = _inside(point, poly_a, boundary=False)
        in_b = _inside(point, poly_b, boundary=False)
        if in_a and not in_b:
            return 1
        if in_b and not in_a:
            return -1
        cross_val = _cross(line_vec, _sub(point, pa))
        if abs(cross_val) > _EPS:
            return 1 if cross_val > 0 else -1
        da = min(_distance(point, x, y) for x, y in _edges(poly_a))
        db = min(_distance(point, x, y) for x, y in _edges(poly_b))
        return 1 if da <= db else -1

    chord_dir = _unit(_sub(p1, p0))
    surf_a, surf_b = [], []
    used_ids = {room["id"]}

    def fresh_id(prefix=""):
        while True:
            uid = (prefix + uuid.uuid4().hex)[:64]
            if uid not in used_ids:
                used_ids.add(uid)
                return uid

    for surface in _objects(room, "surfaces"):
        kind = surface.get("kind")
        p, _, yaw = _pose(surface.get("pose"))
        used_ids.add(surface["id"])
        if kind in ("door", "opening", "window"):
            axis = _rotate((1, 0), yaw)
            if _distance(p, p0, p1) <= 0.25 and abs(_dot(axis, chord_dir)) >= 0.7:
                copy_a = copy.deepcopy(surface)
                copy_b = copy.deepcopy(surface)
                copy_b["id"] = fresh_id()
                surf_a.append(copy_a)
                surf_b.append(copy_b)
                continue
        if kind == "wall":
            pieces = _split_surface_segment(surface, p0, p1)
            if pieces is not None:
                assigned_a = False
                assigned_b = False
                for _, seg in pieces:
                    seg_p, _, _ = _pose(seg.get("pose"))
                    if side_of(seg_p) >= 0:
                        if assigned_a:
                            seg["id"] = fresh_id()
                        assigned_a = True
                        surf_a.append(seg)
                    else:
                        if assigned_b or assigned_a:
                            seg["id"] = fresh_id()
                        assigned_b = True
                        surf_b.append(seg)
                continue
        if side_of(p) >= 0:
            surf_a.append(copy.deepcopy(surface))
        else:
            surf_b.append(copy.deepcopy(surface))

    furn_a, furn_b = [], []
    for item in _objects(room, "furniture"):
        p, _, _ = _pose(item.get("pose"))
        if side_of(p) >= 0:
            furn_a.append(copy.deepcopy(item))
        else:
            furn_b.append(copy.deepcopy(item))

    room_a = dict(
        id=room["id"],
        name=name_a,
        group=room["group"],
        polygon=[{"x": x, "z": z} for x, z in poly_a],
        surfaces=surf_a,
        furniture=furn_a,
        usdz=room.get("usdz"),
        raw=room.get("raw"),
        structure=room.get("structure"),
    )
    room_b = dict(
        id=fresh_id(),
        name=name_b,
        group=room["group"],
        polygon=[{"x": x, "z": z} for x, z in poly_b],
        surfaces=surf_b,
        furniture=furn_b,
        usdz=room.get("usdz"),
        raw=room.get("raw"),
        structure=room.get("structure"),
    )
    return room_a, room_b


def _room_floor(room):
    surfaces = _objects(room, "surfaces")
    levels = sorted(_pose(s.get("pose"))[1] - _size(s, True)[1] / 2
                    for s in surfaces if s.get("kind") == "wall")
    if levels:
        return levels[len(levels) // 2]
    openings = [_pose(s.get("pose"))[1] - _size(s, True)[1] / 2
                for s in surfaces if s.get("kind") in ("door", "opening")]
    if openings:
        return min(openings)
    furn = [_pose(f.get("pose"))[1] - _size(f)[1] / 2 for f in _objects(room, "furniture")]
    return min(furn) if furn else 0.0


def _portal_from_surface(room, poly, surface_id):
    matches = [s for s in _objects(room, "surfaces") if s.get("id") == surface_id]
    if len(matches) != 1:
        raise ValueError("所选门洞不存在")
    surface = matches[0]
    kind = surface.get("kind")
    if kind not in ("door", "opening"):
        raise ValueError("请选择门或开口作为拼合连接口")
    p, y, yaw = _pose(surface.get("pose"))
    w, h, _ = _size(surface, True)
    axis = _rotate((1, 0), yaw)
    a, b = min(_edges(poly), key=lambda e: _distance(p, *e))
    tangent = _unit(_sub(b, a))
    inward = _normal(tangent)
    center = _sub(p, _mul(inward, _dot(_sub(p, a), inward))) if _distance(p, a, b) <= 0.15 else p
    return _Portal(kind, center, inward, axis, w, h, _room_floor(room))


def compose(rooms, base_id, other_id, offset=None, portal_pair=None):
    """将 other 所在扫描组通过手动位姿变换或指定门洞对齐并入 base 所在组，不依赖外部 AI。"""
    if not isinstance(rooms, list) or not all(isinstance(r, dict) for r in rooms):
        raise ValueError("房间列表无效")
    if (offset is None) == (portal_pair is None):
        raise ValueError("请指定自由摆放偏移或一对门洞连接口")

    def group_info(room_id):
        matches = [r for r in rooms if r.get("id") == room_id]
        if len(matches) != 1 or not matches[0].get("group"):
            raise ValueError("房间不存在或扫描组无效")
        room = matches[0]
        poly = _polygon(room)
        siblings = [_polygon(r) for r in rooms if r is not room and r.get("group") == room["group"]]
        return room, room["group"], poly, [poly, *siblings]

    base_room, base_group, base_poly, fixed = group_info(base_id)
    other_room, other_group, other_poly, moving = group_info(other_id)
    if base_group == other_group:
        raise ValueError("两间房已在同一扫描组中")

    dy = _room_floor(base_room) - _room_floor(other_room)
    if portal_pair is not None:
        if not isinstance(portal_pair, (list, tuple)) or len(portal_pair) != 2:
            raise ValueError("门洞参数无效")
        a = _portal_from_surface(base_room, base_poly, portal_pair[0])
        b = _portal_from_surface(other_room, other_poly, portal_pair[1])
        yaw = math.atan2(-_cross(a.inward, b.inward), -_dot(a.inward, b.inward))
        transform = _Transform(b.center, a.center, yaw, dy)
        overlap_msg = "对齐后两个扫描组存在重叠，请选择其他门洞或改用自由摆放"
    else:
        if not isinstance(offset, dict):
            raise ValueError("偏移参数无效")
        dx = _number(offset.get("x", 0))
        dz = _number(offset.get("z", 0))
        yaw = _angle(_number(offset.get("yaw", 0)))
        transform = _Transform((0.0, 0.0), (dx, dz), yaw, dy)
        overlap_msg = "调整后房间与现有扫描组重叠，请移动到不重叠的位置"

    for poly in moving:
        projected = [transform.point(p) for p in poly]
        if any(_overlap(projected, target) for target in fixed):
            raise ValueError(overlap_msg)

    output = copy.deepcopy(rooms)
    for room in output:
        if room.get("group") == other_group:
            transform.apply(room, base_group)
    return output

