"""在项目根目录运行 python3 -B -m unittest discover -s AITest/Geometry -v。"""

import json
import math
import unittest
from copy import deepcopy
from unittest.mock import Mock

from server.geometry import compose, split, stitch, suggest, validate


def pose(x, z, yaw=0, y=0.4):
    return dict(x=x, y=y, z=z, yaw=yaw)


def room(key="living", group="scanA", points=((0, 0), (5, 0), (5, 4), (0, 4))):
    return dict(id=key, group=group, name="家人卧室", surfaces=[], furniture=[],
                polygon=[dict(x=x, z=z) for x, z in points], raw="scanPackage", usdz="scanModel")


def furniture(key, x, z, width=0.8, depth=0.6, yaw=0, movable=True, name="书桌", category="table"):
    return dict(id=key, name=name, category=category, movable=movable, pose=pose(x, z, yaw),
                size=dict(width=width, height=0.8, depth=depth), photo="privatePhoto",
                model="privateModel", aliases=[], attributes=[], containers=[])


def surface(kind, x, z, yaw=0, width=0.9, height=2.1, floor=0, key="privateID"):
    return dict(id=key, kind=kind, pose=pose(x, z, yaw, floor + height / 2),
                size=dict(width=width, height=height, depth=0))


class LayoutTest(unittest.TestCase):
    def setUp(self):
        self.room = room()
        self.room["furniture"] = [
            furniture("desk", 2.5, 2, 1.2, 0.6),
            furniture("cabinet", 0.6, 3.5, 1, 0.8, movable=False, name="衣柜", category="storage"),
        ]
        self.room["surfaces"] = [
            surface("door", 2, 0),
            surface("window", 5, 2, math.pi / 2, 1.6, 1.2, 0.85, "east"),
            surface("opening", 3.5, 4, width=1.2, key="hall"),
        ]

    def test_pose_contract_and_immutability(self):
        initial = deepcopy(self.room)
        change = {"desk": pose(3, 2, math.pi / 4)}
        self.assertIsNone(validate(self.room, change))
        self.assertEqual(initial, self.room)
        self.assertEqual(change, {"desk": pose(3, 2, math.pi / 4)})
        for bad in ({"cabinet": pose(2, 2)}, {"unknown": pose(1, 1)}, None,
                    {"desk": pose(3, 2, y=0.401)}, {"desk": pose(True, 2)},
                    {"desk": pose(3, float("nan"))}, {"desk": pose(3, 2, math.inf)},
                    {"desk": {"x": 3, "y": 0.4, "z": 2}}, {"desk": dict(pose(3, 2), width=3)}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate(self.room, bad)

    def test_rotated_collisions_and_touching(self):
        r = room()
        r["furniture"] = [furniture("a", 2, 2, 2, 0.4, math.pi / 4),
                          furniture("b", 4, 3, 2, 0.4)]
        # 两个包围盒在世界坐标系投影重合，在局部坐标系只碰边。
        offset = 0.4 / math.sqrt(2)
        validate(r, {"b": pose(2 + offset, 2 + offset, math.pi / 4)})
        for p in (pose(2 + offset - 0.01, 2 + offset, math.pi / 4),
                  pose(2, 2, -math.pi / 4), pose(0.7, 1, math.pi / 4)):
            with self.subTest(p=p), self.assertRaises(ValueError):
                validate(r, {"b": p})
        validate(r, {"a": pose(1, 1), "b": pose(3, 1)})
        with self.assertRaisesRegex(ValueError, "重叠"):
            validate(r, {"a": pose(1, 1), "b": pose(2.99, 1)})

    def test_concavity_crossed_even_with_all_corners_inside(self):
        r = room(points=((0, 0), (0, 5), (2, 5), (2, 2), (2.3, 2), (2.3, 5), (5, 5), (5, 0), (0, 0)))
        r["furniture"] = [furniture("a", 2.5, 1, 3, 0.6)]
        validate(r, {"a": pose(2.5, 1.7)})
        with self.assertRaisesRegex(ValueError, "超出"):
            validate(r, {"a": pose(2.5, 4)})
        validate(r, {"a": pose(1, 2.5, math.pi / 2)})
        for opt in suggest(r, "靠墙"):
            validate(r, opt["poses"])

    def test_invalid_boundary_and_internal_wall(self):
        for points in ((), ((0, 0), (0, 1), (0, 2)), ((0, 0), (5, 4), (0, 4), (4, 0))):
            with self.assertRaises(ValueError):
                validate(room(points=points), {})
        self.room["surfaces"].append(surface("wall", 3, 2, math.pi / 2, 1.8))
        with self.assertRaisesRegex(ValueError, "墙"):
            validate(self.room, {"desk": pose(3, 2)})

    def test_doors_windows_openings_and_fixed_obstacles(self):
        for p in (pose(2, 1), pose(4.2, 2), pose(3.5, 3.1), pose(0.7, 3.4)):
            with self.subTest(p=p), self.assertRaises(ValueError):
                validate(self.room, {"desk": p})
        validate(self.room, {"desk": pose(4.1, 2)})

    def test_access_between_doors_requires_a_real_path(self):
        r = room()
        r["surfaces"] = [surface("opening", 2.5, 0), surface("door", 2.5, 4)]
        r["furniture"] = [furniture("shelf", 2.5, 2, 4.1, 0.5)]
        with self.assertRaisesRegex(ValueError, "通道"):
            validate(r, {"shelf": pose(2.5, 2)})
        validate(r, {"shelf": pose(2.05, 2)})
        r["surfaces"].pop()
        with self.assertRaisesRegex(ValueError, "通道"):
            validate(r, {"shelf": pose(2.5, 2)})
        with self.assertRaisesRegex(ValueError, "通道"):
            validate(r, {"shelf": pose(2.5, 1.25)})

    def test_wall_thickness_and_private_name(self):
        r = room()
        wall = surface("wall", 2.5, 0, width=5)
        wall["size"]["depth"] = 0.2
        r["surfaces"] = [wall]
        r["furniture"] = [furniture("desk", 2.5, 1, name="外婆的书桌")]
        with self.assertRaisesRegex(ValueError, "墙"):
            validate(r, {"desk": pose(2.5, 0.3)})
        option = suggest(r, "书桌靠墙")[0]
        self.assertNotIn("外婆", option["title"])
        self.assertAlmostEqual(option["poses"]["desk"]["z"], 0.4)
        validate(r, option["poses"])

    def test_suggestions_change_only_target_and_improve(self):
        original = deepcopy(self.room)
        self.room["furniture"][0]["aliases"] = ["工作台"]
        for goal in ("工作台靠窗", "书桌靠墙", "腾出活动空间", "move desk to window"):
            with self.subTest(goal=goal):
                options = suggest(self.room, goal)
                self.assertIn(len(options), (1, 2, 3))
                self.assertEqual(len(options), len({json.dumps(o["poses"]) for o in options}))
                for option in options:
                    self.assertTrue(option["title"])
                    self.assertEqual(set(option["poses"]), {"desk"})
                    p = option["poses"]["desk"]
                    self.assertEqual(p["y"], 0.4)
                    self.assertNotEqual(p, pose(2.5, 2))
                    validate(self.room, option["poses"])
                p = options[0]["poses"]["desk"]
                if "窗" in goal or "window" in goal:
                    self.assertGreater(p["x"], 4)
                    self.assertAlmostEqual(p["z"], 2)
                elif "墙" in goal:
                    self.assertLessEqual(min(p["x"], 5 - p["x"], p["z"], 4 - p["z"]), 0.61)
                else:
                    self.assertGreater(math.dist((p["x"], p["z"]), (2.5, 2)), 1.5)
        self.room["furniture"][0]["aliases"] = []
        self.assertEqual(original, self.room)

    def test_multi_move_space_and_specific_window_goal(self):
        self.room["furniture"].append(furniture("round", 3.8, 2, name="餐桌"))
        for option in suggest(self.room, "书桌靠窗"):
            self.assertEqual(set(option["poses"]), {"desk"})
        options = suggest(self.room, "客厅更宽敞")
        self.assertEqual(set(options[0]["poses"]), {"desk", "round"})
        for option in options:
            validate(self.room, option["poses"])
            self.assertNotIn("cabinet", option["poses"])

    def test_longest_matching_furniture_name(self):
        r = room()
        r["furniture"] = [furniture("d", 1, 1, name="外婆的书桌"), furniture("t", 3.5, 3, name="餐桌")]
        r["surfaces"] = [surface("window", 2.5, 0, width=1.8)]
        for option in suggest(r, "书桌靠窗"):
            self.assertEqual(set(option["poses"]), {"d"})

    def test_reject_no_solution(self):
        with self.assertRaises(ValueError):
            suggest(self.room, "衣柜靠窗")
        self.room["surfaces"] = []
        with self.assertRaises(ValueError):
            suggest(self.room, "书桌靠窗")
        self.room["furniture"][0]["movable"] = False
        with self.assertRaises(ValueError):
            suggest(self.room, "更宽敞")
        self.room["furniture"] = [furniture("huge", 2.5, 2, 5, 4)]
        with self.assertRaises(ValueError):
            suggest(self.room, "靠墙")


class StitchTest(unittest.TestCase):
    def setUp(self):
        self.a = room()
        self.a["surfaces"] = [surface("door", 5, 2, -math.pi / 2, floor=-1.4)]
        self.b = room("office", "scanB", ((10, 20), (10, 23), (14, 23), (14, 20)))
        self.b["surfaces"] = [surface("door", 12, 20, math.pi, floor=0.2, key="doorB"),
                              surface("wall", 12, 23, width=4, height=2.8, floor=0.2, key="wallB")]
        self.b["furniture"] = [furniture("desk", 13, 21, yaw=0.25, name="外婆的桌子")]
        self.c = room("balcony", "scanB", ((10, 23), (14, 23), (14, 25), (10, 25)))
        self.c["furniture"] = [furniture("shelf", 11.5, 24)]
        self.rooms = [self.b, self.a, self.c, room("untouched", "scanC")]
        self.ask = Mock(return_value={"candidate": 0, "confidence": 0.96})

    def test_whole_group_rotation_height_and_privacy(self):
        before = deepcopy(self.rooms)
        result = stitch(self.rooms, "living", "office", self.ask)
        self.assertEqual(self.rooms, before)
        self.ask.assert_called_once()
        prompt = self.ask.call_args.args[0]
        for secret in ("家人卧室", "外婆", "private", "scanPackage", "scanModel", "doorB", "office", "scanA"):
            self.assertNotIn(secret, prompt)
        self.assertIn("door", prompt)
        b, a, c, untouched = result
        self.assertEqual(a, self.a)
        self.assertEqual(untouched, self.rooms[-1])
        self.assertEqual((b["group"], c["group"]), ("scanA", "scanA"))
        self.assertEqual(b["raw"], self.b["raw"])
        self.assertEqual(b["furniture"][0]["photo"], "privatePhoto")
        for p, (x, z) in zip(b["polygon"], ((5, 4), (8, 4), (8, 0), (5, 0))):
            self.assertAlmostEqual(p["x"], x)
            self.assertAlmostEqual(p["z"], z)
        for actual, expected in (
            (b["surfaces"][0]["pose"], pose(5, 2, -math.pi / 2, -0.35)),
            (b["surfaces"][1]["pose"], pose(8, 2, math.pi / 2, -0.0)),
            (b["furniture"][0]["pose"], pose(6, 1, math.pi / 2 + 0.25, -1.2)),
            (c["furniture"][0]["pose"], pose(9, 2.5, math.pi / 2, -1.2)),
        ):
            for field in expected:
                self.assertAlmostEqual(actual[field], expected[field])
        result[1]["name"] = "changed"
        self.assertEqual(self.rooms, before)

    def test_same_group_bad_id_no_portal_and_bad_orientation(self):
        for ids in (("office", "balcony"), ("living", "missing"), ("living", "untouched")):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                stitch(self.rooms, *ids, self.ask)
        for bad in (surface("window", 12, 20), surface("door", 12, 20, math.pi / 2),
                    surface("door", 12, 21), surface("opening", 12, 20, width=2),
                    surface("door", 12, 20, height=2.5), surface("door", 10.1, 20)):
            self.b["surfaces"] = [bad]
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                stitch(self.rooms, "living", "office", self.ask)
        self.ask.assert_not_called()

    def test_overlap_between_non_selected_rooms(self):
        self.rooms.append(room("fixed", "scanA", ((8.2, 1), (9, 1), (9, 2), (8.2, 2))))
        with self.assertRaisesRegex(ValueError, "重叠"):
            stitch(self.rooms, "living", "office", self.ask)
        self.ask.assert_not_called()

    def test_duplicate_doors_refused_even_with_model_confidence(self):
        self.a["surfaces"].append(surface("door", 0, 2, math.pi / 2, width=0.91, key="secondDoor"))
        with self.assertRaisesRegex(ValueError, "唯一"):
            stitch(self.rooms, "living", "office", self.ask)
        self.ask.assert_not_called()

    def test_wall_floor_overrides_threshold_noise(self):
        self.b["surfaces"][0]["pose"]["y"] += 0.05
        result = stitch(self.rooms, "living", "office", self.ask)
        self.assertAlmostEqual(result[0]["surfaces"][1]["pose"]["y"], 0)
        self.assertAlmostEqual(result[2]["furniture"][0]["pose"]["y"], -1.2)

    def test_model_and_geometric_ranking_must_agree(self):
        self.a["surfaces"].insert(0, surface("door", 0, 2, math.pi / 2, width=0.98, key="secondDoor"))
        with self.assertRaisesRegex(ValueError, "最佳"):
            stitch(self.rooms, "living", "office", self.ask)
        self.ask.return_value = {"candidate": 1, "confidence": 0.91}
        result = stitch(self.rooms, "living", "office", self.ask)
        self.assertAlmostEqual(result[0]["surfaces"][0]["pose"]["x"], 5)

    def test_do_not_reuse_a_shared_portal(self):
        self.rooms.append(room("occupied", "scanA", ((5, 0), (7, 0), (7, 4), (5, 4))))
        with self.assertRaises(ValueError):
            stitch(self.rooms, "living", "office", self.ask)
        self.ask.assert_not_called()

    def test_both_openings_identical_local_coordinates(self):
        a, b = room(), room("b", "B")
        a["surfaces"] = [surface("opening", 2.5, 0, width=1.5)]
        b["surfaces"] = [surface("opening", 2.5, 0, width=1.48)]
        result = stitch([a, b], "living", "b", self.ask)
        self.assertAlmostEqual(result[1]["polygon"][2]["z"], -4)
        self.assertAlmostEqual(result[1]["polygon"][2]["x"], 0)

    def test_bad_model_response_never_changes_input(self):
        before = deepcopy(self.rooms)
        for value in (None, {}, [], {"candidate": 0}, {"candidate": False, "confidence": 0.97},
                      {"candidate": 1, "confidence": 1}, {"candidate": 0, "confidence": 0.75},
                      {"candidate": 0, "confidence": True}, {"candidate": 0, "confidence": float("nan")},
                      {"candidate": 0, "confidence": 1.5}, {"candidate": None, "confidence": 1}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                stitch(self.rooms, "living", "office", Mock(return_value=value))
        with self.assertRaises(ValueError):
            stitch(self.rooms, "living", "office", Mock(side_effect=TimeoutError()))
        self.assertEqual(before, self.rooms)


class SplitTest(unittest.TestCase):
    def test_split_rectangle_walls_door_and_furniture(self):
        r = room("living", "scanA", ((0, 0), (6, 0), (6, 4), (0, 4)))
        r["surfaces"] = [
            surface("wall", 3, 0, yaw=0, width=6, key="southWall"),
            surface("wall", 3, 4, yaw=0, width=6, key="northWall"),
            surface("door", 3, 2, yaw=math.pi / 2, width=1.0, key="midDoor"),
        ]
        r["furniture"] = [
            furniture("sofa", 1.2, 2.0, name="沙发", category="sofa"),
            furniture("desk", 4.8, 2.0, name="书桌", category="table"),
        ]
        a, b = split(r, {"x": 3, "z": -0.5}, {"x": 3, "z": 4.5}, "客厅", "书房")
        self.assertEqual(a["name"], "客厅")
        self.assertEqual(b["name"], "书房")
        self.assertEqual(a["group"], b["group"])
        self.assertNotEqual(a["id"], b["id"])
        self.assertEqual([f["id"] for f in a["furniture"]], ["sofa"])
        self.assertEqual([f["id"] for f in b["furniture"]], ["desk"])
        # 跨线的南/北墙应各自拆分，且切分线上的门洞应在两侧保留且 ID 唯一。
        all_surface_ids = [s["id"] for s in a["surfaces"] + b["surfaces"]]
        self.assertEqual(len(all_surface_ids), len(set(all_surface_ids)))
        self.assertTrue(any(s["kind"] == "door" for s in a["surfaces"]))
        self.assertTrue(any(s["kind"] == "door" for s in b["surfaces"]))
        self.assertEqual(len([s for s in a["surfaces"] if s["kind"] == "wall"]), 2)
        self.assertEqual(len([s for s in b["surfaces"] if s["kind"] == "wall"]), 2)
        # 切分后的房间均满足几何校验
        validate(a, {})
        validate(b, {})

    def test_split_concave_l_shape(self):
        l_room = room("whole", "scanB", ((0, 0), (6, 0), (6, 2), (2, 2), (2, 5), (0, 5)))
        l_room["furniture"] = [
            furniture("f1", 1.0, 3.8),
            furniture("f2", 4.5, 1.0),
        ]
        a, b = split(l_room, {"x": 0, "z": 2}, {"x": 2, "z": 2}, "走廊", "客厅")
        self.assertEqual(len(a["furniture"]) + len(b["furniture"]), 2)
        self.assertEqual({f["id"] for f in a["furniture"]}, {"f1"})
        self.assertEqual({f["id"] for f in b["furniture"]}, {"f2"})
        validate(a, {})
        validate(b, {})

    def test_split_rejects_invalid_cuts(self):
        r = room()
        for a, b in (({"x": 0, "z": 0}, {"x": 0.1, "z": 0}),
                     ({"x": -2, "z": -1}, {"x": -2, "z": 5}),
                     ({"x": 0.05, "z": -1}, {"x": 0.05, "z": 5})):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                split(r, a, b, "A", "B")


class ComposeTest(unittest.TestCase):
    def test_manual_compose_moves_whole_group_and_aligns_floor(self):
        base = room("living", "g1")
        base["surfaces"] = [surface("wall", 2.5, 0, width=5.0, height=2.8, floor=0.0, key="w1")]
        other = room("bed", "g2")
        other["surfaces"] = [surface("wall", 2.5, 0, width=5.0, height=2.8, floor=0.4, key="w2")]
        sibling = room("closet", "g2", ((5, 0), (7, 0), (7, 2), (5, 2)))
        sibling["surfaces"] = [surface("wall", 6.0, 0, width=2.0, height=2.8, floor=0.4, key="w3")]
        merged = compose([base, other, sibling], "living", "bed", offset=dict(x=5.0, z=0.0, yaw=0.0))
        self.assertEqual({r["group"] for r in merged}, {"g1"})
        # 地面高度差 0.4m 应被自动抵消，与 base 保持同一层高。
        base_wall_y = merged[0]["surfaces"][0]["pose"]["y"]
        self.assertAlmostEqual(merged[1]["surfaces"][0]["pose"]["y"], base_wall_y, places=5)
        self.assertAlmostEqual(merged[2]["polygon"][0]["x"], 10.0, places=5)

    def test_portal_compose_aligns_doors_face_to_face(self):
        a = room("living", "g1")
        b = room("study", "g2")
        a["surfaces"].append(surface("door", 2.5, 4.0, width=0.9, height=2.1, key="doorA"))
        b["surfaces"].append(surface("door", 2.5, 0.0, width=0.9, height=2.1, key="doorB"))
        merged = compose([a, b], "living", "study", portal_pair=("doorA", "doorB"))
        self.assertEqual({r["group"] for r in merged}, {"g1"})
        door_a = next(s for s in merged[0]["surfaces"] if s["id"] == "doorA")
        door_b = next(s for s in merged[1]["surfaces"] if s["id"] == "doorB")
        self.assertAlmostEqual(door_a["pose"]["x"], door_b["pose"]["x"], places=5)
        self.assertAlmostEqual(door_a["pose"]["z"], door_b["pose"]["z"], places=5)

    def test_compose_rejects_overlap_and_same_group(self):
        a = room("living", "g1")
        b = room("study", "g2")
        with self.assertRaises(ValueError):
            compose([a, b], "living", "study", offset=dict(x=1.0, z=0.0, yaw=0.0))
        b["group"] = "g1"
        with self.assertRaises(ValueError):
            compose([a, b], "living", "study", offset=dict(x=10.0, z=0.0, yaw=0.0))


if __name__ == "__main__":
    unittest.main()
