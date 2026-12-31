import copy
import unittest

from AITest.IndependentScenes.draft_views import propose
from AITest.IndependentScenes.verify_views import verify


def sample(i):
    return dict(timestamp=i * .25, sharpness=10, imu=dict(gyro=[1, 2], accel=[1, 2]),
                pose=[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, .05*i, 0, 0, 1])


class DraftViews(unittest.TestCase):
    def setUp(self):
        self.rows = [sample(i) for i in range(150)]
        self.rows[0]["imu"]["gyro"] = []
        self.plan = propose(self.rows)

    def test_deterministic_and_disjoint(self):
        self.assertEqual(self.plan, propose(self.rows))
        self.assertIn(0, self.plan["excluded"])
        self.assertGreaterEqual(verify(self.rows, self.plan), .03)
        self.plan["candidate_pool"].append(self.plan["path"][0])
        with self.assertRaises(ValueError):
            verify(self.rows, self.plan)

    def test_stills_are_independent(self):
        trigger = self.plan["candidate_pool"][0]
        held = self.plan["views"][-1]
        for key in ("pose", "timestamp"):
            with self.subTest(key=key):
                still = sample(trigger)
                still[key] = self.rows[held][key]
                self.rows[trigger]["still"] = still
                plan = propose(self.rows)
                self.assertIn(trigger, plan["excluded"])
                verify(self.rows, plan)
                leaked = copy.deepcopy(self.plan)
                leaked["pool_still_triggers"] = [trigger]
                with self.assertRaises(ValueError):
                    verify(self.rows, leaked)

    def test_held_still_blocks_nearby_rgbd(self):
        trigger = self.plan["candidate_pool"][0]
        held = self.plan["path"][0]
        self.rows[held]["still"] = sample(held)
        self.rows[held]["still"]["pose"] = self.rows[trigger]["pose"]
        self.assertIn(trigger, propose(self.rows)["excluded"])
        with self.assertRaises(ValueError):
            verify(self.rows, self.plan)

    def test_no_stationary_path(self):
        for row in self.rows:
            row["pose"] = sample(0)["pose"]
        with self.assertRaises(ValueError):
            propose(self.rows)
