import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


@unittest.skipIf(np is None, "Still diagnostics need NumPy")
class Stills(unittest.TestCase):
    def test_independent_calibration_and_pose(self):
        from tools.studio.check_stills import compare

        pose = np.eye(4)
        pose[:3, 3] = [.1, .05, 0]
        frame = dict(pose=np.eye(4).flatten().tolist(),
                     intrinsics=[500, 0, 0, 0, 400, 0, 300, 200, 1],
                     still=dict(pose=pose.T.flatten().tolist(),
                                intrinsics=[1000, 0, 0, 0, 800, 0, 601, 399, 1]))
        src = np.arange(24).reshape(12, 2) + [290, 190]
        dst = 2*src + [1-50, -1+20]
        z = np.full(12, 2.)
        result = compare(frame, src, dst, z)
        self.assertEqual(result["motion"], "large")
        self.assertAlmostEqual(result["pose_px"], 0)
        self.assertAlmostEqual(result["stationary_px"], np.hypot(50, 20))
        self.assertNotIn("pose_px", compare(frame, src[:11], dst[:11], z[:11]))

    def test_ambiguity_depth_edges_and_confidence(self):
        from tools.studio.check_stills import matches, reliable_depth

        a = np.array([[0., 0], [1., 1], [1., 1], [2., 2]])
        i, j = matches(a, a[::-1])
        self.assertEqual((i.tolist(), j.tolist()), ([0, 3], [3, 0]))
        self.assertEqual(len(matches(a[:1], a)[0]), 0)
        frame = dict(width=16, height=16, depthWidth=8, depthHeight=8)
        depth = np.ones((8, 8), "<f4")
        depth[2, 3] = 1.5
        conf = np.full((8, 8), 2, "u1")
        conf[5, 2] = 1
        xy = np.array([[0, 0], [4, 4], [4, 10], [10, 10]])
        idx, z = reliable_depth(frame, depth.tobytes()+conf.tobytes(), xy)
        self.assertEqual((idx.tolist(), z.tolist()), ([3], [1.0]))

    def test_nearest_is_optional_and_preserves_still(self):
        from tools.studio.check_stills import reference

        rows = [{"timestamp": 1., "still": {"timestamp": 1.8}},
                {"timestamp": 2.}, {"timestamp": 3.}]
        self.assertEqual(reference(rows, 0, False), 0)
        self.assertEqual(reference(rows, 0, True), 1)
        self.assertNotIn("still", rows[1])
