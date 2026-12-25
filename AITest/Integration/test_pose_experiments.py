import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


@unittest.skipIf(np is None, "Development experiments need NumPy")
class PoseExperiment(unittest.TestCase):
    def test_guard_and_revisit(self):
        from tools.experiments.mac_poses import split
        poses = np.repeat(np.eye(4)[None], 51, axis=0)
        poses[:, 0, 3] = np.arange(len(poses)) * .1
        poses[13, 0, 3] = poses[25, 0, 3] + .01
        frames = [dict(transform_matrix=p.tolist()) for p in poses]
        plan = split(frames)
        self.assertEqual(plan["evaluation"], [24, 25, 26])
        self.assertEqual(plan["excluded"], [13, 23, 27])
        self.assertEqual(len(plan["train"]), 32)
        self.assertEqual(sorted(sum(plan.values(), [])), list(range(len(poses))))
        with self.assertRaises(ValueError):
            split([frames[0]]*20)

    def test_block_metrics(self):
        from tools.experiments.score_poses import score
        a = np.full((16, 16, 3), 90, dtype=np.uint8)
        self.assertAlmostEqual(score(a, a)["ssim"], 1.)
        result = score(a, a+10)
        self.assertAlmostEqual(result["psnr_db"], 20*np.log10(25.5))
        self.assertLess(result["ssim"], 1)
