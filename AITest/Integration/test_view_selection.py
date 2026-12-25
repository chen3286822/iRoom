import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


@unittest.skipIf(np is None, "View experiments need NumPy")
class ViewSelection(unittest.TestCase):
    def test_new_surface_before_repeat(self):
        from tools.experiments.coverage_views import greedy
        cells = {i: (np.array([key]), np.ones(1)) for i, key in [(5, 2), (2, 1), (1, 1)]}
        self.assertEqual(greedy(cells, 2), [1, 5])
        self.assertEqual(greedy(cells, 2, [2]), [2, 5])
        with self.assertRaises(ValueError):
            greedy(cells, 4)

    def test_excluded_views_never_scored(self):
        from tools.experiments.coverage_views import selection
        plan = dict(train=[1, 2, 7, 8], unused=[0, 9], evaluation=[4, 5], excluded=[3, 6])
        with patch("tools.experiments.coverage_views.surface",
                   side_effect=lambda root, i: (np.array([i]), np.ones(1))) as observe:
            results = selection(None, range(10), plan)
        self.assertEqual([c.args[1] for c in observe.call_args_list], [0, 1, 2, 7, 8, 9])
        for frames in results.values():
            self.assertEqual(len(set(frames)), 4)
            self.assertFalse(set(frames).intersection([3, 4, 5, 6]))
        with self.assertRaises(ValueError):
            selection(None, range(10), dict(plan, unused=[4]))
