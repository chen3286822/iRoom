"""Unit tests for Stage B zero-leakage adaptive budget knapsack allocator."""

from __future__ import annotations

import unittest

from tools.experiments.stage_b_adaptive_budget import allocate_budget_knapsack


class TestStageBAdaptiveBudget(unittest.TestCase):
    def test_knapsack_prioritizes_high_utility_chart_under_budget(self) -> None:
        # Chart 0: blank low-utility wall (flat gain, expensive)
        # Chart 1: dense fine text (huge gain per byte)
        # Chart 2: medium text
        utilities = [
            [0.0, 0.2, 0.25, 0.26],
            [0.0, 3.0, 6.0, 8.5],
            [0.0, 1.0, 1.8, 2.2],
        ]
        byte_costs = [
            [0, 500, 1200, 2500],
            [0, 200, 450, 900],
            [0, 200, 450, 900],
        ]
        choice = allocate_budget_knapsack(utilities, byte_costs, budget_bytes=1200)
        total_b = sum(byte_costs[i][choice[i]] for i in range(3))
        self.assertLessEqual(total_b, 1200)
        # Chart 1 must receive max resolution (idx 3), Chart 0 must be dropped (idx 0)!
        self.assertEqual(choice[1], 3)
        self.assertEqual(choice[0], 0)


if __name__ == "__main__":
    unittest.main()
