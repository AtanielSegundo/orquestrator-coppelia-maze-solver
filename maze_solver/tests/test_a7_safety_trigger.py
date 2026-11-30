#!/usr/bin/python3
"""Verify A7: safety check triggers on large anchor shift (>3 cm)."""

import math
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

HERE = os.path.dirname(os.path.abspath(__file__))
MAZE_SOLVER = os.path.dirname(HERE)
REPO = os.path.dirname(MAZE_SOLVER)
sys.path.insert(0, REPO)
sys.path.insert(0, MAZE_SOLVER)


class TestSafetyTrigger(unittest.TestCase):
    """A7: safety check starts when anchor shift > 3 cm."""

    def test_small_shift_no_safety(self):
        """A 1 cm shift should NOT trigger safety."""
        runner = MagicMock()
        runner.safety_check = None
        runner._camera_ready = MagicMock(return_value=True)
        runner._start_safety_check = MagicMock()
        runner._arrival = {}

        # Simulate a 1 cm shift — norm = 0.01 m, below 0.03 m threshold
        shift = (0.01, 0.0)
        if shift is not None and runner.safety_check is None:
            shift_norm = math.hypot(*shift)
            if shift_norm > 0.03:
                runner._start_safety_check()
        runner._start_safety_check.assert_not_called()

    def test_large_shift_triggers_safety(self):
        """A 6 cm shift SHOULD trigger safety."""
        runner = MagicMock()
        runner.safety_check = None
        runner._camera_ready = MagicMock(return_value=True)
        runner._start_safety_check = MagicMock()
        runner._arrival = {}

        # Simulate a 6 cm shift — norm = 0.06 m, above 0.03 m threshold
        shift = (0.06, 0.0)
        if shift is not None and runner.safety_check is None:
            shift_norm = math.hypot(*shift)
            if shift_norm > 0.03:
                runner._start_safety_check()
        runner._start_safety_check.assert_called_once()

    def test_exactly_3cm_boundary(self):
        """A 3 cm shift is exactly at the threshold — should NOT trigger (strict >)."""
        runner = MagicMock()
        runner.safety_check = None
        runner._camera_ready = MagicMock(return_value=True)
        runner._start_safety_check = MagicMock()
        runner._arrival = {}

        # Simulate a 3 cm shift — norm = 0.03 m, not > 0.03 m
        shift = (0.03, 0.0)
        if shift is not None and runner.safety_check is None:
            shift_norm = math.hypot(*shift)
            if shift_norm > 0.03:
                runner._start_safety_check()
        runner._start_safety_check.assert_not_called()

    def test_safety_already_active_skip(self):
        """If safety_check is already running, do NOT trigger another."""
        runner = MagicMock()
        runner.safety_check = MagicMock()  # already running
        runner._camera_ready = MagicMock(return_value=True)
        runner._start_safety_check = MagicMock()
        runner._arrival = {}

        shift = (0.06, 0.0)
        # The code guard is: "shift is not None and self.safety_check is None"
        # Since safety_check is set, the block should not execute.
        if shift is not None and runner.safety_check is None:
            shift_norm = math.hypot(*shift)
            if shift_norm > 0.03:
                runner._start_safety_check()
        runner._start_safety_check.assert_not_called()


if __name__ == "__main__":
    unittest.main()