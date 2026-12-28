import unittest

import numpy as np

from detection import interpolation


class InterpolationTests(unittest.TestCase):
    def test_empty_track(self):
        self.assertEqual(interpolation([]), [])

    def test_missing_track_keeps_one_entry_per_frame(self):
        coords = [None, None, None]
        result = interpolation(coords)
        self.assertEqual(result, [None, None, None])
        # The minimap path runs interpolation again before bounce detection.
        self.assertEqual(interpolation(result), result)

    def test_no_complete_position(self):
        coords = [(np.nan, 1), (2, np.nan), None]
        self.assertEqual(interpolation(coords), [None, None, None])

    def test_single_detection_at_origin(self):
        self.assertEqual(interpolation([None, [0, 0], None]), [(0, 0)] * 3)

    def test_gaps_and_endpoints(self):
        coords = [None, [2, 3], None, [5, 7], None]
        self.assertEqual(interpolation(coords),
                         [(2, 3), (2, 3), (3.5, 5), (5, 7), (5, 7)])
        self.assertEqual(coords, [None, [2, 3], None, [5, 7], None])
