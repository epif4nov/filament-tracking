"""Короткие проверки геометрии, входа без разметки и экспорта."""
import csv
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile

from filament_io import keypoints, read_stack, write_tracks, inputs
from pipeline import extract
from tracker import assign, describe, pairs, track


def segment(x, y):
    return np.column_stack((x + np.linspace(-7, 7, 15), np.full(15, y)))


class TestTracking(unittest.TestCase):
    def test_midpoint_by_length(self):
        points = np.array([[0, 0], [1, 0], [1, 7]])
        np.testing.assert_allclose(keypoints(points)[1], [1, 3])
        np.testing.assert_allclose(keypoints(points[::-1])[1], [1, 3])

    def test_allow_unmatched(self):
        matches = assign([0, 0, 1, 1, 2], [0, 1, 0, 1, 2], [2, 4, 3, 10, 99], 3, 3, 8)
        self.assertEqual(matches, [(0, 1), (1, 0)])

    def test_gap_no_invented_coordinates(self):
        paths = [[segment(15, 20)], [], [segment(19, 20)]]
        blank = np.zeros((60, 60), np.uint16)
        frames = [describe(blank, p) for p in paths]
        with_gap = track(paths, frames, mode="shape", max_gap=1, min_frames=2)
        self.assertEqual([list(f) for f in with_gap], [[1], [], [1]])
        separate = track(paths, frames, mode="shape")
        self.assertEqual([list(f) for f in separate], [[1], [], [2]])
        with tempfile.TemporaryDirectory() as d:
            write_tracks(d, with_gap)
            with (Path(d) / "motion.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["step_px"] for r in rows], ["", ""])

    def test_order_and_far_object(self):
        a, b = segment(17, 26), segment(24, 27)
        blank = np.zeros((80, 80), np.uint16)
        one = describe(blank, [a])
        ref = pairs(one, describe(blank, [b]))[2]
        other = pairs(one, describe(blank, [b[::-1]]))[2]
        np.testing.assert_allclose(ref, other, atol=1e-8)
        far = segment(70, 70)
        pred = track([[a], [b, far]], [one, describe(blank, [b, far])])
        self.assertEqual([list(f) for f in pred], [[1], [1, 2]])

    def test_blank_stack(self):
        stack = np.zeros((3, 63, 65), dtype=np.uint16)
        for method in ("skeleton", "ridge", "hessian"):
            lines, features = extract(stack, method)
            self.assertEqual(track(lines, features), [{}, {}, {}])

    def test_stack_only_zip(self):
        stack = np.arange(2*32*40, dtype=np.uint16).reshape(2, 32, 40)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "blind.zip"
            buf = BytesIO()
            tifffile.imwrite(buf, stack, photometric="minisblack")
            with ZipFile(path, "w") as archive:
                archive.writestr("blind/stack.tif", buf.getvalue())
            self.assertEqual(inputs(d), [path])
            np.testing.assert_array_equal(read_stack(path), stack)


if __name__ == "__main__":
    unittest.main()
