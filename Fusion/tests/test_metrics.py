"""Контрольные примеры с известным ответом. Запуск python -m unittest discover -s tests."""

import math
import unittest

import numpy as np

from metrics import aggregate, midpoint, score


def line(x, y=0):
    """Горизонтальная нить с серединой в точке (x, y)."""
    return np.array([[x - 5, y], [x + 5, y]])


class TestMetrics(unittest.TestCase):
    def test_midpoint_by_length(self):
        curve = [[0, 0], [1, 0], [1, 0], [1, 9]]
        np.testing.assert_allclose(midpoint(curve), [1, 4])
        np.testing.assert_allclose(midpoint(curve[::-1]), [1, 4])
        np.testing.assert_allclose(midpoint([[7, 8]]), [7, 8])
        np.testing.assert_allclose(midpoint([[7, 8], [7, 8]]), [7, 8])

    def test_perfect_with_different_ids_and_vanishing_object(self):
        gt = [{2: line(9), 1: line(0)}, {1: line(1)}]
        pred = [{34: line(0), 77: line(9)}, {34: line(1)}]
        s = score(gt, pred, radius=0)
        self.assertEqual((s["det_f1"], s["link_f1"], s["idf1"]), (1, 1, 1))
        self.assertEqual((s["switches"], s["step_mae"]), (0, 0))

    def test_maximum_number_of_pairs_before_distance(self):
        # Выбор нулевого расстояния лишил бы вторую нить допустимой пары.
        gt = [{1: line(0), 2: line(3)}]
        pred = [{77: line(0), 80: line(0, 3)}]
        s = score(gt, pred, radius=3)
        self.assertEqual((s["det_tp"], s["det_fp"], s["det_fn"]), (2, 0, 0))

    def test_switch_counts_both_wrong_and_missed_links(self):
        gt = [{1: line(0), 2: line(100)}] * 2
        pred = [{7: line(0), 8: line(100)}, {7: line(100), 8: line(0)}]
        s = score(gt, pred)
        self.assertEqual(s["det_f1"], 1)
        self.assertEqual((s["switches"], s["link_tp"], s["link_fp"], s["link_fn"]),
                         (2, 0, 2, 2))
        self.assertEqual(s["idf1"], 0.5)
        self.assertTrue(math.isnan(s["step_mae"]))

    def test_idf1_global_over_all_allowed_pairs(self):
        # Обе пары попадают в радиус. Ближайшая на последнем кадре другая,
        # но для оценки ID существует одно назначение на всю запись.
        gt = [{1: line(0), 2: line(3)}] * 2
        pred = [{7: line(0), 8: line(3)}, {7: line(3), 8: line(0)}]
        s = score(gt, pred)
        self.assertEqual(s["switches"], 2)
        self.assertEqual(s["idf1"], 1)

    def test_false_links_even_when_both_detections_unmatched(self):
        gt = [{1: line(0)}, {1: line(1)}]
        pred = [{1: line(0), 2: line(50)}, {1: line(10), 2: line(51)}]
        s = score(gt, pred)
        self.assertEqual((s["det_tp"], s["det_fp"], s["det_fn"]), (1, 3, 1))
        self.assertEqual((s["link_tp"], s["link_fp"], s["link_fn"]), (0, 2, 1))
        self.assertEqual(s["switches"], 0)

    def test_gap_is_not_a_switch_or_a_link(self):
        gt = [{1: line(1)}] * 3
        pred = [{25: line(1)}, {}, {27: line(1)}]
        s = score(gt, pred)
        self.assertEqual((s["switches"], s["link_fp"], s["link_fn"]), (0, 0, 2))
        self.assertAlmostEqual(s["idf1"], 2 / 5)

    def test_micro_average_and_displacement_vector(self):
        # Истинное смещение (3, 0), предсказано (0, 4). Ошибка вектора 5.
        a = score([{1: line(0)}, {1: line(3)}], [{1: line(0)}, {1: line(0, 4)}])
        self.assertEqual(a["step_mae"], 5)
        b = score([{1: line(0)}] * 3, [{99: line(0)}] * 3)
        c = score([{1: line(0)}] * 2, [{}, {}])
        s = aggregate([a, b, c])
        self.assertAlmostEqual(s["link_recall"], 3 / 4)
        self.assertEqual(s["link_precision"], 1)
        self.assertAlmostEqual(s["link_f1"], 6 / 7)
        self.assertAlmostEqual(s["step_mae"], 5 / 3)
        self.assertAlmostEqual(s["idf1"], 10 / 12)

    def test_no_detections_or_no_truth(self):
        self.assertEqual(score([{}], [{}])["det_f1"], 0)
        self.assertEqual(score([{}], [{1: line(5)}])["id_fp"], 1)
        self.assertEqual(score([{1: line(5)}], [{}])["id_fn"], 1)

    def test_invalid_inputs(self):
        for bad in ([], [0, 2], [[5, np.nan]], [[0, 1, 2]]):
            with self.assertRaises(ValueError):
                midpoint(bad)
        with self.assertRaises(ValueError):
            score([{}], [])
        with self.assertRaises(ValueError):
            score([], [], radius=-1)
