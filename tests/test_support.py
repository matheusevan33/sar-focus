"""Small regression cases covering masks, sample support and group labels."""
import unittest

import numpy as np

from sar_focus import backproject
from sar_focus.core import C0


class SupportTests(unittest.TestCase):
    def focus(self, data, ranges, **kwargs):
        values = np.asarray(data, dtype=complex)
        target = np.zeros((len(ranges), 3))
        target[:, 0] = ranges
        # At this carrier the correction is exactly one at integer ranges.
        return backproject(values, np.zeros((len(values), 3)), target,
                           0.0, 1.0, C0 / 2, **kwargs)

    def test_nonfinite_neighbors_do_not_block_exact_bins(self):
        result = self.focus([[1, np.nan, 3]], [0, 0.25, 1, 2])
        np.testing.assert_array_equal(result["counts"], [1, 0, 0, 1])
        np.testing.assert_allclose(result["complex_image"], [1, 0, 0, 3], atol=1e-12)
        self.assertTrue(np.all(np.isnan(result["complex_mean"][1:3])))

    def test_linear_and_nearest_half_bin(self):
        values = [[1, 3, 9]]
        near = self.focus(values, [0.5], sample_mode="nearest")
        linear = self.focus(values, [0.5])
        np.testing.assert_allclose(near["complex_image"], [-3], atol=1e-12)
        np.testing.assert_allclose(linear["complex_image"], [-2], atol=1e-12)

    def test_sparse_groups_and_zero_weights(self):
        result = self.focus([[1, 1], [2, 2], [3, 3]], [1], groups=[0, 1, 3], weights=[1, 0, 2])
        self.assertEqual(result["counts"].item(), 2)
        np.testing.assert_allclose(result["subaperture_weight_sum"][:, 0], [1, 0, 0, 2])
        np.testing.assert_allclose(result["subaperture_complex"][:, 0], [1, 0, 0, 6], atol=1e-12)
        self.assertAlmostEqual(result["coherence_factor"].item(), 49 / 57)

    def test_invalid_labels_and_chunks(self):
        for groups in ([-1], [1024], [1.5], np.array([2**64 - 1], dtype=np.uint64)):
            with self.assertRaises(ValueError):
                self.focus([[1, 2]], [0], groups=groups)
        for chunk in (False, 1.5, 0):
            with self.assertRaises(ValueError):
                self.focus([[1, 2]], [0], chunk_pixels=chunk)

    def test_empty_target_list(self):
        result = self.focus([[1, 2]], [])
        self.assertEqual(result["complex_image"].shape, (0,))
        self.assertEqual(result["subaperture_complex"].shape, (1, 0))

    def test_mixed_heights(self):
        # One point is in air. One is below a horizontal interface.
        # The third has no valid path from a sensor beneath its local surface.
        antenna = [[0, 0, 3]]
        targets = [[0, 0, 1], [0, 0, -1], [0, 0, 0]]
        result = backproject(np.arange(8, dtype=complex)[None, :], antenna,
                             targets, 0, 1, C0 / 2, surface_z=[0, 0, 4],
                             refractive_index=2)
        np.testing.assert_allclose(result["complex_image"], [2, 5, 0], atol=1e-12)
        np.testing.assert_array_equal(result["counts"], [1, 1, 0])


if __name__ == "__main__":
    unittest.main()
