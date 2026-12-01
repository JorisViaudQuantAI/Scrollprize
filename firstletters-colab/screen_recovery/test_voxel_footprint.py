"""Synthetic interpolation oracles; no private geometry or CT inputs."""
import itertools
import unittest

import numpy as np
from scipy.ndimage import map_coordinates

from voxel_footprint import AcquisitionFrame, VoxelFootprint, compare, footprint, nonzero_neighbors


def numerical_supports(points, block_shape, origin, acquisition_shape):
    """Probe every source basis vector, independently of the guard formula."""
    result = [set() for _ in points]
    for local_index in np.ndindex(block_shape):
        basis = np.zeros(block_shape, dtype=np.float64)
        basis[local_index] = 1.0
        values = map_coordinates(basis, np.asarray(points).T, order=1,
                                 mode="constant", cval=0.0, prefilter=False)
        global_index = tuple(i + o for i, o in zip(local_index, origin))
        code = int(np.ravel_multi_index(global_index, acquisition_shape))
        for sample in np.flatnonzero(values != 0):
            result[sample].add(code)
    return result


class TrilinearSupportTests(unittest.TestCase):
    def test_integer_fractional_boundary_and_translated_block_against_scipy(self):
        block_shape, origin, acquisition = (3, 4, 5), (2, 3, 4), (9, 10, 11)
        axes = [(-1e-6, -0.0, .25, 1.0, n - 1.25, n - 1., n - 1. + 1e-6)
                for n in block_shape]
        grid = list(itertools.product(*axes))
        rng = np.random.default_rng(42)
        random_points = rng.uniform([0, 0, 0], np.array(block_shape) - 1, (64, 3))
        for dtype in (np.float32, np.float64):
            points = np.asarray(grid + random_points.tolist(), dtype=dtype)
            expected = numerical_supports(points, block_shape, origin, acquisition)
            for point, true_support in zip(points, expected):
                with self.subTest(dtype=str(dtype), point=point.tolist()):
                    codes, count, outside = nonzero_neighbors(
                        point[None], block_shape, origin, acquisition)
                    conservative = set(map(int, codes))
                    self.assertTrue(true_support <= conservative)
                    self.assertEqual(true_support, conservative)
                    self.assertEqual(count, len(codes))
                    self.assertEqual(outside, int(not true_support))

    def test_integer_coordinate_uses_one_voxel_and_degenerate_axes_work(self):
        codes, count, outside = nonzero_neighbors(
            np.array([[1., 2., 3.]]), (3, 4, 5), (2, 3, 4), (9, 10, 11))
        self.assertEqual(codes.tolist(), [int(np.ravel_multi_index((3, 5, 7), (9, 10, 11)))])
        self.assertEqual((count, outside), (1, 0))
        point = np.array([[0., 1.5, 0.]])
        expected = numerical_supports(point, (1, 3, 1), (0, 0, 0), (1, 3, 1))[0]
        codes, _, _ = nonzero_neighbors(point, (1, 3, 1), (0, 0, 0), (1, 3, 1))
        self.assertEqual(set(codes), expected)
        self.assertEqual(expected, {1, 2})

    def test_subnormal_rounding_is_conservative_and_never_false_disjoint(self):
        tiny = np.nextafter(np.float32(0), np.float32(1))
        points = np.array([[0., tiny, 0.], [tiny, tiny, tiny]], dtype=np.float32)
        expected = numerical_supports(points, (2, 2, 2), (0, 0, 0), (2, 2, 2))
        for point, true_support in zip(points, expected):
            codes, _, _ = nonzero_neighbors(point[None], (2, 2, 2), (0, 0, 0), (2, 2, 2))
            self.assertTrue(true_support <= set(codes))
        # A future scipy may retain more tiny weights. The guard deliberately
        # retains the mathematical upper neighbors regardless of that version.
        codes, _, _ = nonzero_neighbors(points[:1], (2, 2, 2), (0, 0, 0), (2, 2, 2))
        self.assertEqual(set(codes), {0, 2})
        frame = AcquisitionFrame("synthetic://acquisition-a/v1", (2, 2, 2), "0")
        a = VoxelFootprint(frame, np.sort(codes), np.sort(codes))
        b = VoxelFootprint(frame, np.array([2]), np.array([2]))
        self.assertTrue(compare(a, b)["purge_train_window"])

    def test_constant_mode_outside_and_nonfinite_coordinates_have_no_source_voxel(self):
        points = np.array([[-.001, 0, 0], [2.001, 0, 0],
                           [np.nan, 0, 0], [0, np.inf, 0]])
        codes, count, outside = nonzero_neighbors(points, (3, 3, 3), (0, 0, 0), (3, 3, 3))
        self.assertEqual(len(codes), 0)
        self.assertEqual((count, outside), (0, 4))

    def test_invalid_blocks_do_not_produce_global_index_codes(self):
        for block, origin, shape in [((3, 3, 3), (1, 0, 0), (3, 3, 3)),
                                     ((0, 3, 3), (0, 0, 0), (3, 3, 3)),
                                     ((1.5, 3, 3), (0, 0, 0), (3, 3, 3)),
                                     ((1, 1, 1), (0, 0, 0), (2**32, 2**32, 1))]:
            with self.subTest(block=block, origin=origin, shape=shape):
                with self.assertRaises(ValueError):
                    nonzero_neighbors(np.zeros((1, 3)), block, origin, shape)


class FrameGuardTests(unittest.TestCase):
    def setUp(self):
        self.frame = AcquisitionFrame("synthetic://acquisition-a/v1", (5, 6, 7), "0")

    def make(self, indices, frame=None):
        values = np.asarray(indices, dtype=np.int64)
        return VoxelFootprint(frame or self.frame, input=values, core=values)

    def test_same_frame_intersection_and_disjointness(self):
        a, b = self.make([1, 2, 3]), self.make([3, 4])
        result = compare(a, b)
        self.assertTrue(result["purge_train_window"])
        self.assertEqual(result["input"]["shared_voxels"], 1)
        self.assertAlmostEqual(result["input"]["fraction_of_a"], 1/3)
        self.assertEqual(result["frame"], self.frame.to_mapping())
        self.assertFalse(compare(a, self.make([4, 5]))["purge_train_window"])

    def test_different_sources_and_shapes_fail_even_for_disjoint_codes(self):
        other_frames = [AcquisitionFrame("synthetic://acquisition-b/v1", (5, 6, 7), "0"),
                        AcquisitionFrame("synthetic://acquisition-a/v1", (5, 6, 8), "0")]
        for frame in other_frames:
            with self.subTest(frame=frame):
                with self.assertRaises(ValueError):
                    compare(self.make([1]), self.make([2], frame))

    def test_no_boolean_bypass_and_no_bare_arrays(self):
        a = self.make([1])
        with self.assertRaises(TypeError):
            compare(a, a, same_frame=True)
        with self.assertRaises(TypeError):
            compare({"input": a.input, "core": a.core}, a)

    def test_frame_requires_l0_zyx_and_exact_nonempty_source(self):
        for kwargs in ({"level": "1"}, {"level": 0}, {"axis_order": "xyz"},
                       {"source": ""}, {"source": " synthetic://source "},
                       {"shape_zyx": (5, 6., 7)}, {"shape_zyx": (0, 6, 7)}):
            args = dict(source=self.frame.source, shape_zyx=(5, 6, 7), level="0")
            args.update(kwargs)
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    AcquisitionFrame(**args)

    def test_receipt_source_mismatch_fails_before_any_mesh_access(self):
        with self.assertRaisesRegex(ValueError, "frame differ"):
            footprint(None, "unused", {"volume": "synthetic://different", "level": "0"},
                      self.frame, (0, 0, 384, 384))

    def test_empty_nonunique_outside_or_non_subset_footprints_fail_closed(self):
        for bad in (np.array([], dtype=int), np.array([1, 1]), np.array([2, 1]),
                    np.array([-1]), np.array([210]), np.array([1.5])):
            with self.subTest(bad=bad.tolist()):
                with self.assertRaises(ValueError):
                    VoxelFootprint(self.frame, bad, np.array([1]))
        with self.assertRaises(ValueError):
            VoxelFootprint(self.frame, np.array([1, 2]), np.array([3]))

    def test_validated_indices_do_not_alias_mutable_caller_arrays(self):
        values = np.array([1, 2])
        result = VoxelFootprint(self.frame, values, values)
        values[0] = 0
        self.assertEqual(result.input.tolist(), [1, 2])
        with self.assertRaises(ValueError):
            result.input[0] = 0


if __name__ == "__main__":
    unittest.main()
