import unittest
import numpy as np
from reader_cpu import positions, validate_meta


def meta():
    return {'level': '0', 'out_scale_px_per_voxel': 1.0,
            'volume': 'PHerc0175A/20250521115057-source.zarr', 'voxel_size_um': 8.64,
            'flip_normals': True, 'normal_definition': 'rendered normal from mesh',
            'layers': 41, 'step_voxels': 1.0, 'layer_offsets_along_normal': list(range(-20, 21))}


class ReaderContractTests(unittest.TestCase):
    def test_exact_same_17_physical_planes_both_orders(self):
        r = validate_meta(meta(), '20250521115057', 8.64)
        self.assertEqual(r['source_layer_indices_ascending'], list(range(12, 29)))
        self.assertEqual(r['source_layer_indices_descending'], list(range(28, 11, -1)))
        self.assertAlmostEqual(r['offsets_um_ascending'][0], -69.12)
        self.assertAlmostEqual(r['offsets_um_ascending'][-1], 69.12)

    def test_wrong_acquisition_scale_rejected(self):
        with self.assertRaises(ValueError):
            validate_meta(meta(), '20250521115057', 9.362)

    def test_direct17_has_identical_physical_sample_centers(self):
        a = validate_meta(meta(), '20250521115057', 8.64)
        m = meta(); m['layers'] = 17; m['layer_offsets_along_normal'] = list(range(-8, 9))
        b = validate_meta(m, '20250521115057', 8.64, native17=True)
        self.assertEqual(a['offsets_um_ascending'], b['offsets_um_ascending'])
        self.assertEqual(b['mesh_layer_index'], 8)

    def test_display_resolution_not_native_reader_input(self):
        m = meta(); m['out_scale_px_per_voxel'] = .1728
        with self.assertRaises(ValueError):
            validate_meta(m, '20250521115057', 8.64)

    def test_missing_or_reordered_depth_is_rejected(self):
        m = meta(); m['layer_offsets_along_normal'] = list(range(-20, 21))[::-1]
        with self.assertRaises(ValueError):
            validate_meta(m, '20250521115057', 8.64)

    def test_windows_cover_arbitrary_canvas_to_last_pixel(self):
        for length in [1, 200, 384, 385, 1164, 2315]:
            covered = np.zeros(length, bool)
            for x in positions(length): covered[x:min(x+384,length)] = True
            self.assertTrue(covered.all())


if __name__ == '__main__':
    unittest.main()
