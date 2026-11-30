import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from audit_maps import build, digest, tile_audit


class MapAuditTests(unittest.TestCase):
    def test_legacy_drops_trailing_strips_full_cover_recovers_them(self):
        ct = np.full((210, 230), 255, np.uint8)
        ink = np.zeros_like(ct)
        ink[200:, :] = 255
        r = tile_audit(ink, ct)
        self.assertEqual(r['legacy']['omitted_pixels'], 210 * 230 - 200 * 200)
        self.assertEqual(r['legacy']['omitted_bright_proxy_pixels'], 10 * 230)
        self.assertEqual(r['full_edges']['omitted_pixels'], 0)
        self.assertEqual(len(r['full_edges']['tiles']), 4)

    def test_small_map_and_all_black_proxy_remain_explicit(self):
        r = tile_audit(np.zeros((31, 29), np.uint8), np.zeros((31, 29), np.uint8))
        self.assertIsNone(r['whole_map_bright_share_in_proxy'])
        self.assertEqual(r['legacy']['omitted_pixels'], 0)
        self.assertFalse(r['legacy']['tiles'][0]['passes_0.03'])

    def test_proxy_differs_from_explicit_validity(self):
        ink = np.full((210, 210), 255, np.uint8)
        ct = np.zeros_like(ink)
        valid = np.full_like(ink, 255)
        r = tile_audit(ink, ct, valid)
        self.assertEqual(r['legacy']['omitted_ct_positive_proxy_pixels'], 0)
        self.assertEqual(r['legacy']['omitted_explicit_valid_pixels'], 4100)

    def test_shape_mismatch_is_not_silently_cropped(self):
        with self.assertRaises(ValueError):
            tile_audit(np.zeros((20, 21), np.uint8), np.zeros((20, 20), np.uint8))

    def test_every_density_reject_is_kept_byte_identical(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            Image.fromarray(np.zeros((200, 200), np.uint8)).save(p / 'ink.png')
            Image.fromarray(np.full((200, 200), 255, np.uint8)).save(p / 'ct.png')
            manifest = p / 'items.json'
            manifest.write_text(json.dumps([{'id': 'private_source', 'ink': 'ink.png', 'ct': 'ct.png', 'pixels_per_mm': 20}]))
            r = build(manifest, p / 'out')
            self.assertEqual(r['reading_set_items'], 1)
            self.assertEqual(r['metric_counts']['legacy']['charts_with_any_pass_0.03'], 0)
            self.assertEqual(digest(p / 'ink.png'), digest(p / 'out/blind_ink/R001.png'))
            with self.assertRaises(FileExistsError):
                build(manifest, p / 'out')

    def test_non_gray_color_is_not_silently_reweighted(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            Image.new('RGB', (20, 20), 'red').save(p / 'ink.png')
            Image.new('L', (20, 20), 255).save(p / 'ct.png')
            (p / 'items.json').write_text(json.dumps([{'id': 'x', 'ink': 'ink.png', 'ct': 'ct.png', 'pixels_per_mm': 20}]))
            with self.assertRaises(ValueError):
                build(p / 'items.json', p / 'out')
            self.assertFalse((p / 'out').exists())


if __name__ == '__main__':
    unittest.main()
