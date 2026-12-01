# Copyright (c) 2026 JorisViaudQuantAI (MIT License)
"""Synthetic CPU regression tests; no model weights, network or GPU."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from prob_map_export import PROB_MAPS_U8_METADATA, export_probability_maps_u8


def read_png(path):
    with Image.open(path) as image:
        if image.mode != "L":
            raise AssertionError(f"Expected 8-bit grayscale, got {image.mode}")
        return np.asarray(image).copy()


def pair(prob, valid):
    return {order: {"prob": prob.copy(), "valid": valid.copy()} for order in ("asc", "desc")}


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "maps"
        self.ct = np.array([[True, True, False], [True, False, True]])
        self.prob = np.array([[0.0, 0.5, 1.0], [0.25, 0.75, 1.0]], np.float32)
        self.valid = np.array([[True, False, True], [True, True, True]])

    def test_ahn_only_has_both_native_maps_and_masks(self):
        artifacts = export_probability_maps_u8(self.out, self.ct, ahn=pair(self.prob, self.valid))
        self.assertEqual(set(artifacts), {
            "ahn_s0_asc_u8", "ahn_s0_desc_u8", "ahn_s0_asc_valid_mask",
            "ahn_s0_desc_valid_mask", "valid_ct_mask",
        })
        for name in artifacts.values():
            self.assertTrue((self.out / name).is_file())
        np.testing.assert_array_equal(
            read_png(self.out / artifacts["ahn_s0_asc_u8"]), [[0, 0, 0], [64, 0, 255]]
        )

    def test_studio_preserves_old_names_and_quantization(self):
        artifacts = export_probability_maps_u8(self.out, self.ct, studio=pair(self.prob, self.valid))
        for order in ("desc", "asc"):
            self.assertEqual(artifacts[f"studio_{order}_u8"], f"studio_{order}_u8.png")
            old_pixels = np.where(
                self.ct & self.valid,
                np.clip(np.round(self.prob.astype(np.float32) * 255.0), 0, 255), 0
            ).astype(np.uint8)
            np.testing.assert_array_equal(read_png(self.out / artifacts[f"studio_{order}_u8"]), old_pixels)
        self.assertEqual(artifacts["valid_ct_mask"], "valid_ct_mask.png")
        self.assertFalse(any(name.startswith("ahn") for name in artifacts))

    def test_both_families_keep_distinct_masks_and_do_not_mutate_inputs(self):
        studio = pair(self.prob, self.valid)
        ahn = pair(1 - self.prob, ~self.valid)
        ahn["desc"]["valid"][0, 0] = True
        before = {(family, order, key): value[key].copy()
                  for family, maps in (("studio", studio), ("ahn_s0", ahn))
                  for order, value in maps.items() for key in ("prob", "valid")}
        artifacts = export_probability_maps_u8(self.out, self.ct, studio=studio, ahn=ahn)
        np.testing.assert_array_equal(read_png(self.out / artifacts["valid_ct_mask"]), self.ct * 255)
        for family, maps in (("studio", studio), ("ahn_s0", ahn)):
            for order, result in maps.items():
                model_mask = read_png(self.out / artifacts[f"{family}_{order}_valid_mask"]) > 0
                np.testing.assert_array_equal(model_mask, result["valid"])
                support = model_mask & self.ct
                pixels = read_png(self.out / artifacts[f"{family}_{order}_u8"])
                self.assertTrue((pixels[~support] == 0).all())
                for key in ("prob", "valid"):
                    np.testing.assert_array_equal(result[key], before[(family, order, key)])
        # Zero can be a valid probability or a masked value: the masks distinguish them.
        self.assertEqual(read_png(self.out / artifacts["studio_asc_u8"])[0, 0], 0)
        self.assertTrue((read_png(self.out / artifacts["studio_asc_valid_mask"]) > 0)[0, 0])

    def test_shape_errors_fail_before_any_write(self):
        for mismatch in ("prob", "valid"):
            with self.subTest(mismatch=mismatch):
                broken = pair(self.prob, self.valid)
                broken["desc"][mismatch] = np.zeros((1, 3))
                with self.assertRaisesRegex(ValueError, "identical H,W"):
                    export_probability_maps_u8(
                        self.out, self.ct, studio=pair(self.prob, self.valid), ahn=broken
                    )
                self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(ValueError, "nonempty H,W"):
            export_probability_maps_u8(self.out, np.zeros((2, 2, 1)), ahn=pair(self.prob, self.valid))

    def test_png_quantization_clips_and_roundtrips(self):
        prob = np.array([[-0.1, 0.0, 0.1, 0.5, 0.9, 1.0, 1.1]], np.float32)
        mask = np.ones(prob.shape, dtype=bool)
        artifacts = export_probability_maps_u8(self.out, mask, ahn=pair(prob, mask))
        pixels = read_png(self.out / artifacts["ahn_s0_asc_u8"])
        np.testing.assert_array_equal(pixels, [[0, 0, 26, 128, 230, 255, 255]])
        self.assertEqual(pixels.dtype, np.uint8)
        in_range = (prob >= 0) & (prob <= 1)
        self.assertLessEqual(float(np.abs(pixels[in_range] / 255.0 - prob[in_range]).max()), 0.5 / 255 + 1e-7)

    def test_nonfinite_valid_probability_rejected_but_missing_support_stays_missing(self):
        prob = self.prob.copy()
        prob[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            export_probability_maps_u8(self.out, self.ct, ahn=pair(prob, self.valid))
        self.assertFalse(self.out.exists())
        prob[0, 0] = 0
        prob[0, 2] = np.nan  # Outside CT support; must not become a valid observation.
        artifacts = export_probability_maps_u8(self.out, self.ct, ahn=pair(prob, self.valid))
        self.assertEqual(read_png(self.out / artifacts["ahn_s0_asc_u8"])[0, 2], 0)
        self.assertEqual(read_png(self.out / artifacts["valid_ct_mask"])[0, 2], 0)

    def _screen_summary_fixture(self, *, save_prob_u8=True, helper_available=True):
        # Exercise the real screen_one_mesh export branch while substituting only
        # rendering/inference/visualization, so this test remains CPU and offline.
        screen_path = Path(__file__).with_name("screen_scroll_rtx4060.py")
        spec = importlib.util.spec_from_file_location("_screen_export_regression", screen_path)
        screen = importlib.util.module_from_spec(spec)
        modules = {
            "stream_snap_render": types.SimpleNamespace(RemoteZarrV2=object),
            "screening_fp_filter": types.SimpleNamespace(),
            "onsheet_score": types.SimpleNamespace(score_stack=lambda *a, **k: {}),
        }
        if not helper_available:
            modules["prob_map_export"] = None
        with mock.patch.dict(sys.modules, modules):
            spec.loader.exec_module(screen)
            mask = np.ones((100, 100), dtype=bool)
            ahn = pair(np.full(mask.shape, 0.5, np.float32), mask)
            for result in ahn.values():
                result.update(tiles=1, seconds=0, peak_allocated_mib=0, peak_reserved_mib=0)
            rendered = {
                "stack_lhw": np.zeros((25, 100, 100), np.uint8), "valid_ct": mask,
                "geom_metrics": None, "render_sec": 0, "m7_bytes": 0, "m7_chunks": 0,
                "ct_bytes": 0, "ct_chunks": 0,
            }
            def fake_visuals(out_dir, *args):
                out_dir.mkdir(parents=True, exist_ok=True)
                return "montage.png", None
            with mock.patch.object(screen, "render_mesh_ct_stack", return_value=rendered), \
                 mock.patch.object(screen, "run_ahn_both_orders", return_value=ahn), \
                 mock.patch.object(screen, "run_studio_both_orders", side_effect=AssertionError("Studio must not run")), \
                 mock.patch.object(screen, "find_top_hotspots", return_value=[]), \
                 mock.patch.object(screen, "write_visuals", side_effect=fake_visuals):
                result = screen.screen_one_mesh(
                    scroll="synthetic", mesh_source="synthetic-mesh", ct_zarr_url="unused",
                    m7_zarr_url=None, snap_passes=0, num_slices=25, uv_crop=None, voxel_um=8,
                    detectors={"ahn"}, studio_stride=96, studio_batch=1, ahn_batch=1,
                    cache_mb=1, staged={}, work_root=Path(self.tmp.name),
                    out_private_dir=self.out, save_prob_u8=save_prob_u8,
                )
        summary_path = self.out / "synthetic_synthetic-mesh" / "summary.json"
        return result, summary_path

    def test_ahn_only_screen_summary_references_actual_exports(self):
        result, summary_path = self._screen_summary_fixture()
        saved = json.loads(summary_path.read_text())
        self.assertEqual(saved, result)
        artifacts = saved["artifacts"]["prob_maps_u8"]
        self.assertIn("ahn_s0_asc_u8", artifacts)
        self.assertIn("ahn_s0_desc_valid_mask", artifacts)
        self.assertEqual(saved["artifacts"]["prob_maps_u8_metadata"], PROB_MAPS_U8_METADATA)
        for name in artifacts.values():
            self.assertTrue((summary_path.parent / name).is_file())

    def test_legacy_export_disabled_runs_without_packaged_helper(self):
        result, summary_path = self._screen_summary_fixture(save_prob_u8=False, helper_available=False)
        self.assertEqual(json.loads(summary_path.read_text()), result)
        self.assertNotIn("prob_maps_u8", result["artifacts"])
        self.assertNotIn("prob_maps_u8_metadata", result["artifacts"])
        self.assertEqual(list(self.out.rglob("*_u8.png")), [])

    def test_export_enabled_reports_missing_packaged_helper_before_rendering(self):
        with self.assertRaisesRegex(RuntimeError, "requires prob_map_export.py beside the screener"):
            self._screen_summary_fixture(save_prob_u8=True, helper_available=False)
        # The preflight import precedes CT rendering and visualization output.
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
