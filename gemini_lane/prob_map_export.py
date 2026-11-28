# Copyright (c) 2026 JorisViaudQuantAI (MIT License)
"""CPU-only PNG export of detector maps and their separate support masks.

Inference arrays are never changed. A probability PNG is meaningful only where
both its detector/order mask and the common CT mask are nonzero. Zero elsewhere
means unsupported; it is not evidence for an absence of ink.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


PROB_MAPS_U8_METADATA = {
    "schema": "prob_maps_u8_v1",
    "probability_encoding": "clip(round(float32(probability) * 255), 0, 255)",
    "mask_encoding": {"invalid": 0, "valid": 255},
    "per_order_mask": "detector validity before intersection with common CT validity",
    "probability_support": "per-order valid mask AND valid_ct_mask",
    "outside_support": "stored zero is missing support, not a no-ink observation",
    "resampling": "none; PNG uses the native input H,W grid",
}


def export_probability_maps_u8(
    out_dir: Path,
    valid_ct: np.ndarray,
    *,
    studio: dict[str, dict] | None = None,
    ahn: dict[str, dict] | None = None,
) -> dict[str, str]:
    """Save native uint8 maps and masks, returning relative names for summary.json.

    The caller enforces its output-location policy. All shapes and finite values
    on the effective support are checked before any output is written. Model
    masks are retained separately from CT validity so support intersections can
    be reconstructed. Existing Studio image names and quantization are preserved.
    """
    ct_mask = np.asarray(valid_ct, dtype=bool)
    if ct_mask.ndim != 2 or not all(ct_mask.shape):
        raise ValueError("valid_ct must be a nonempty H,W mask")
    prepared = []
    for prefix, results, orders in (
        ("studio", studio, ("desc", "asc")),
        ("ahn_s0", ahn, ("asc", "desc")),
    ):
        if results is None:
            continue
        for order in orders:
            if order not in results:
                continue
            label = f"{prefix}_{order}"
            result = results[order]
            prob = np.asarray(result["prob"], dtype=np.float32)
            model_mask = np.asarray(result["valid"], dtype=bool)
            if prob.shape != ct_mask.shape or model_mask.shape != ct_mask.shape:
                raise ValueError(f"{label}: probability, detector mask and CT mask must have identical H,W shapes")
            effective = ct_mask & model_mask
            if not np.isfinite(prob[effective]).all():
                raise ValueError(f"{label}: non-finite probability on valid support")
            prepared.append((label, prob, model_mask))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, str] = {}
    for label, prob, model_mask in prepared:
        effective = ct_mask & model_mask
        # This is the pre-existing Studio quantization, including clipping.
        prob_u8 = np.where(
            effective, np.clip(np.round(prob * 255.0), 0, 255), 0
        ).astype(np.uint8)
        for key, array in (
            (f"{label}_u8", prob_u8),
            (f"{label}_valid_mask", model_mask.astype(np.uint8) * 255),
        ):
            filename = f"{key}.png"
            Image.fromarray(array).save(out_dir / filename, format="PNG")
            artifacts[key] = filename
    filename = "valid_ct_mask.png"
    Image.fromarray(ct_mask.astype(np.uint8) * 255).save(out_dir / filename, format="PNG")
    artifacts["valid_ct_mask"] = filename
    return artifacts
