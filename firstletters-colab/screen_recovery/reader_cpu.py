#!/usr/bin/env python3
"""Bounded FP32 Reader-v3/v4 inference on native CT, same 17 planes both ways.

Uses the installed, source-recorded Villa config/checkpoint/model/normalization
implementation. Defaults reproduce the fixed 384 patch / 192 stride / floored
Hann recipe, without contrast tuning, TTA, quantization or model training.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

CHECKPOINT_SHA256 = 'ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a'
CHECKPOINTS = {
    'reader-v3': {'sha256': CHECKPOINT_SHA256,
                  'repository': 'domenicor046/reader-v3',
                  'revision': 'aee1d64bced4eb35546348f3d276b9e2a0b99c46'},
    'reader-v4': {'sha256': 'd3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb',
                  'repository': 'domenicor046/reader-v4',
                  'revision': '56c942feb458384fc0c7848934f67f3c6d393aaf'},
}
VILLA_REVISION = 'b29f310957c7b29e7d332f9876e0e487819cfaa3'
PATCH, STRIDE = 384, 192
REPO = Path(__file__).resolve().parents[2]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def validate_checkpoint(path, model_id):
    if model_id not in CHECKPOINTS:
        raise ValueError('Unknown model identity: ' + str(model_id))
    expected = CHECKPOINTS[model_id]
    if sha(path) != expected['sha256']:
        raise ValueError(model_id + ' checkpoint SHA256 mismatch')
    return expected


def inference_config_mapping(authored, model_id):
    """Adapt V4's training-only loss metadata to the pinned inference parser.

    The b29 parser predates BrierNNPULoss. The pinned make_model reads model and
    target config, never the loss. Omit only this unused training description;
    preserve every input, model, target and weight field, and record the omission.
    The caller must validate the exact checkpoint hash before using this adapter.
    """
    mapping = dict(authored)
    omitted = {}
    if model_id == 'reader-v4' and 'loss' in mapping:
        omitted['loss'] = mapping.pop('loss')
    return mapping, omitted


def positions(length, patch=PATCH, stride=STRIDE):
    if length < 1:
        raise ValueError('Canvas must be nonempty')
    if length <= patch:
        return [0]
    result = list(range(0, length - patch + 1, stride))
    if result[-1] != length - patch:
        result.append(length - patch)
    return result


def validate_meta(meta, expected_volume_id, expected_voxel_um, native17=False):
    if str(meta.get('level')) != '0' or meta.get('out_scale_px_per_voxel') != 1.0:
        raise ValueError('Native L0 render at one pixel per native voxel required')
    if not expected_volume_id or expected_volume_id not in str(meta.get('volume', '')):
        raise ValueError('Render volume does not match the requested acquisition id')
    voxel = meta.get('voxel_size_um')
    if isinstance(voxel, bool) or not isinstance(voxel, (int, float)) or not np.isfinite(voxel) or abs(voxel - expected_voxel_um) > 1e-6:
        raise ValueError('Native voxel size mismatch')
    if not isinstance(meta.get('flip_normals'), bool) or not meta.get('normal_definition'):
        raise ValueError('Effective normal convention must be explicit')
    expected_layers = 17 if native17 else 41
    center = 8 if native17 else 20
    expected_offsets = np.arange(expected_layers, dtype=float) - center
    offsets = np.asarray(meta.get('layer_offsets_along_normal', []), float)
    if meta.get('layers') != expected_layers or offsets.shape != (expected_layers,) or not np.allclose(offsets, expected_offsets, atol=1e-7, rtol=0):
        raise ValueError('Require all real, consecutively sampled depth planes at unit native-voxel step')
    if meta.get('step_voxels') != 1.0:
        raise ValueError('Require one native voxel per depth step')
    indices = list(range(17)) if native17 else list(range(12, 29))
    return {'source_layer_indices_ascending': indices,
            'source_layer_indices_descending': indices[::-1],
            'mesh_layer_index': center,
            'offsets_vox_ascending': offsets[indices].tolist(),
            'offsets_um_ascending': (offsets[indices] * voxel).tolist(),
            'same_physical_sample_centers_in_both_orders': True}


def prepare_inputs(render, expected_volume_id, expected_voxel_um, native17=None):
    import tifffile
    render = Path(render)
    meta_path = render / 'render_meta.json'
    meta = json.loads(meta_path.read_text())
    is17 = meta.get('layers') == 17
    band_info = validate_meta(meta, expected_volume_id, expected_voxel_um, is17)
    sources = {'render_meta.json': {'path': str(meta_path.resolve()), 'sha256': sha(meta_path)}}
    if native17 is None:
        layers = render / 'layers'
        paths = sorted(layers.glob('*.tif'), key=lambda p: int(p.stem))
        count = 17 if is17 else 41
        if [int(p.stem) for p in paths] != list(range(count)):
            raise ValueError('Expected exactly the declared original numbered TIFF layers')
        selected = paths if is17 else [paths[i] for i in range(12, 29)]
        arrays = []
        for p in selected:
            a = tifffile.imread(p)
            if a.ndim != 2 or a.dtype != np.uint8:
                raise ValueError('Native layers must be two-dimensional uint8 arrays')
            arrays.append(a)
            sources['layers/' + p.name] = {'path': str(p.resolve()), 'sha256': sha(p)}
        if len({x.shape for x in arrays}) != 1:
            raise ValueError('Depth layers have different shapes')
        raw = np.stack(arrays)
    else:
        if not is17:
            raise ValueError('A real 17-plane NPY must have its own 17-plane render metadata')
        native17 = Path(native17)
        raw = np.load(native17, allow_pickle=False)
        sources['native17.npy'] = {'path': str(native17.resolve()), 'sha256': sha(native17)}
    if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[0] != 17 or min(raw.shape[1:]) < 1:
        raise ValueError('Expected 17 real uint8 depth planes; padding a 16-plane stack is not allowed')
    mask_path = render / 'mask.png'
    with Image.open(mask_path) as image:
        mask = np.asarray(image)
    if mask.ndim != 2 or mask.shape != raw.shape[1:]:
        raise ValueError('Geometric mask must match native render dimensions exactly')
    mask = mask > 0
    if not mask.any():
        raise ValueError('No geometric support')
    if meta.get('canvas_wh') != [raw.shape[2], raw.shape[1]]:
        raise ValueError('Render metadata canvas differs from actual source layers')
    sources['mask.png'] = {'path': str(mask_path.resolve()), 'sha256': sha(mask_path)}
    return raw, mask, meta, band_info, sources


def run(args):
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError('Preserve previous outputs; choose a fresh directory')
    if out.is_relative_to(REPO):
        raise ValueError('Candidate results must remain outside the code checkout')
    if not 1 <= args.threads <= 8:
        raise ValueError('Use one to eight CPU threads')
    raw, mask, meta, band, sources = prepare_inputs(args.render, args.volume_id, args.voxel_um, args.native17)
    windows = []
    for y in positions(raw.shape[1]):
        for x in positions(raw.shape[2]):
            h, w = min(PATCH, raw.shape[1] - y), min(PATCH, raw.shape[2] - x)
            if mask[y:y+h, x:x+w].any():
                windows.append({'xywh': [x, y, w, h], 'padded_to_hw': [PATCH, PATCH]})
    if not windows or 2 * len(windows) > args.max_forwards:
        raise ValueError(f'Planned {2*len(windows)} forwards exceeds local limit {args.max_forwards}, or no supported window')
    model_id = getattr(args, 'model', 'reader-v3')
    checkpoint = validate_checkpoint(args.checkpoint, model_id)
    acquisition_path = args.vendor_root / 'ACQUISITION.json'
    acquisition = json.loads(acquisition_path.read_text())
    if acquisition.get('revision') != VILLA_REVISION:
        raise ValueError('Unexpected Villa runtime source revision')
    for row in acquisition['files']:
        path = (args.vendor_root / row['path']).resolve()
        if not path.is_relative_to(args.vendor_root.resolve()) or sha(path) != row['sha256']:
            raise ValueError('Runtime source differs from verified acquisition: ' + row['path'])
    sys.path.insert(0, str(args.vendor_root.resolve()))
    import torch
    from vesuvius.ink_detection.models.checkpoint import load_checkpoint, select_inference_weights
    from vesuvius.ink_detection.models.model import make_model
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.input_padding import center_pad_input_depth
    from vesuvius.image_proc.intensity.normalization import normalize_robust

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    module_sources = {}
    for name in ['vesuvius.ink_detection.models.checkpoint', 'vesuvius.ink_detection.models.model',
                 'vesuvius.ink_detection.config', 'vesuvius.ink_detection.models.input_padding',
                 'vesuvius.image_proc.intensity.normalization']:
        path = Path(importlib.import_module(name).__file__)
        module_sources[name] = {'path': str(path), 'sha256': sha(path)}
    payload = load_checkpoint(args.checkpoint)
    inference_mapping, omitted_training_metadata = inference_config_mapping(payload['config'], model_id)
    cfg = InkConfig.from_mapping(inference_mapping)
    if cfg.data.mode != 'flat' or tuple(cfg.model.crop_size) != (17, 384, 384):
        raise ValueError('Unexpected model input contract')
    norm = cfg.data.normalization
    if norm.mode != 'robust_mad' or norm.percentile_lower != 1.0 or norm.percentile_upper != 99.0:
        raise ValueError('Checkpoint normalization differs from the fixed inference recipe')
    selected_weights, state = select_inference_weights(payload)
    model = make_model(cfg).eval().cpu()
    if all(k.startswith('module.') for k in state):
        state = {k[7:]: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    del payload, state

    weight = torch.outer(torch.hann_window(PATCH, periodic=False, dtype=torch.float32),
                         torch.hann_window(PATCH, periodic=False, dtype=torch.float32))
    weight /= torch.clamp(weight.max(), min=torch.finfo(weight.dtype).eps)
    weight = torch.clamp(weight, min=.001).numpy()
    out.mkdir(parents=True)
    receipt = {'schema': 'scrollprize.reader-cpu-native.v1', 'completed': False, 'pid': os.getpid(),
               'model_id': model_id, 'checkpoint_source': checkpoint,
               'reader_checkpoint_sha256': checkpoint['sha256'], 'selected_weights': selected_weights,
               'model_parameter_count': sum(p.numel() for p in model.parameters()),
               'inference_parser_omitted_training_metadata': omitted_training_metadata,
               'checkpoint_normalization': {'mode': norm.mode, 'percentile_lower': norm.percentile_lower,
                                            'percentile_upper': norm.percentile_upper},
               'reference_villa_revision': VILLA_REVISION, 'actual_imported_sources': module_sources,
               'runtime_acquisition_sha256': sha(acquisition_path),
               'runtime_namespace_stubs': acquisition.get('namespace_stub_only', []),
               'source_files': sources, 'code_sha256': sha(__file__),
               'torch_version': torch.__version__, 'numpy_version': np.__version__, 'threads': args.threads,
               'precision': 'FP32 CPU, no autocast', 'normalization': 'pinned Villa normalize_robust defaults; per patch including padding',
               'patch': PATCH, 'stride': STRIDE, 'blend': 'Hann periodic=False, max normalized, floor0.001',
               'mirror_tta': False, 'windows': windows, 'depth': band, 'render_metadata': meta,
               'shape_dhw': list(raw.shape), 'planned_forwards': 2 * len(windows), 'forwards': [],
               'legibility_and_anatomy': 'UNASSESSED', 'scope': 'bounded new inference; not a claim of full CLI bitwise equivalence'}
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'event': 'start', 'pid': os.getpid(), 'planned_forwards': 2*len(windows)}), flush=True)
    np.save(out / 'geometry_valid.npy', mask)
    try:
        for direction in ('ascending', 'descending'):
            stack = raw if direction == 'ascending' else raw[::-1]
            accum = np.zeros(mask.shape, np.float32)
            weights = np.zeros(mask.shape, np.float32)
            for number, window in enumerate(windows, 1):
                x, y, w, h = window['xywh']
                patch = np.zeros((17, PATCH, PATCH), np.uint8)
                patch[:, :h, :w] = stack[:, y:y+h, x:x+w]
                t0 = time.perf_counter()
                hwz = np.asarray(np.moveaxis(patch, 0, 2), dtype=np.float32).copy(order='C')
                prepared = np.ascontiguousarray(normalize_robust(np.moveaxis(hwz, 2, 0)))
                tensor = torch.from_numpy(prepared[None, None])
                with torch.inference_mode():
                    q = model(center_pad_input_depth(tensor, cfg.model.input_pad_depth_to))['ink']
                    q = q[0] if isinstance(q, (tuple, list)) else q
                    q = q.float().sigmoid()
                    if q.shape[-2:] != (PATCH, PATCH):
                        q = torch.nn.functional.interpolate(q, size=(PATCH, PATCH), mode='bilinear', align_corners=False)
                prob = q[0, 0].cpu().numpy()
                if prob.shape != (PATCH, PATCH) or not np.isfinite(prob).all():
                    raise ValueError('Invalid model output')
                local_weight = weight[:h, :w] * mask[y:y+h, x:x+w]
                accum[y:y+h, x:x+w] += prob[:h, :w] * local_weight
                weights[y:y+h, x:x+w] += local_weight
                timing = {'direction': direction, 'window_number': number, 'xywh': window['xywh'],
                          'seconds': time.perf_counter() - t0}
                receipt['forwards'].append(timing)
                print(json.dumps({'event': 'forward', **timing}), flush=True)
            valid = weights > 0
            if not np.array_equal(valid, mask):
                raise ValueError('Output coverage does not match supplied geometric support')
            prob = np.full(mask.shape, np.nan, np.float32)
            prob[valid] = accum[valid] / weights[valid]
            np.save(out / ('prob_' + direction + '.npy'), prob)
            np.save(out / ('weight_' + direction + '.npy'), weights)
            display = np.zeros(mask.shape, np.uint8)
            display[valid] = np.rint(np.clip(prob[valid], 0, 1) * 255).astype(np.uint8)
            Image.fromarray(display).save(out / ('prob_' + direction + '.png'))
            (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
        receipt['completed'] = True
    except Exception as exc:
        receipt['error'] = repr(exc)
        raise
    finally:
        receipt['output_files'] = {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != 'receipt.json'}
        (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--render', type=Path, required=True, help='17 or 41 native TIFF planes, mask.png and render_meta.json')
    ap.add_argument('--native17', type=Path, help='Optional real 17-plane NPY control input, never padded from16; render metadata must describe it')
    ap.add_argument('--volume-id', required=True)
    ap.add_argument('--voxel-um', type=float, required=True)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--model', choices=sorted(CHECKPOINTS), default='reader-v3',
                    help='Explicit identity checked against the pinned checkpoint hash')
    ap.add_argument('--vendor-root', type=Path, required=True, help='Pinned Villa vesuvius/src directory')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--max-forwards', type=int, default=128)
    result = run(ap.parse_args())
    print(json.dumps({'completed': result['completed'], 'forwards': len(result['forwards'])}), flush=True)
