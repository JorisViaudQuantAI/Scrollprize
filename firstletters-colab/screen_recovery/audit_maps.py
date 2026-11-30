#!/usr/bin/env python3
"""Read every supplied map, audit the legacy tile filter, and export all maps blind.

This CPU tool neither detects letters nor validates geometry. No density threshold
selects images for the reading set. Input PNGs are copied byte-for-byte; CT is
stored separately so a first reader can see only ink. All paths and keys are private.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
TILE = 200
THRESHOLDS = (0.03, 0.08)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gray8(path):
    with Image.open(path) as im:
        if im.format != 'PNG' or getattr(im, 'n_frames', 1) != 1:
            raise ValueError('Expected one static PNG frame')
        a = np.asarray(im)
        # Preserve parity with gray source PNGs; never silently apply a new luma rule.
        if a.ndim == 3 and a.shape[2] in (3, 4):
            if not np.array_equal(a[..., 0], a[..., 1]) or not np.array_equal(a[..., 0], a[..., 2]):
                raise ValueError('Colored PNG cannot reproduce the grayscale production threshold exactly')
            if a.shape[2] == 4 and not np.all(a[..., 3] == 255):
                raise ValueError('Transparent PNG requires an explicit producer adapter')
            a = a[..., 0]
        if a.ndim != 2 or a.dtype != np.uint8 or min(a.shape) < 1:
            raise ValueError('Expected nonempty uint8 grayscale pixels')
        return np.array(a, copy=True)


def starts(n, legacy):
    if n < TILE:
        return [0]
    return list(range(0, n - TILE + 1, TILE)) if legacy else list(range(0, n, TILE))


def tile_audit(ink, ct, explicit_valid=None):
    if ink.shape != ct.shape or (explicit_valid is not None and explicit_valid.shape != ct.shape):
        raise ValueError('Map, CT and explicit mask must share one shape; no silent crop')
    proxy = ct > 0
    if explicit_valid is not None:
        explicit_valid = explicit_valid > 0
    h, w = ink.shape
    grids = {}
    for name, legacy in [('legacy', True), ('full_edges', False)]:
        coverage = np.zeros((h, w), bool)
        panels = []
        for y in starts(h, legacy):
            for x in starts(w, legacy):
                a, v = ink[y:y + TILE, x:x + TILE], proxy[y:y + TILE, x:x + TILE]
                coverage[y:y + TILE, x:x + TILE] = True
                share = float((a[v] > 127).mean()) if v.any() else None
                valid_share = float(v.mean())
                panels.append({'xywh': [x, y, a.shape[1], a.shape[0]],
                               'ct_positive_proxy_share': valid_share,
                               'bright_share_in_proxy': share,
                               'passes_0.03': bool(valid_share >= .6 and share is not None and share >= .03),
                               'passes_0.08': bool(valid_share >= .6 and share is not None and share >= .08),
                               'partial_tile': bool(a.shape != (TILE, TILE))})
        grids[name] = {'tiles': panels,
                       'covered_pixels': int(coverage.sum()),
                       'omitted_pixels': int((~coverage).sum()),
                       'omitted_ct_positive_proxy_pixels': int((~coverage & proxy).sum()),
                       'omitted_bright_proxy_pixels': int((~coverage & proxy & (ink > 127)).sum()),
                       'omitted_explicit_valid_pixels': (int((~coverage & explicit_valid).sum())
                                                        if explicit_valid is not None else None)}
    return {'shape_hw': [h, w], 'total_pixels': int(ink.size),
            'ct_positive_proxy_pixels': int(proxy.sum()),
            'explicit_valid_pixels': int(explicit_valid.sum()) if explicit_valid is not None else None,
            'validity_scope': 'CT>0 reproduces a production proxy, not geometric support or absence of ink',
            'whole_map_bright_share_in_proxy': float((ink[proxy] > 127).mean()) if proxy.any() else None,
            **grids}


def build(items_path, output, seed=1301, enlarge=3):
    output, items_path = Path(output).resolve(), Path(items_path).resolve()
    if output.exists():
        raise FileExistsError('Preserve prior readings; output must be new')
    if output.is_relative_to(REPO):
        raise ValueError('Candidate outputs must remain outside the code checkout')
    if not isinstance(enlarge, int) or not 1 <= enlarge <= 8:
        raise ValueError('Enlargement must be an integer from 1 to 8')
    items = json.loads(items_path.read_text())
    if not isinstance(items, list) or not items:
        raise ValueError('Expected a nonempty list of map items')
    records = []
    ids = set()
    for item in items:
        if not isinstance(item.get('id'), str) or not item['id'] or item['id'] in ids:
            raise ValueError('Each source id must be unique and nonempty')
        ids.add(item['id'])
        ppm = item.get('pixels_per_mm')
        if isinstance(ppm, bool) or not isinstance(ppm, (int, float)) or ppm != 20:
            raise ValueError('This legacy comparison requires an explicitly declared 20 pixels/mm')
        paths = {}
        for role in ('ink', 'ct', 'valid'):
            if item.get(role):
                p = items_path.parent / item[role]
                if p.is_symlink() or not p.is_file():
                    raise ValueError('Expected ordinary evidence file: ' + role)
                paths[role] = p.resolve()
        if not {'ink', 'ct'} <= set(paths):
            raise ValueError('Every item needs ink and CT paths')
        ink, ct = gray8(paths['ink']), gray8(paths['ct'])
        valid = gray8(paths['valid']) if 'valid' in paths else None
        record = {'source_id': item['id'], 'source_paths': {k: str(v) for k, v in paths.items()},
                  'source_sha256': {k: digest(v) for k, v in paths.items()},
                  'declared_pixels_per_mm': ppm,
                  'scale_scope': 'caller declaration; physical registration is not verified here',
                  'audit': tile_audit(ink, ct, valid)}
        records.append(record)
    random.Random(seed).shuffle(records)
    (output / 'blind_ink').mkdir(parents=True)
    (output / 'blind_ct').mkdir()
    (output / 'display_ink').mkdir()
    key, anonymous = {}, []
    for i, record in enumerate(records, 1):
        bid = f'R{i:03d}'
        record['blind_id'] = bid
        for role, folder in [('ink', 'blind_ink'), ('ct', 'blind_ct')]:
            src = Path(record['source_paths'][role])
            dest = output / folder / (bid + '.png')
            shutil.copyfile(src, dest)
            if digest(dest) != record['source_sha256'][role]:
                raise ValueError('Input changed during copy')
        with Image.open(record['source_paths']['ink']) as im:
            display = im.resize((im.width * enlarge, im.height * enlarge), Image.Resampling.NEAREST)
            display.save(output / 'display_ink' / (bid + '.png'))
        key[bid] = record
        anonymous.append({'blind_id': bid, 'ink': f'blind_ink/{bid}.png',
                          'display_ink': f'display_ink/{bid}.png',
                          'display_integer_enlargement': enlarge,
                          'response': None, 'forms': [], 'notes': ''})
    summary = {'schema': 'scrollprize.all-map-review.v1', 'items': len(records),
               'reading_set_items': len(anonymous), 'selection': 'all supplied maps, no density filtering',
               'manifest_sha256': digest(items_path), 'code_sha256': digest(__file__), 'seed': seed,
               'reader_labels_supplied': False, 'letters_found': None,
               'legibility_and_anatomy': 'UNASSESSED', 'metric_counts': {}}
    for grid in ('legacy', 'full_edges'):
        summary['metric_counts'][grid] = {
            'tiles': sum(len(r['audit'][grid]['tiles']) for r in records),
            'omitted_pixels': sum(r['audit'][grid]['omitted_pixels'] for r in records),
            'omitted_ct_positive_proxy_pixels': sum(r['audit'][grid]['omitted_ct_positive_proxy_pixels'] for r in records),
            'omitted_bright_proxy_pixels': sum(r['audit'][grid]['omitted_bright_proxy_pixels'] for r in records)}
        for t in ('0.03', '0.08'):
            summary['metric_counts'][grid]['tiles_pass_' + t] = sum(
                p['passes_' + t] for r in records for p in r['audit'][grid]['tiles'])
            summary['metric_counts'][grid]['charts_with_any_pass_' + t] = sum(
                any(p['passes_' + t] for p in r['audit'][grid]['tiles']) for r in records)
    (output / 'private_key.json').write_text(json.dumps(key, indent=2) + '\n')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (output / 'reader_record.template.json').write_text(json.dumps(anonymous, indent=2) + '\n')
    (output / 'READING.md').write_text(
        '# All-map blinded review\n\n'
        'View each image individually. `blind_ink/` preserves the original bytes; '
        '`display_ink/` applies only integer nearest-neighbor enlargement. No intensity '
        'transformation, rotation, smoothing or density selection is applied.\n\n'
        'Do not open private_key.json, summary.json or blind_ct/ before the initial '
        'record is frozen. For each image use yes / unsure / no, mark actual forms, '
        'and do not complete suggested words. A yes is a screening lead, not ten '
        'verified letters or an anatomical attribution. Keep uncertainty.\n\n'
        'No positive control has been automatically inserted. Any control must have '
        'a declared source and traverse the same loading and presentation path.\n')
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--items', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=1301)
    ap.add_argument('--enlarge', type=int, default=3)
    args = ap.parse_args()
    print(json.dumps(build(args.items, args.output, args.seed, args.enlarge), indent=2))
