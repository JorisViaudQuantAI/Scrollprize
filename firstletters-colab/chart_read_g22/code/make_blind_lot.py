#!/usr/bin/env python3
"""make_blind_lot.py : build the anonymised lot for the blinded reader from the g22 reads (awarded scrolls only).
For every chart: the two Studio depth orders side by side (left/right order randomised per chart), 20 px/mm maps enlarged x3 (nearest),
neutral name L01..Lnn in random order across both scrolls. No CT, no scroll name. Writes lot/ (images + LIRE.md) and lot_key_private.json
(lot name -> job, chart name, which side is asc). The chart-level key (on-sheet / decoy) stays in reading_set/KEY_private.json and is NOT read here."""
import cv2, glob, json, os, random, re, sys
R = '<work>/core/out/read_g22'; O = '<work>/core/out/blind_lot'; os.makedirs(O + '/lot', exist_ok=True)
random.seed(20261129)
items = []
for job in ('he_20_i211', 'he_21_i846'):
    for a in sorted(glob.glob(f'{R}/{job}/full__*__stasc__studio_z+0.png')):
        n = re.search(r'full__(.+?)__stasc', a).group(1); d = a.replace('stasc', 'stdesc')
        if os.path.exists(d): items.append((job, n, a, d))
# calibration positives (added 29 Nov 18:20 UTC, before any read, on the independent reviewer's advice): three chart-size crops of the in-run
# known text PHerc. 0343 (same session, same detector, both orders), so that the reader's ability to recognise letters at this size is measured.
import numpy as np, tempfile
P = f'{R}/hb_172_ip343'; pa, pd = f'{P}/full__p343__stasc__studio_z+0.png', f'{P}/full__p343__stdesc__studio_z+0.png'
if os.path.exists(pa) and os.path.exists(pd):
    A0, D0 = cv2.imread(pa, 0), cv2.imread(pd, 0); T = tempfile.mkdtemp()
    for k, x0 in enumerate((250, 400, 560), 1):
        y0 = 60; ca, cd = A0[y0:y0 + 190, x0:x0 + 190], D0[y0:y0 + 190, x0:x0 + 190]
        fa, fd = f'{T}/full__pos{k}__stasc__studio_z+0.png', f'{T}/full__pos{k}__stdesc__studio_z+0.png'
        cv2.imwrite(fa, ca); cv2.imwrite(fd, cd); items.append(('positive_p343', f'pos{k}', fa, fd))
random.shuffle(items); key = {}
for i, (job, n, a, d) in enumerate(items, 1):
    A, D = cv2.imread(a, 0), cv2.imread(d, 0); flip = random.random() < 0.5
    left, right = (D, A) if flip else (A, D)
    big = lambda m: cv2.resize(m, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    sep = 255 * (big(left)[:, :6] * 0 + 1)
    img = cv2.hconcat([big(left), sep.astype('uint8'), big(right)])
    name = f'L{i:02d}'; cv2.imwrite(f'{O}/lot/{name}.png', img)
    key[name] = dict(job=job, chart=n, left='desc' if flip else 'asc', right='asc' if flip else 'desc', shape=list(A.shape))
json.dump(key, open(O + '/lot_key_private.json', 'w'), indent=1)
open(O + '/lot/LIRE.md', 'w').write("""# Reading task

Each image L01..Lnn shows the SAME small patch of a papyrus sheet (about 1 cm x 1 cm) as two detector maps side by side
(left and right halves, separated by a white bar). Bright = the detector's response. Scale: 60 pixels = 1 mm.
Some patches may carry ancient Greek writing (letters about 2-4 mm tall, in horizontal or slanted rows); others carry none.
A patch may be rotated or mirrored. The two halves are two readings of one patch; writing, if present, usually shows in one half only.

For EACH image answer, in a table:
1. writing: yes / no / unsure
2. which half (left / right / both / none)
3. number of separate letter-like forms that sit on one common baseline (0 if none)
4. confidence: low / medium / high
5. one short line describing what you see (shapes only; do not guess words)

Judge each image on its own. Do not assume any particular share of the images has writing.
""")
print(len(items), 'charts ->', O)
