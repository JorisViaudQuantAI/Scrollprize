#!/usr/bin/env python3
"""make_lot03_images.py : anonymised images of lot03 (awarded PHerc0211) from the g23 session outputs.
Per chart: Studio s48 asc and desc side by side (left/right order randomised per chart, seed 20261130+1), maps at 20 px/mm
enlarged x3 nearest (60 px = 1 mm), white bar between halves, 5 mm scale bar in a strip below, one contrast (none applied:
raw detector map 0-255). Three calibration crops of known text (in-run PHerc. 0343), chart-sized at 20 px/mm, at positions
different from the lot of claude-043. Random names lot03_001.jpg ... Output: out/lot03/images/, out/lot03/LOTKEY_PRIVATE.json
(name -> chart, sides). The tier key (KEY_lot03_PRIVATE.json) is NOT read here."""
import cv2, glob, json, os, random, re, hashlib, numpy as np
R = '/home/user/vesuvius/core/out/grow_g23'; O = '/home/user/vesuvius/core/out/lot03'; os.makedirs(O + '/images', exist_ok=True)
rng = random.Random(20261131)
items = []
for a in sorted(glob.glob(f'{R}/hf_20_ilot/full__bc*__stasc__studio_z+0.png')):
    n = re.search(r'full__(.+?)__stasc', a).group(1); d = a.replace('stasc', 'stdesc')
    if os.path.exists(d): items.append((n, cv2.imread(a, 0), cv2.imread(d, 0)))
nch = len(items)
P = f'{R}/hb_172_ip343'; A0 = cv2.imread(f'{P}/full__p343__stasc__studio_z+0.png', 0); D0 = cv2.imread(f'{P}/full__p343__stdesc__studio_z+0.png', 0)
for k, (x0, y0) in enumerate(((325, 150), (480, 150), (640, 60)), 1):   # claude-043 used x0 = 250, 400, 560 at y0 = 60
    ch, cw = items[rng.randrange(nch)][1].shape   # same pixel size as a randomly drawn chart, so that size does not mark calibration
    ch = min(ch, A0.shape[0]); x0 = min(x0, A0.shape[1] - cw); y0 = min(y0, A0.shape[0] - ch)
    items.append((f'cal{k}', A0[y0:y0 + ch, x0:x0 + cw], D0[y0:y0 + ch, x0:x0 + cw]))
rng.shuffle(items); key = {}
big = lambda m: cv2.resize(m, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
for i, (n, A, D) in enumerate(items, 1):
    flip = rng.random() < 0.5; L, Rt = (D, A) if flip else (A, D)
    h = max(L.shape[0], Rt.shape[0]) * 3
    pad = lambda m: cv2.copyMakeBorder(big(m), 0, h - m.shape[0] * 3, 0, 0, cv2.BORDER_CONSTANT, value=0)
    img = cv2.hconcat([pad(L), np.full((h, 8), 255, np.uint8), pad(Rt)])
    strip = np.zeros((46, img.shape[1]), np.uint8); cv2.rectangle(strip, (12, 16), (12 + 300, 24), 255, -1)
    cv2.putText(strip, '5 mm', (322, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 1, cv2.LINE_AA)
    name = f'lot03_{i:03d}.jpg'; cv2.imwrite(f'{O}/images/{name}', cv2.vconcat([img, strip]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    key[name] = dict(chart=n, left='desc' if flip else 'asc', right='asc' if flip else 'desc', shape=list(A.shape),
                     sha256=hashlib.sha256(open(f'{O}/images/{name}', 'rb').read()).hexdigest())
json.dump(key, open(O + '/LOTKEY_PRIVATE.json', 'w'), indent=1)
man = '\n'.join(f"{k}  {v['sha256']}" for k, v in sorted(key.items()))
open(O + '/images_manifest_public.txt', 'w').write(man + '\n')
print(len(key), 'images; manifest sha256', hashlib.sha256(man.encode()).hexdigest(), '; lot key sha256', hashlib.sha256(open(O + '/LOTKEY_PRIVATE.json', 'rb').read()).hexdigest())
