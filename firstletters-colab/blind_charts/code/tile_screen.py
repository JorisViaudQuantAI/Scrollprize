"""tile_screen.py ITEMS_JSON OUTDIR [--thr 0.08] [--seed N] [--prefix S] : numeric prefilter + contact sheets for blinded AI readers.
ITEMS_JSON: list of {"id", "asc" (png or null), "desc" (png or null), "ct" (png, valid = > 0)} with maps at 20 px/mm.
Tiles of 200 x 200 px (1 cm2); a (tile, order) becomes a PANEL if the tile is >= 60 % valid and its share above 0.5 is >= thr.
Calibration panels (known text: owner-called lot03 charts of awarded PHerc0211 and crops of PHerc0343) are mixed in, one per two
sheets on average, at seeded positions. Sheets: 3 x 2 panels at 60 px/mm, labelled A-F. Key (PRIVATE): OUTDIR/key.json."""
import sys, json, os, random, cv2, numpy as np
a = sys.argv; items = json.load(open(a[1])); O = a[2]; os.makedirs(O, exist_ok=True)
thr = float(a[a.index('--thr') + 1]) if '--thr' in a else 0.08; seed = int(a[a.index('--seed') + 1]) if '--seed' in a else 1
pre = a[a.index('--prefix') + 1] if '--prefix' in a else 'S'
rng = random.Random(seed); T = 200; panels = []; stats = dict(tiles=0, valid=0)
for it in items:
    ct = cv2.imread(it['ct'], 0); maps = {o: cv2.imread(it[o], 0) for o in ('asc', 'desc') if it.get(o)}
    h = min([ct.shape[0]] + [m.shape[0] for m in maps.values()]); w = min([ct.shape[1]] + [m.shape[1] for m in maps.values()]); V = ct[:h, :w] > 0
    ys = [0] if h < T else list(range(0, h - T + 1, T)); xs = [0] if w < T else list(range(0, w - T + 1, T))
    for y in ys:
        for x in xs:
            v = V[y:y + T, x:x + T]; stats['tiles'] += 1
            if v.mean() < 0.6: continue
            stats['valid'] += 1
            for o, m in maps.items():
                t = m[y:y + T, x:x + T]; s = float((t[v] > 127).mean())
                if s >= thr: panels.append(dict(src=it['id'], order=o, xy=[x, y], share=round(s, 3), img=t.copy(), cal=False))
n_real = len(panels)
# calibration pool
cal = []
CD = a[a.index('--cal-dir') + 1] if '--cal-dir' in a else None   # maps of known text read with the SAME settings as the batch
if CD:
    import glob
    for f in sorted(glob.glob(CD + '/*__stdesc__studio_z+0.png')):
        m = cv2.imread(f, 0)
        if m is not None: cal.append(('cal_' + os.path.basename(f).split('__')[0], m[:T, :T]))
L = '/home/user/vesuvius/core/out/grow_g23/hf_20_ilot' if not CD else '/nonexistent'
for c in ('bc17', 'bc14', 'bc12', 'bc07'):
    m = cv2.imread(f'{L}/full__{c}__stdesc__studio_z+0.png', 0)
    if m is not None: cal.append((f'cal_0211_{c}', m[:T, :T]))
P = cv2.imread('/home/user/vesuvius/core/out/grow_g23/hb_172_ip343/full__p343__stasc__studio_z+0.png', 0)
if CD: P = None
if P is not None:
    for x0 in (60, 300, 520): cal.append((f'cal_0343_x{x0}', P[40:240, x0:x0 + T]))
n_cal = max(1, round(n_real / 11)) if n_real else 0
for k in range(n_cal):
    nm, m = cal[rng.randrange(len(cal))]; q = rng.randrange(4); fl = rng.random() < 0.5
    panels.append(dict(src=nm, order='cal', xy=[q, int(fl)], share=None, img=np.ascontiguousarray(np.rot90(m[:, ::-1] if fl else m, q)), cal=True))
rng.shuffle(panels); key = {}
for si in range(0, len(panels), 6):
    grp = panels[si:si + 6]; name = f'{pre}{si // 6 + 1:03d}'; cells = []
    for j in range(6):
        c = np.zeros((600, 600), np.uint8)
        if j < len(grp):
            t = grp[j]['img']; t = cv2.copyMakeBorder(t, 0, T - t.shape[0], 0, T - t.shape[1], cv2.BORDER_CONSTANT, value=0)
            c = cv2.resize(t, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(c, (0, 0), (44, 44), 0, -1); cv2.putText(c, 'ABCDEF'[j], (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 255, 2, cv2.LINE_AA)
            key[f'{name}{"ABCDEF"[j]}'] = {k: v for k, v in grp[j].items() if k != 'img'}
        cells.append(c)
    bar = lambda n: np.full((n, 8), 255, np.uint8)
    row = lambda cs: cv2.hconcat([cs[0], bar(600), cs[1], bar(600), cs[2]])
    r1, r2 = row(cells[:3]), row(cells[3:]); sheet = cv2.vconcat([r1, np.full((8, r1.shape[1]), 255, np.uint8), r2])
    strip = np.zeros((40, sheet.shape[1]), np.uint8); cv2.rectangle(strip, (12, 14), (312, 22), 255, -1); cv2.putText(strip, '5 mm', (322, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 1, cv2.LINE_AA)
    cv2.imwrite(f'{O}/{name}.jpg', cv2.vconcat([sheet, strip]), [cv2.IMWRITE_JPEG_QUALITY, 90])
json.dump(key, open(O + '/key.json', 'w'), indent=1)
print(json.dumps(dict(items=len(items), **stats, panels_real=n_real, panels_cal=n_cal, sheets=(len(panels) + 5) // 6, thr=thr)))
