"""score_trace.py ANNOTATED_IMAGE CASE [--key key.json] : score a hand-drawn red trace on a trace-test image.
1. find the four cyan registration squares (colour threshold, the blob nearest each image corner) and warp the image
   back to the original PNG frame (perspective transform: tolerates rescaling, borders, JPEG);
2. stroke = strongly saturated red / magenta / orange pixels (hue <= 22 deg or >= 280 deg, S >= 0.45, V >= 0.35),
   yellow and cyan excluded by hue;
3. one y per column (median); 4. compare (columns from P0 onwards, s >= 0) with the truth (award mesh) and print the same numbers for the machine."""
import argparse, json, sys
import numpy as np, cv2

KEY = "/home/user/vesuvius/core/out/trace_test/key.json"


def register(img, W, H):
    b, g, r = [img[..., i].astype(int) for i in range(3)]
    m = ((b > 150) & (g > 150) & (r < 110) & (b - r > 90) & (g - r > 90)).astype(np.uint8)
    n, lab, stats, cen = cv2.connectedComponentsWithStats(m, 8)
    blobs = [(cen[i], stats[i, cv2.CC_STAT_AREA]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 6]
    if len(blobs) < 4:
        raise SystemExit(f"found only {len(blobs)} cyan blobs")
    h, w = img.shape[:2]
    corners = [(0, 0), (w, 0), (0, h), (w, h)]
    src = []
    for cx, cy in corners:   # outermost blob towards each corner
        d = [np.hypot(c[0] - cx, c[1] - cy) for c, a in blobs]
        src.append(blobs[int(np.argmin(d))][0])
    dst = [(7.5, 7.5), (W - 8.5, 7.5), (7.5, H - 8.5), (W - 8.5, H - 8.5)]
    M = cv2.getPerspectiveTransform(np.float32(src), np.float32(dst))
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR), src


def stroke(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(float)
    hdeg = hsv[..., 0] * 2; s = hsv[..., 1] / 255; v = hsv[..., 2] / 255
    m = ((hdeg <= 22) | (hdeg >= 280)) & (s >= 0.45) & (v >= 0.35)
    m[:, :20] = False; m[:, -20:] = False; m[:20] = False; m[-20:] = False   # registration corners
    ys, xs = np.nonzero(m)
    cols = {}
    for x, y in zip(xs, ys): cols.setdefault(x, []).append(y)
    return {x: float(np.median(v)) for x, v in cols.items()}


def metrics(trace, ref, k):
    """trace, ref: dict x_px -> y_px; distances in voxels (px / zoom)"""
    z = k["mapping"]["zoom"]; s_min = k["mapping"]["s_min_vox"]; um = k["voxel_um"]; pitch = k["sheet_pitch_vox"]
    rx = np.array(sorted(ref)); ry = np.array([ref[x] for x in rx])
    x_p0 = 1 + z * (0 - s_min)   # column of P0; only the traced direction (s >= 0) is scored
    xs = np.array(sorted(trace)); xs = xs[(xs >= max(rx.min(), x_p0)) & (xs <= rx.max())]
    if len(xs) == 0: return dict(columns=0)
    dev = (np.array([trace[x] for x in xs]) - np.interp(xs, rx, ry)) / z
    ad = np.abs(dev)
    s_mm = ((xs - 1) / z + s_min) * um / 1000
    fwd = s_mm >= 0
    stay = None
    if fwd.any():
        bad = np.nonzero(fwd & (ad > 4))[0]
        stay = float(s_mm[bad[0]]) if len(bad) else float(s_mm[fwd].max())
    end = dev[np.argmax(xs)]
    return dict(columns_px=int(len(xs)), share_within3=round(float((ad <= 3).mean()), 3),
                share_within6=round(float((ad <= 6).mean()), 3), stays_within4_until_mm=None if stay is None else round(stay, 2),
                end_offset_vox=round(float(end), 1), end_on=("truth sheet" if abs(end) < pitch / 2 else f"neighbour {int(round(end / pitch)):+d} pitch"),
                covered_mm=[round(float(s_mm.min()), 2), round(float(s_mm.max()), 2)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("image"); ap.add_argument("case"); ap.add_argument("--key", default=KEY)
    a = ap.parse_args()
    k = json.load(open(a.key))[a.case]
    W, H = k["mapping"]["image_wh"]
    img = cv2.imread(a.image, cv2.IMREAD_COLOR)
    reg, src = register(img, W, H)
    tr = stroke(reg)
    truth = {int(round(x)): y for x, y in k["truth"]}
    top = k["mapping"]["strip_px"]
    mach = {int(round(x)): y for x, y in k["machine_poly"] if top <= y < H}   # machine clipped to the image frame
    res = dict(case=a.case, image=a.image, input_wh=[img.shape[1], img.shape[0]], stroke_columns=len(tr),
               person_vs_truth=metrics(tr, truth, k), machine_vs_truth=metrics(mach, truth, k))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
