"""chunkstore.py - read boxes / point samples from a remote zarr v2 array (public open-data bucket),
anonymous GETs only, compressed chunks cached on disk, decoded chunks kept in a small in-memory LRU."""
import json, os, threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import requests
import numcodecs

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
CACHE = "<work>/core/cache"
M7 = {
    "PHerc0211": ("20250821151803", 9.362),
    "PHerc0846B": ("20250804142305", 9.362),
    "PHerc0343": ("20250521140437", 8.64),
}


def m7_key(scroll):
    vid = M7[scroll][0]
    return f"{scroll}/representations/predictions/surfaces/{vid}-surface-20260413222639-surface-m7-L0-th0.2.zarr"


class Store:
    def __init__(self, key, level=0, mem_chunks=200):
        self.base = f"{BUCKET}/{key}/{level}"
        self.cdir = os.path.join(CACHE, key.replace("/", "_"), str(level))
        os.makedirs(self.cdir, exist_ok=True)
        meta_p = os.path.join(self.cdir, ".zarray")
        if not os.path.exists(meta_p):
            r = requests.get(self.base + "/.zarray", timeout=60); r.raise_for_status()
            open(meta_p, "wb").write(r.content)
        m = json.load(open(meta_p))
        self.shape = tuple(m["shape"]); self.chunks = tuple(m["chunks"])
        self.sep = m.get("dimension_separator", ".")
        self.codec = numcodecs.get_codec(m["compressor"]) if m["compressor"] else None
        self.mem = OrderedDict(); self.mem_chunks = mem_chunks
        self.lock = threading.Lock()
        self.sess = requests.Session()
        self.n_get = 0; self.bytes_get = 0; self.n_disk = 0

    def _fetch(self, idx):
        name = self.sep.join(str(i) for i in idx)
        p = os.path.join(self.cdir, name.replace("/", "_"))
        if os.path.exists(p):
            raw = open(p, "rb").read(); self.n_disk += 1
        else:
            for att in range(6):
                try:
                    r = self.sess.get(f"{self.base}/{name}", timeout=120)
                    break
                except Exception:
                    if att == 5: raise
                    import time as _t; _t.sleep(2 * (att + 1))
            if r.status_code in (403, 404):
                raw = b""
            else:
                r.raise_for_status(); raw = r.content
            self.n_get += 1; self.bytes_get += len(raw)
            tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"; open(tmp, "wb").write(raw); os.replace(tmp, p)
        if not raw:
            return None  # all fill value (0)
        b = self.codec.decode(raw) if self.codec else raw
        return np.frombuffer(b, dtype=np.uint8).reshape(self.chunks)

    def chunk(self, idx):
        idx = tuple(int(i) for i in idx)
        with self.lock:
            if idx in self.mem:
                self.mem.move_to_end(idx); return self.mem[idx]
        a = self._fetch(idx)
        with self.lock:
            self.mem[idx] = a
            while len(self.mem) > self.mem_chunks:
                self.mem.popitem(last=False)
        return a

    def prefetch(self, idxs, threads=8):
        idxs = [tuple(i) for i in set(map(tuple, idxs))]
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(lambda i: self._fetch_disk_only(i), idxs))

    def _fetch_disk_only(self, idx):
        name = self.sep.join(str(i) for i in idx)
        p = os.path.join(self.cdir, name.replace("/", "_"))
        if not os.path.exists(p):
            import time as _t
            for att in range(6):
                try:
                    r = self.sess.get(f"{self.base}/{name}", timeout=120); break
                except Exception:
                    if att == 5: raise
                    _t.sleep(2 * (att + 1))
            raw = b"" if r.status_code in (403, 404) else r.content
            if r.status_code not in (403, 404): r.raise_for_status()
            self.n_get += 1; self.bytes_get += len(raw)
            tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"; open(tmp, "wb").write(raw); os.replace(tmp, p)

    def sample(self, zyx):
        """nearest-voxel values at float points zyx (N,3); outside -> 0"""
        zyx = np.asarray(zyx)
        q = np.rint(zyx).astype(np.int64)
        out = np.zeros(len(q), np.uint8)
        ok = np.all((q >= 0) & (q < np.array(self.shape)), axis=1)
        if not ok.any(): return out
        qi = q[ok]; ci = qi // np.array(self.chunks)
        key = (ci[:, 0] * 100000 + ci[:, 1]) * 100000 + ci[:, 2]
        uk, inv = np.unique(key, return_inverse=True)
        vals = np.zeros(len(qi), np.uint8)
        need = [tuple(ci[np.argmax(inv == j)]) for j in range(len(uk))]
        missing = [c for c in need if c not in self.mem]
        if len(missing) > 2: self.prefetch(missing)
        for j, c in enumerate(need):
            a = self.chunk(c)
            sel = inv == j
            if a is None: continue
            l = qi[sel] - np.array(c) * np.array(self.chunks)
            vals[sel] = a[l[:, 0], l[:, 1], l[:, 2]]
        out[ok] = vals
        return out

    def box(self, z0, z1, y0, y1, x0, x1):
        out = np.zeros((z1 - z0, y1 - y0, x1 - x0), np.uint8)
        C = self.chunks
        idxs = [(a, b, c) for a in range(max(z0,0) // C[0], (min(z1,self.shape[0]) - 1) // C[0] + 1)
                for b in range(max(y0,0) // C[1], (min(y1,self.shape[1]) - 1) // C[1] + 1)
                for c in range(max(x0,0) // C[2], (min(x1,self.shape[2]) - 1) // C[2] + 1)]
        self.prefetch(idxs)
        for (a, b, c) in idxs:
            ch = self.chunk((a, b, c))
            if ch is None: continue
            lo = (a * C[0], b * C[1], c * C[2])
            s = [slice(max(l, o), min(l + n, o + m)) for l, n, o, m in zip(lo, C, (z0, y0, x0), out.shape)]
            out[s[0].start - z0:s[0].stop - z0, s[1].start - y0:s[1].stop - y0, s[2].start - x0:s[2].stop - x0] = \
                ch[s[0].start - lo[0]:s[0].stop - lo[0], s[1].start - lo[1]:s[1].stop - lo[1], s[2].start - lo[2]:s[2].stop - lo[2]]
        return out
