# Review every supplied map, including numeric rejects

This module supports an actual cached-map reading pass. It exports **every**
supplied ink image under an anonymous identifier, byte-for-byte, and writes CT
images separately. The supplementary display uses only integer nearest-neighbor
enlargement. Neither the 0.03 nor the 0.08 filter controls reader admission.

Input is a JSON list of records with `id`, `ink`, `ct`, `pixels_per_mm: 20` and an
optional `valid` mask PNG. Paths are relative to the manifest or absolute. Pixel
scale is declared; the tool does not establish physical registration. Colored,
transparent, non-uint8 or shape-mismatched inputs require a producer-specific
adapter; they are not silently converted or cropped.

The audit reproduces the geometric placement and strict `pixel > 127` test in
Claude's `tile_screen.py`, Git blob `56e43bb1435a1a5868576d37143c849ae48d165e`,
commit `20eb49af32ab319c846293a529520941af1e550b`. It reports both thresholds on
the same pixels, without interpreting that comparison as a recall measurement.
Its production validity proxy is `CT > 0`, not geometric support. When an actual
validity mask is supplied, its omitted support is recorded separately.

The original nonoverlapping 200-pixel grid omits terminal strips when dimensions
are not multiples of 200. A second grid includes those partial edge tiles. Their
statistics are diagnostic: partial tiles have a different area. All-map reading
already includes every edge, irrespective of tile scores or validity fractions.

```bash
python firstletters-colab/screen_recovery/audit_maps.py --items /private/items.json --output /private/review_all
python -m unittest discover -s firstletters-colab/screen_recovery -p 'test_*.py' -v
```

Read `blind_ink/` or `display_ink/` individually. Hide `private_key.json`,
`summary.json`, CT and other readers' responses until the first record is frozen.
The tool inserts no control. Include only traceable controls through the same
input path when wanted. It does not detect text, assert blankness, or certify
anatomy. A lead still needs native evidence and independent review.

Outputs must be fresh and outside the code checkout. Runtime dependencies are
NumPy and Pillow. No GPU, model, volume acquisition or remote write is used.

## Native Reader-v3 CPU follow-up

`reader_cpu.py` is a separate inference path for a bounded number of real native
rendered charts. It is not run on the 20-pixels/mm review PNGs. It accepts either
41 original uint8 TIFF planes (selecting indices 12 through 28), or 17 directly
rendered planes at offsets -8 through +8. Both orders consume the same physical
sample centers in exact reverse order. A 16-plane stack is never padded to 17.

It checks the requested acquisition id and native voxel size against render
metadata. For PHerc0175A that means 8.64 µm; for the public PHerc0846B control it
means 9.362 µm. Keep the original global XYZ/L0 geometry, normal sign and native
pixel scale. It uses no resampling to 9.6 µm and no Studio divide-by255 preprocessing.

The actual published Reader-v3 checkpoint is hash-checked, then loaded strictly
with the Villa config/model/checkpoint implementation. CPU FP32, 384-pixel patches,
192-pixel stride, per-patch robust 1/99 normalization, Hann weights floored at 0.001,
no mirror augmentation and no contrast selection are fixed. Native float32
probabilities, coverage weights and unchanged-scale probability PNGs are saved.
Each forward is logged; the default 128-forward ceiling is a local work bound.

The runtime acquisition manifest pins Villa to
`b29f310957c7b29e7d332f9876e0e487819cfaa3`. All 52 inference/support source files
match their upstream Git blobs. Two empty namespace initializers are reused from
the existing project's minimal vendor package to avoid unrelated data/catalog
imports; this packaging difference is explicit in the acquisition and run receipt.
Model, checkpoint, input padding and normalization code are unmodified. This is
not a claim of bitwise equality to the entire upstream CLI.

```bash
python firstletters-colab/screen_recovery/reader_cpu.py \
  --render /private/control/render17 \
  --volume-id 20250804142305 --voxel-um 9.362 \
  --checkpoint /private/models/reader-v3.pth \
  --vendor-root /private/models/villa_b29_runtime \
  --output /private/control/reader17_fp32 --threads 4 --max-forwards 128
```

A real known-text control must be rendered from its documented CT/mesh, checked
against its published surface where available, and read through this execution
before a negative candidate inference is interpreted. Control success checks the
execution path, not cross-scroll sensitivity or anatomical attribution. Previous
quantization, blank-threshold transfer, hysteresis veto and distilled-student
failures are not reopened by this runner. No positive text claim is automatic.

## Scope and reproduction

The fixed native L0 path has been executed here only for acquisitions at 8.64
and 9.362 micrometres, both close to the upstream 9-micrometre target. A finer
scan must use an explicitly reviewed level-selection contract; this runner does
not establish that arbitrary L0 spacings are suitable.

Robust normalization includes zero padding and invalid samples, as in the
pinned upstream implementation. A very sparse patch can collapse after the
percentile clamp; check per-window input support and the normalized signal
before interpreting a negative result. Do not modify candidate normalization
just to increase a detector response.

The private handoff includes the exact small runtime source archive, its
relative acquisition manifest, upstream license, and environment versions.
The model checkpoint is downloaded separately from the pinned public release;
it is not redistributed with the code. Actual run receipts record all source
and input hashes. No candidate images or coordinates belong in this checkout.
