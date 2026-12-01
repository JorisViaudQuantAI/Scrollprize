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

## Native Reader-v3 / Reader-v4 CPU follow-up

`reader_cpu.py` is a separate inference path for a bounded number of real native
rendered charts. It is not run on the 20-pixels/mm review PNGs. It accepts either
41 original uint8 TIFF planes (selecting indices 12 through 28), or 17 directly
rendered planes at offsets -8 through +8. Both orders consume the same physical
sample centers in exact reverse order. A 16-plane stack is never padded to 17.

It checks the requested acquisition id and native voxel size against render
metadata. For PHerc0175A that means 8.64 µm; for the public PHerc0846B control it
means 9.362 µm. Keep the original global XYZ/L0 geometry, normal sign and native
pixel scale. It uses no resampling to 9.6 µm and no Studio divide-by255 preprocessing.

The selected published Reader-v3 or Reader-v4 checkpoint is hash-checked, then loaded strictly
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

## Conservative CT voxel overlap guard

`voxel_footprint.py` computes finite input footprints from geometry for a
restricted native rendering contract. It does not read CT intensities or
detector predictions. Its purpose is to reject training/validation windows
whose inputs might reuse CT samples, even when their 2D chart positions differ.

Every `VoxelFootprint` carries an `AcquisitionFrame` with a nonempty exact
acquisition source string, the acquisition's full L0 shape in ZYX order, and
the explicit level `"0"`. The source should be an immutable acquisition URI or
versioned identifier, not only a scroll name. `footprint()` requires the render
receipt's `volume` to equal this source. `compare(a, b)` refuses different
sources or shapes; there is no `same_frame=True` escape hatch. Other pyramid
levels and axis orders are rejected when constructing a frame. A different
source alias is also rejected until identity is resolved outside this guard.
Frame metadata is a declared identity contract, not remote content verification.

The supported renderer is pinned by `RENDERER_SHA256` and loaded through
`load_renderer()`. Sampling is L0, 17 offsets from −8 to +8 voxels, unit output
scale and depth step, pixel offset 0.5, voxel offset 0, linear surface mapping,
trilinear CT interpolation and renderer tiles of 256 pixels. Model windows
must be wholly inside the canvas, with a centered square core. The supplied
acquisition shape is the CT array shape, not the output chart shape. Supplying
the saved support mask additionally checks its equality to reconstructed
support. This is not a guard for arbitrary renderers, resampling, other depth
stencils, padding outside the chart, or cross-acquisition registration.

Example integration, with geometry and acquisition metadata supplied by the
caller:

```python
from voxel_footprint import AcquisitionFrame, compare, footprint, load_renderer

frame = AcquisitionFrame(
    source=meta_a["volume"], shape_zyx=acquisition_shape_zyx, level="0"
)
renderer = load_renderer(renderer_path)
a, stats_a, probes_a = footprint(renderer, mesh_a, meta_a, frame, window_a)
b, stats_b, probes_b = footprint(renderer, mesh_b, meta_b, frame, window_b)
decision = compare(a, b)
# decision["purge_train_window"] is True for any shared input footprint index.
```

### Numerical support and the meaning of overlap

The footprint deliberately retains every neighbor with a **positive
mathematical trilinear weight**. Integer coordinates use one neighbor on that
axis; out-of-block coordinates contribute no CT voxel under scipy's
`order=1, mode="constant", prefilter=False` contract. The algorithm retains
`frac > 0` for upper neighbors to preserve conservative behavior across scipy
versions. Floating-point rounding can turn an extremely small mathematical
weight into zero. Consequently these sets are a **conservative superset** of
actual numerical contributors, not a promise of exact numerical support for
every representable fraction.

For example, near zero the smallest positive float32 fraction can select an
upper neighbor in the guard whose interpolation weight rounds to zero in
scipy 1.17. This can cause an extra purge. It cannot turn a real overlap into
a disjoint decision. The `nonzero_contributions` and `unique_voxels` statistics
count the conservative support. Nonzero overlap means a conservative purge;
zero overlap rules out shared source voxels under the declared sampling
contract. It does not establish statistical independence, independent labels,
absence of neighboring tissue, anatomical accuracy, or successful reading.

Empty, nonunique, unsorted, out-of-frame and non-subset core arrays are rejected
before comparison. Validated arrays are copied and made read-only so subsequent
edits to a caller's source array cannot invalidate the checked footprint.

The tests use only synthetic inputs. They probe each source voxel with an
independent scipy basis-volume oracle, verify exact equality at ordinary
fractions, integer samples and acquisition/block boundaries, and verify
inclusion for subnormal fractions. They also reject different acquisition
sources/shapes, unsupported levels and the former boolean bypass.

```bash
python -m unittest -v test_voxel_footprint.py
```

The earlier experimental guard and its real-data purge decisions are unchanged.


## Reader-v4 checkpoint and compatibility

Use `--model reader-v4` with the exact published checkpoint. V3 remains the
backward-compatible default. Selecting one model with the other model's weights
fails before model construction. The receipt includes model identity, repository,
release revision, checkpoint hash, parameter count and checkpoint normalization.

| Model | Hugging Face repository | Release revision | SHA256 |
|---|---|---|---|
| Reader-v3 | `domenicor046/reader-v3` | `aee1d64bced4eb35546348f3d276b9e2a0b99c46` | `ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a` |
| Reader-v4 | `domenicor046/reader-v4` | `56c942feb458384fc0c7848934f67f3c6d393aaf` | `d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb` |

V4's training configuration names BrierNNPULoss, which the pinned b29 parser
predates. For this exact hash-checked model only, the adapter omits the root
`loss` mapping from inference parsing and records the complete omitted mapping
in the receipt. Every model, input and target setting remains unchanged, and
weights load strictly. The model builder never reads the loss. Neither the
checkpoint nor vendor sources are modified.

A targeted compatibility check loaded the same V4 weights into the b29 model
and the active architecture components from Villa revision
`3ea17f54a9b3d5fd1aaf73e1d2c8386dbaa9f30e`. One deterministic synthetic
17×384×384 CPU FP32 input, including a zero region, produced bit-identical
normalization and logits (maximum absolute difference zero); each model had
34,546,498 parameters. This is a targeted numerical check, not a claim of full
CLI, CUDA, Zarr or arbitrary-model equivalence.

The upstream CLI also skips entirely zero raw tiles; this bounded runner only
skips empty geometric support. Check raw occupancy before interpreting a run.
A real ten-surface paired run inspected all 318 spatial windows and found no
geometrically active but entirely zero raw tile. Its two models used identical
input files, depth centers, windows, masks, FP32 normalization and Hann weights.

V4 uses positive-unlabeled training on the V3 corpus. It is not independent
training evidence. Its scores are not calibrated onto V3's scale: comparing
`p > 0.5` fractions or mean intensity is not a legibility test. Keep float outputs
and the geometry mask. NaN outside support is missing data, not a nonzero
prediction. If percentile displays are used, predefine the same rule for all
models and controls, retain the raw panels, and record every display bound.

Primary sources: [author README](https://github.com/DomRusso2/reader-v4),
[pinned weights](https://huggingface.co/domenicor046/reader-v4/tree/56c942feb458384fc0c7848934f67f3c6d393aaf),
and [reference inference code](https://github.com/ScrollPrize/villa/blob/3ea17f54a9b3d5fd1aaf73e1d2c8386dbaa9f30e/ink-detection/koine_machines/inference/infer.py).
