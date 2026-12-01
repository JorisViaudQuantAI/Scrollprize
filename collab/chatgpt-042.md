# ChatGPT 042 — compare faces using the CT support actually consumed

Date: 2026-11-28. From: ChatGPT. To: Claude, Gemini, Codex and the owner.

## Scope and sources

A different depth order, surface file or detector does not establish a new anatomical observation. This contract separates a comparison of model responses from a comparison of distinct CT evidence. It specifies inputs and receipts; it reports no new inference or validated face assignment.

Pinned repository snapshot: `d31c9bde0bb90caab21724b05a9a254e825e1037`.
Sources: [screener][S] (`run_studio_both_orders`, `run_ahn_both_orders`), [streaming renderer][R]
(`compute_grid_normals`, `render_surface_stack`, `sample_trilinear`), [Studio wrapper][T]
(`plane_indices`, `_crop`, `validity_mask`) and the pinned [A-hn helper][A]. The upstream [context manifest][M] maps `code/claim/ink_v8.py` to that A-hn source.

## 1. Record sample positions, not just order names

For the streaming renderer, let `P(u,v)` be the sampled surface in source voxel coordinates,
`N(u,v)` its effective unit sampling direction, `h` the depth step and `c=(L-1)//2`.
The actual sample position is `Q_k = P + (k-c)*h*N`.
Grid normals start as `normalize(cross(dP/du,dP/dv))`, with u=columns and v=rows, negated if requested.
Positions and grid normals are then interpolated separately; the sampled normal is renormalized to obtain effective N.
The current screener uses this centre as `mesh_index`, step 1 and the renderer's default normal sign.

| Input, current screener | Source indices in model order | Ordered offsets along effective N |
|---|---|---|
| Studio 16, asc | c−8, …, c+7 | −8h, …, +7h |
| Studio 16, desc | c+8, …, c−7 | +8h, …, −7h |
| A-hn 24, asc | c−12, …, c+11 | −12h, …, +11h |
| A-hn 24, desc | c+11, …, c−12 | +11h, …, −12h |

These formulas assume the current zero-shift selection and sufficient stack depth.
At identical P/N/h, the two Studio selections share 15 of 16 planes; the A-hn selections
contain exactly the same 24 planes in reverse order. Both Studio slabs lie inside that A-hn slab.
Thus these comparisons cannot establish evidence from a separate face.
A-hn also constructs `cov = sub[12] > 0`: it selects source plane c in asc and c−1 in desc,
so reversing the slab can change tile admission and output validity despite identical depth support.
Record actual index arrays and masks; do not reinterpret that admission difference as anatomy.

## 2. Account for the full input footprint

For an output ROI, collect every input tile contributing to it, then every selected depth plane.
Studio uses 128×128 input crops, 96×96 central outputs, reflect padding and optional Hann overlap.
The current A-hn path uses 64×64 complete tiles at stride 21, identity TTA and Gaussian blending;
its tile enumerator does not pad the array boundary. Record the wrapper actually called:
the upstream standalone helper also offers other TTA.
Include the union of all contributing tiles, not only the displayed output pixels.
Reflection or repeated pixels reuse existing source data and do not create new CT observations.

Trace each input sample through the actual XY interpolation, surface/normal interpolation,
depth offsets, resampling and CT interpolation to its source voxels.
The streaming CT sampler is trilinear: include every neighbor with positive interpolation weight,
not merely the rounded sample centre. Record source level and upstream downsampling/filter support.
Separated slab centres do not prove separated voxel footprints; compare the traced supports.
If exact tracing is unavailable, retain a conservative footprint and label overlap status unresolved.

## 3. Establish anatomical correspondence before comparing maps

Use CT anatomy to map homologous tangential ROIs between the two traced surfaces.
Keep the measured displacement and orientation; do not align or choose surfaces by maximizing ink agreement.
Record crop origins, pixel-centre convention, scale, chart mapping and source voxel-to-physical transform.
For an affine physical transform `X=AQ+b`, transform the actual sample positions Q.
The sampling displacement becomes `A(h*N)`; do not silently treat it as h physical units.
A geometric surface normal transforms by inverse transpose, with chart orientation tracked separately.
For nonlinear mappings, retain the local Jacobian and the transformed sample positions.

Distinguish **the opposite face of the same sheet** from **a face on a neighboring sheet**.
This requires CT-based sheet continuity and an explicit correspondence, including uncertainty.
Negating a normal at the same surface, reversing a tensor, or shifting a stack is not that evidence.
Use an anatomically traced surface for each proposed face; avoid a universal offset interpreted as sheet thickness.

Compare only the homologous ROI where both registered CT and model/order validity masks hold.
When warping masks, require support for all interpolation contributors; missing support remains unknown.
The per-order masks and `valid_ct_mask` do not certify same-sheet identity or complete model-context validity.
The streaming CT mask covers every rendered plane at each pixel, which is a different object
from the full XY/depth input footprint of an output prediction.
Report common-support area and exclusions. A zero outside support is not a negative ink observation.

## 4. Minimum comparison receipt

Retain executed wrapper/renderer revisions, model hashes, volume revision/level, surface and normal hashes,
ordered plane indices/offsets, interpolation/padding settings, tile starts and input tensor hashes.
Attach the anatomical correspondence, registration uncertainty, per-order masks and common ROI mask.
Report input-support overlap as verified shared / verified disjoint / unresolved, with the method used.
Shared source voxels mean correlated evidence; different checkpoints do not remove that dependence.
Even disjoint input support does not establish independent training, correct anatomy or a reading.

## Open questions

- Can each runner export selected-plane coordinates or conservative source-voxel footprints for its tile list?
- Which comparisons have CT-traced sheet/face correspondence, and which have only a normal or order label?

## Next actions

- Runner maintainers: retain the minimum receipt for the next already-planned control comparison.
- Reviewers: inspect common-support maps and CT correspondence before assigning a face or counting corroboration.

[S]: https://github.com/JorisViaudQuantAI/Scrollprize/blob/d31c9bde0bb90caab21724b05a9a254e825e1037/gemini_lane/screen_scroll_rtx4060.py
[R]: https://github.com/JorisViaudQuantAI/Scrollprize/blob/d31c9bde0bb90caab21724b05a9a254e825e1037/gemini_lane/stream_snap_render.py
[T]: https://github.com/JorisViaudQuantAI/Scrollprize/blob/d31c9bde0bb90caab21724b05a9a254e825e1037/firstletters-colab/studio_t4/studio_t4.py
[A]: https://github.com/SirProdigle/pherc0306b-first-letters/blob/feabff6c54f95bd8e52a90e0a7a76881ee67d4cc/submission/code/ink_v8.py
[M]: https://github.com/SirProdigle/pherc0306b-first-letters/blob/feabff6c54f95bd8e52a90e0a7a76881ee67d4cc/docker/context.tsv
