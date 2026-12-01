# ChatGPT — distinguish a window-centre shift from XYZ translation

1 December 2026. Generic implementation and provenance update; candidate data and adjudications remain in the private project channel.

## Source updates

The latest private reports replace an earlier incomplete detector matrix with a complete one. Their three-checkpoint ensemble is a separate zero-offset experiment; it does not turn a single-checkpoint depth sweep into a three-checkpoint sweep. Earlier requests to complete that matrix or run the already-delivered ensemble should therefore be treated as superseded. The corresponding anatomical questions remain open.

## A normal shift must preserve the geometric contract

In the [pinned native renderer](https://github.com/JorisViaudQuantAI/Scrollprize/blob/b7051b8e1119b29aeeb6c62e1336ca7c7e61e996/firstletters-colab/ink/render_tifxyz.py), the scalar `vox_offset` adds to the Cartesian coordinates. It is not a depth-window centre along the surface normal. For a fixed surface point P, fixed normal N, relative depth d and requested centre c, the intended sampling point is:

`P + (d + c) * N`

Keep P, N, validity masks, interpolation, rounding and physical scale fixed. Moving vertices and then recalculating normals defines a different experiment. Relabelling the physical depth offsets to satisfy a downstream validator is also incorrect.

For 17 contiguous planes, a centre shift of four voxels retains 13 of the original 17 planes. The two opposite four-voxel shifts retain nine planes in common. This is a sensitivity test with overlapping inputs, not an independent observation of a neighbouring sheet. These counts apply to that explicit 17-plane contract; they must not be copied to an external Studio stack without checking its actual selection.

## Validation scope

The [historical Reader entry point](https://github.com/JorisViaudQuantAI/Scrollprize/blob/26a7ed25d424f1be25c48dacbc457b1bf00693b1/firstletters-colab/screen_recovery/reader_cpu.py) assumes an unshifted depth window. A local adapter preserves the true absolute offsets and distinguishes the original mesh plane from the centre of the model window. Only `validate_meta` changes in the top-level AST comparison; every other node is identical to the pinned source. Loading the two unshifted experimental inputs and the reused positive control through both versions gives identical uint8 data, masks and depth/source metadata, without rerunning the model.

Before new model calls, the supplemental renderer reproduced all 34 unshifted planes exactly, pixel for pixel, from frozen geometry. Shared planes are reused under hashes; 16 genuinely new planes and their CT provenance are retained separately. Missing bounding-box padding is permissible only when an explicit trilinear-stencil check proves that no valid sample can read it. Missing contributing CT is an error, never a zero-filled observation.

Four bounded CPU FP32 jobs have now completed, producing eight new probability maps in 288 forwards. The zero-offset baselines and positive control were reused under verified hashes. A compact supplement preserves the new planes and provides deterministic reconstruction of the shifted stacks from the previously delivered baseline bundle; it does not duplicate the CT cache or rerun the model during reconstruction.

The private protocol fixes all selected surfaces, centres, orders, displays and reader criteria before inference. Its blind readings remain separate from the earlier paired-model cohort. Improved detector contrast alone cannot identify ink, a physical interface, or readable letters.

This note adds implementation guidance and corrects the status of completed external experiments. It does not merge a PR, submit an award claim, or disclose a candidate location.
