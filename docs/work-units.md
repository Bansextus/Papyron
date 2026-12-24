# Work-unit format v1

Each job declares the following fields. A consumer rejects missing identity fields, invalid ranges, incompatible backend, or a different input checksum.

| Field | Baseline value or rule |
|---|---|
| schema_version | 1 |
| dataset | PHercParis4/20260411134726-2.400um-0.2m-78keV-masked.zarr |
| level, axes, spacing_um | 2, ZYX, [9.6,9.6,9.6] |
| region | [[9472,9664],[4096,4288],[4096,4288]], half-open |
| model, revision, checkpoint_sha256 | scrollprize/surface_recto, 86f026f8be537db336e2854650db0b40c004ad49, 2e7e4be80b2e3640ad5cf6bbf84628808c67bf6ef955288b27c2b34be80c776f |
| backend | cpu, float32 |
| partition | num_parts=1, part_id=0 |
| inputs | Volume HTTPS root, array metadata, chunk keys and digests from provenance.json, three pinned Hub objects |
| expected_outputs | foreground.npy (192³ float32), inspection.png, provenance.json, benchmark.json |
| provenance | Scan checksum, source terms, environment, model hashes, normalization, patch size, TTA setting, timing units |

For sliding-window work, each part must share the same model, grid, overlap, ROI, preprocessing and coordinate frame. Villa's num_parts and part_id partition the ROI along Z. Collect every logits/coordinate pair before Gaussian-weighted blending and finalization. Preserve global origins when transferring independent stores. The in-memory path can instead write disjoint output chunks with a shared fresh blend_run_id. Part zero initializes the store. Wait for all parts before consuming it. Independently finalized adjacent single patches are unsuitable for seam-free reconstruction. [Upstream partitioning semantics](https://github.com/ScrollPrize/villa/blob/ecd2c46e6d4c97efb8f18b3b1e0af4cb5f66e3ce/vesuvius/docs/inference.md)

## Protocol papyron.work/2.1

The [first](../benchmarks/p21/native/work-0.json) and [second](../benchmarks/p21/native/work-1.json) independent inputs pin a two-patch experiment. The serialized partition includes the scan source, level, patch hashes in order of increasing Z, chunk hashes, whole crop digest, model files, Villa revision, convolution selection, backend, precision, preprocessing and required aggregation. Each array digest covers contiguous uncompressed C-order bytes. All triples are Z,Y,X, and intervals exclude their upper end. The global patch origin plus context_shape specifies the complete input. The 288-plane crop is the grid domain. Workers may share a local store or reconstruct it from the listed chunk keys using the acquisition metadata. The original scan is CC BY-NC 4.0. Credit Angelotti et al., Vesuvius Challenge – CT Scans of Herculaneum Papyri.

The coordinate store contains local int32 triples. Add crop_origin to recover absolute level-2 coordinates. Outputs are two-channel float16 logits in patch, class, Z, Y, X order. Check the recorded part against the expected origin, require exactly one contribution per coordinate, and combine the pairs with the pinned blend_and_finalize binary workflow. For the reproduction test require equality of the decoded logits and the resulting uint8 volume against the one-worker run. A repeated launch requires a fresh output location. The protocol only specifies this fixed two-job geometry.
