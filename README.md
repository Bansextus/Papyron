# Papyron

Papyron runs one native 192³ patch of the ScrollPrize recto surface detector on a real Paris 4 micro-CT scan. Run commands from the repository root. The local data, model and output directories are excluded from Git.

## Reproduce on macOS arm64

Use CPython 3.10.22 with the macOS arm64 environment snapshot. The first download needs roughly 820 MB for the model plus 16 MiB for scan chunks. Allow additional space for Python packages, outputs and OS swap.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-macos-arm64.txt
python -m pip install --no-deps -e .
papyron doctor
python scripts/prepare.py
papyron run --model surface_recto \
  --dataset PHercParis4/20260411134726-2.400um-0.2m-78keV-masked.zarr \
  --region '9472:9664,4096:4288,4096:4288' --device cpu --output outputs/run1
papyron run --output outputs/run2 --device cpu
python -m unittest discover -s tests/unit -v
python -m unittest discover -s tests/integration -v
```

Use fresh output directories. On interruption the CLI exits with status 130 and an incomplete directory can remain. A completed run has a benchmark report. Integration tests compare both persisted probability volumes. On another platform install the project from pyproject.toml and record its environment separately.

## Scientific method

Paris 4 volume 20260411134726 is a masked 78 keV reconstruction. The archive's volume name gives 2.400 µm native spacing. Level 2 has a verified 4× downsampling along Z, Y and X. The baseline reads eight uncompressed 128³ chunks from OME-Zarr v2, stores their ETags and SHA-256 digests, then assembles a 192³ uint8 patch at 9.6 µm isotropic spacing. Bounds are half-open level-2 voxels. NGFF 0.4 denotes the metadata specification. A separate dataset release number is unavailable. The volume key, metadata and digests identify the input. [Vesuvius Challenge open data](https://github.com/ScrollPrize/open-data)

The pinned model is a 3D nnU-Net residual encoder U-Net. Its checkpoint names the custom trainer nnUNetTrainerMedialSurfaceRecall. Papyron instantiates the original dynamic-network-architectures implementation from the published 3d_fullres plan, strictly loads its trained weights, applies the plan's CT clipping and standardization, and runs a single evaluation-mode forward pass. It writes class-1 softmax probabilities as float32 Z,Y,X. The model dataset calls this class “fiber”. Image coordinates are local to the crop. The center axial slice, continuous prediction and density overlay are in inspection.png. No threshold or mirroring is applied. There are no overlapping logits in this workload. Papyron uses this direct single-patch adapter rather than the multi-window Villa executable. Numerical equivalence to Villa's default TTA workflow has not been established. Domain shift and crop boundaries can affect probabilities. These outputs have no expert annotations or validated text interpretation. [Official model and configuration](https://huggingface.co/scrollprize/surface_recto/tree/86f026f8be537db336e2854650db0b40c004ad49)

The Villa revision reviewed was ecd2c46e6d4c97efb8f18b3b1e0af4cb5f66e3ce. Its Python package requires Python 3.14 and its models extra includes PyTorch, nnU-Net and monorepo native packages. Its predictor documents CPU and CUDA, global half-open bounding boxes and automatic expansion to model patch size. For multiple patches it emits logits and coordinates, blends overlaps and finalizes the foreground probability volume. Papyron's CPU path is independent of that full environment. MPS support for this model is unverified. CUDA is selectable on a CUDA-enabled PyTorch installation and has no Papyron baseline here. Minimum viable RAM/VRAM remains unmeasured. [Villa inference workflow](https://github.com/ScrollPrize/villa/blob/ecd2c46e6d4c97efb8f18b3b1e0af4cb5f66e3ce/vesuvius/docs/inference.md)

## Attribution and scope

Scan credit: Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. The portal specifies CC BY-NC 4.0 unless an asset specifies otherwise. The model repository declares Apache-2.0. The overlay is a derived visualization. [Dataset citations and terms](https://vesuviuschallenge.org/data) · [ScrollPrize model](https://huggingface.co/scrollprize/surface_recto)

Surface identification is one step in virtual unwrapping. To interpret writing, further surface reconstruction, flattening, ink detection and review are needed. See the [2026 open problems](https://vesuviuschallenge.org/2026_open_problems), [model inventory](docs/model-inventory.md) and [work-unit specification](docs/work-units.md).

The Mac CPU backend limits temporary convolution storage by evaluating output-depth slabs with the required input halo. Each instance-normalization layer still receives its entire feature volume. A regression test compares both strided and unstrided slab results to the native PyTorch operation. An unbounded native CPU attempt was interrupted under heavy swap pressure. The measured baseline uses the bounded backend.

For an independent multi-window pipeline comparison, scripts/villa_reference.py prepares a crop store and calls the separate pinned Villa CLI. Supply its executable on PATH. This optional path has command-construction coverage only. The [example work unit](docs/work-unit.json) records the portable job identity.

## P2.1 reference and partition experiments

See the [P2.1 report](benchmarks/P2.1.md), [isolated Villa setup and commands](docs/p21-reference.md), [numerical criteria](benchmarks/p21/criteria.md) and [work units](docs/work-units.md). The additional integration tests read the completed P2.1 scientific artifacts. For a P2-only checkout use `python -m unittest discover -s tests/integration -p test_baseline.py -v`. The experimental Metal controls run separately from the P2 CLI.

## P3 local engine

See [Core setup and operation](docs/core.md) and the [CPU campaign report](benchmarks/P3.md). Core runs a persistent, local CPU work queue. The scientific integration suite expects the completed P2, P2.1 and P3 artifacts. Use the matching test filename for a single milestone.

## P3.1 portable worker

Install the worker in a clean environment, enter a writable workspace and run `papyron benchmark`. See [installation, Docker and manual exchange](docs/portable.md), [platform matrix](benchmarks/p31/platforms.json) and the [qualification report](benchmarks/P3.1.md).
