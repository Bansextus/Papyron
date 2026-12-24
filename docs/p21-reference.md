# Official reference build and reproduction

The predictor is installed separately from Papyron. The P2 build failure came from the required native CMake package configuration at vc_reader/CMakeLists.txt line 45. Installing the Python models extra alone does not supply nlohmann_jsonConfig.cmake.

The tested machine uses arm64 Homebrew under /opt/homebrew. Native ingredients included nlohmann-json 3.12.0, Boost 1.92.0_1, concurrentqueue 1.0.5, c-blosc 1.21.7, c-blosc2 3.9.0, zstd 1.6.0 and pkgconf 3.0.11. Villa's build fetched ScrollPrize/vc-delta3d v0.3.2, commit 427248122a088bad7d5b1209ea55c311de3378bb. Use Homebrew formulae and the committed Villa uv.lock. The inference-only sync omits the geometry and object-store packages. It leaves Villa source and the lockfile unchanged.

```sh
HOMEBREW_NO_INSTALL_CLEANUP=1 HOMEBREW_NO_INSTALLED_DEPENDENTS_CHECK=1 brew install nlohmann-json boost concurrentqueue c-blosc c-blosc2 pkgconf
git clone --filter=blob:none --no-checkout https://github.com/ScrollPrize/villa.git /tmp/papyron-villa-p2
git -C /tmp/papyron-villa-p2 sparse-checkout set vesuvius vc_reader vc_object_store volume-cartographer gpu_manager
git -C /tmp/papyron-villa-p2 checkout ecd2c46e6d4c97efb8f18b3b1e0af4cb5f66e3ce
cd /tmp/papyron-villa-p2/vesuvius
CMAKE_PREFIX_PATH=/opt/homebrew CMAKE_BUILD_PARALLEL_LEVEL=4 uv sync --locked --extra models --python /opt/homebrew/bin/python3.14 --no-install-package volume-cartographer --no-install-package vc-object-store
```

From the Papyron repository, activate its P2 environment. Run scripts/p21.py with the prepare, single, compare, multi, worker --part 0, worker --part 1, aggregate, and verify phases in that order. Pass --bin if the isolated executables have a different location. Both parts read the same bounded local Zarr volume and produce independent stores. For a new run, select a fresh workspace or archive the existing experiment folders. Preserve the original P2 data and outputs.

The grid is generated for a published, checksummed crop of shape 288×192×192. Add the crop origin (9472,4096,4096) to each emitted coordinate to obtain a level-2 position. Applying a bbox directly to the entire Paris 4 store would use the full-scan grid and could produce different patches. The two 192³ contexts overlap by 96 planes. Each worker evaluates an entire model input, including full instance-normalization domains. Papyron's internal CPU optimization changes only the workspace needed by individual zero-padded, unit-dilation convolutions. Its depth ranges include the complete kernel halo. Dilated convolutions retain the native PyTorch path.

Source references: [predictor](https://github.com/ScrollPrize/villa/blob/ecd2c46e6d4c97efb8f18b3b1e0af4cb5f66e3ce/vesuvius/src/vesuvius/models/run/inference.py), [sliding window and partitioner](https://github.com/ScrollPrize/villa/blob/ecd2c46e6d4c97efb8f18b3b1e0af4cb5f66e3ce/vesuvius/src/vesuvius/data/vc_dataset.py), [Gaussian aggregation](https://github.com/ScrollPrize/villa/blob/ecd2c46e6d4c97efb8f18b3b1e0af4cb5f66e3ce/vesuvius/src/vesuvius/models/run/blending.py).

### Reproduction sequence

Use the P2 environment's locked dependencies, which include Zarr 2.18.3. Keep both original P2 outputs available. The first sequence exercises the default Metal implementation. The second uses Villa's documented source-level environment switch for native convolutions. Run on an MPS-visible host. The wrapper disables automatic MPS fallback. The two workers must finish before aggregation. Output locations are exclusive.

```sh
set -e
villa_bin=/tmp/papyron-villa-p2/vesuvius/.venv/bin
python scripts/p21.py prepare
PYTORCH_ENABLE_MPS_FALLBACK=0 python scripts/p21_mps.py
"$villa_bin/python" scripts/p21_input_check.py
python scripts/p21_layers.py papyron
"$villa_bin/python" scripts/p21_layers.py villa
python scripts/p21.py single
python scripts/p21.py compare
P21_SUFFIX=-native VESUVIUS_MPS_NATIVE_CONV3D=1 python scripts/p21.py single
P21_SUFFIX=-native python scripts/p21.py compare
mkdir -p outputs/p21/cpu-control
"$villa_bin/python" scripts/p21_cpu.py --model_path "$PWD/models" --model_type nnunet --input_dir "$PWD/outputs/p21/single.zarr" --output_dir "$PWD/outputs/p21/cpu-control/parts" --device cpu --num_workers 0 --disable_tta --batch_size 1
for variant in default native; do
  if [ "$variant" = native ]; then
    export P21_ROOT=outputs/p21/native P21_REPORT=benchmarks/p21/native VESUVIUS_MPS_NATIVE_CONV3D=1
    python scripts/p21.py prepare
  fi
  python scripts/p21.py multi
  python scripts/p21.py worker --part 0
  python scripts/p21.py worker --part 1
  python scripts/p21.py aggregate
  python scripts/p21.py verify
done
unset P21_ROOT P21_REPORT VESUVIUS_MPS_NATIVE_CONV3D
python -m scripts.p21_summary
python -m unittest discover -s tests/unit -v
python -m unittest discover -s tests/integration -v
```

The CPU diagnostic attaches the Papyron slab implementation and a capture hook to Villa's loaded network in memory, leaving the upstream source tree intact. It is a shared-kernel control. The independent official runs use the unmodified executable. The standalone comparison consumes float16 raw logits, applies binary foreground softmax using a stable float64 intermediate, and stores float32 probabilities. The partition comparison instead reads Villa's finalized bytes and scales them by 255. The panels show the central axial slice. The difference scale is local to that slice. The two distributions can overplot where counts agree.
