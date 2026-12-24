# Portable CPU qualification

Use CPython 3.10 (locally verified with 3.10.22) in a fresh environment. Install the supplied wheel, or build from the trusted repository. Select the CPU package index for Linux and Windows before resolving the other pins. Run from a new writable directory so that the installed package and local SQLite state are isolated from previous work.

```sh
python -m venv .venv
source .venv/bin/activate
# Linux and Windows only
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1+cpu torchvision==0.29.2+cpu
# All targets, from the repository root
python -m pip install -r requirements-worker.txt .
python -m pip check
mkdir run
cd run
papyron benchmark
```

On Windows use PowerShell and activate with `.venv\Scripts\Activate.ps1`. For a standalone wheel replace the project dot with the wheel path, or install the wheel directly to resolve just its declared dependencies. Build with `python -m pip wheel --no-deps . -w outputs/p31`. Linux ARM64 and Windows have candidate wheels. Intel Mac lacks the pinned torch wheel. The macOS snapshot pins shared dependencies. Platform-specific transitive packages can differ. Run `python ../scripts/p31_install.py` in the run directory to capture the actual environment.

**The benchmark command is `papyron benchmark`.** Connect power or explicitly select `papyron config on_battery=1`. Allow 4 GiB writable space, at least 5,632 MiB available per worker and about 845 MB of downloads for a new workspace. Use four threads and one worker for comparison. Completed jobs are reused. The CPU profile accepts the pinned release with the CPU wheel suffix. The inputs are verified chunks, model and two approved work units from P3. The compact CPU control is the original decoded P3 final volume plus SHA-256 digests of both float16 raw patch arrays. Keep the source data attribution and noncommercial terms in [README](../README.md). No checkpoint is embedded.

When VILLA_BIN is unset Core uses the portable two-patch implementation of Villa's Gaussian weighting, epsilon normalization, binary softmax and byte truncation. The exact P3 CPU hashes are mandatory for both raw arrays and final bytes. Set VILLA_BIN for the separate official [reference CLI](core.md). CUDA and MPS are experimental and excluded from this acceptance policy. The [CUDA probe](cuda.md) and [Metal issue draft](metal-issue-draft.md) document separate tests.

## Manual exchange

On host A, run the following from its empty workspace. On host B substitute 1 for both occurrences of the partition number and export to part1. Copy each complete export directory by approved storage to the receiving machine. The receiver needs only the worker installation and the two directories.

```sh
papyron work submit ../docs/work-p3-0.json
papyron worker start
papyron results export paris4-cpu-v3-0 part0
papyron compare part0 part1 comparison
```

The receiver verifies the approved manifests, both digests and coordinates, rejects duplicate or missing contexts and saves comparison.json, prediction.npy, metrics.json and comparison.png. A numerical mismatch fails the command after diagnostic export. The difference map uses the center slice. Boundary means the outer voxel shell. Probability metrics divide finalized uint8 values by 255. Dice and IoU use 0.5 and 0.9. This comparison measures agreement with the CPU control, without anatomical labels.

## Repeat and diagnose

Run `python ../scripts/p31_fetch.py` before the first benchmark to time acquisition separately. To measure a new warm execution, use `python scripts/p31_repeat.py run repeat --threads 2` from the repository. This copies the cache and creates a new queue. The optional --workers 2 requires available memory for both reservations. Check actual overlap in the event history before reporting concurrent performance. An interrupted queue resumes with `papyron worker start`. Use `papyron queue retry ID` for a failed assignment. A transfer interrupted inside a raw chunk restarts that chunk. Checkpoint download restarts from zero. Never share a live SQLite directory between machines.

## Headless Linux

Build and run from the project root with Docker. Use a writable host directory for persistent state and a separate result mount. For example on Linux:

```sh
docker build -t papyron:cpu .
mkdir -p run-state results
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/run-state:/work/.papyron" papyron:cpu config threads=4 workers=1
docker run --rm --user "$(id -u):$(id -g)" --cpus 4 --memory 10g -v "$PWD/run-state:/work/.papyron" papyron:cpu benchmark > results/run.json
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/run-state:/work/.papyron" -v "$PWD/results:/results" papyron:cpu results export paris4-cpu-v3-0 /results/part0
```

Use native hardware for qualification. Record emulation explicitly when selecting another architecture with --platform. Linux reads cgroup v1 or v2 memory limits when exposed. Container RSS and host pressure remain distinct. The image uses a versioned base tag and depends on upstream package availability. No local Docker runtime was detected.

## CI

The software matrix runs offline unit workloads after dependency installation. Scientific qualification is a separate manual dispatch on standard hosted runners for public repositories with a 90-minute job timeout and short artifact retention. Confirm runner memory, repository visibility, limits and billing before dispatch. The workflows use immutable action revisions. They require publication in a GitHub repository. [GitHub limits](https://docs.github.com/en/actions/reference/limits) · [Billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions)

### Reference distribution and reproducibility

The compact reference contains an approximately 9 MiB compressed derivative of the P3 prediction. Rebuild it with `python scripts/p31_package.py` from the original P3 checkout before building a release wheel. Reference inputs and attribution are covered by the Vesuvius Challenge data terms. Preserve attribution for Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, CC BY-NC 4.0. The model repository declares Apache-2.0. The wheel carries no scan chunks or checkpoint. The portable blend follows the pinned [Villa Gaussian implementation](https://github.com/ScrollPrize/villa/blob/ecd2c46e6d4c97efb8f18b3b1e0af4cb5f66e3ce/vesuvius/src/vesuvius/models/run/blending.py) and [binary finalization](https://github.com/ScrollPrize/villa/blob/ecd2c46e6d4c97efb8f18b3b1e0af4cb5f66e3ce/vesuvius/src/vesuvius/models/run/finalize_outputs.py) for this fixed campaign geometry.

For a machine-readable fresh-install report, run the installation script in the installed environment. The repository matrix generator reads the local evidence files from benchmarks/p31. New hardware needs its own result identity, exact environment inventory and independently preserved measurements. Avoid reusing another platform's evidence.
