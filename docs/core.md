# Papyron Core v3

Run in the trusted project checkout using the P2 virtual environment. Refresh the editable package after upgrading with `python -m pip install -e . --no-deps --no-build-isolation`. The lock includes zarr, numcodecs and fasteners. Follow the [isolated build](p21-reference.md) for the reference tools. Set VILLA_BIN to that environment's executable directory. The core Python interpreter remains the P2 interpreter.

## Campaign

The supplied two work units are the closed Paris 4 CPU campaign. The full command sequence below assumes the existing P2/P2.1 setup and the pinned Villa installation. The first four lines are for a fresh checkout missing the CPU reference. Preserve an existing reference when rerunning. The native P2.1 multi.zarr is the verified union of regions A and B. Reference inference uses the separate Villa environment with the same CPU workspace limiter.

```sh
export VILLA_BIN=/tmp/papyron-villa-p2/vesuvius/.venv/bin
mkdir -p outputs/p3/reference
python scripts/p3_input.py
sh scripts/p3_reference.sh
papyron work inspect docs/work-p3-0.json
papyron benchmark
papyron results verify paris4-cpu-v3-0
papyron results verify paris4-cpu-v3-1
python scripts/p3_measure.py
```

Benchmark submits missing assignments, drains the local queue and automatically runs Villa aggregation. An already completed assignment is verified and reused. Use a separate checkout with fresh .papyron state for a cold repetition. A worker machine needs the same trusted source checkout including benchmarks/p21/native, locked Python packages and a supplied job JSON. A single assignment requires no local reference output. The worker fetches missing data from approved sources. A full comparison requires the reference stores.

```sh
papyron devices
papyron models list
papyron config threads=4 workers=1 retries=1 quota_mib=4096 on_battery=0
papyron work submit docs/work-p3-0.json 10
papyron work submit docs/work-p3-1.json 5
papyron worker start
papyron aggregate paris4-cpu-v3
```

The optional integer is priority, highest first, FIFO ties. Worker start drains and exits. Run queue list, status, history, progress ID, diagnostics, queue cancel ID, queue retry ID or worker stop from another terminal. Stop lets the supervisor terminate the current attempt and requeue it. Cancellation marks the task cancelled. Native inference has no restartable checkpoint. The next launch recovers abandoned attempts. Resource preflight leaves temporarily blocked work queued. Configure on_battery=1 to opt in to unplugged execution.

## Interfaces

- workunits.build, read, validate and fingerprint implement strict template validation against two compiled SHA-256 identities. Canonical JSON sorts keys, uses compact separators and rejects nonfinite values. work migrate accepts the two known native P2.1 descriptors and explicitly maps them to new CPU work. Inspect the emitted manifest before submission.
- resources.capabilities and check wrap Papyron hardware detection and psutil. Only the CPU adapter is enabled. MPS remains experimental. CUDA has no Core execution adapter. Startup settings are snapshotted per drain.
- models.REGISTRY supplies adapter preparation and inference. execution owns the shared validation, cancellation boundary, stage transitions and export. The recto adapter uses full CT normalization and bounded depth convolutions.
- storage caches verified chunks by digest and reuses full local crops only after rehashing. Failed chunks restart individually. The checkpoint restarts from byte zero. Quota checks cover managed state and reserve space per active assignment. Local input caches outside .papyron and separately managed reference stores are excluded.
- state and engine implement SQLite transactions, a local exclusive scheduler lock, subprocess isolation, persisted stage events and recovery. Result directories are staged, renamed and accepted by a database transaction. Consumers must check COMPLETED and verify the manifest. Crash recovery restarts a whole patch.
- aggregation converts two verified results to Villa's local-coordinate pair stores, validates coverage and invokes the pinned Gaussian binary finalizer. A campaign report includes full manifests, coordinates, digests and comparisons when references exist.
- ipc.request(db, operation, args, version=1) is an in-process operation allowlist shared with the CLI. Local CLI processes communicate via the same owner-private state directory. There is no network listener. The trust boundary is the OS account and project directory. This is not a sandbox against other code running under the same account.

## Boundaries

Only macOS arm64 has been exercised. POSIX permissions require equivalent account ACLs on Windows. The reference preparation script uses a POSIX shell. Shared code uses Python subprocess argument lists. Model deserialization uses the existing full PyTorch checkpoint loader after pinned hash verification. The local checkout, dependencies, executable search path and Villa environment are trusted. A public release still requires authenticated distribution, signed manifests, isolated untrusted execution, independent artifact auditing and a dependency vulnerability review. There is no thermal controller, GPU utilization cap or remote dispatcher.
