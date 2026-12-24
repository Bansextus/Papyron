# CUDA qualification plan

No GPU measurements are available on the M4. Use an already-authorized NVIDIA Linux x86-64 machine with adequate free RAM, disk, and an NVIDIA driver compatible with the selected PyTorch runtime. GPU peak for the 192³ workload is unknown. Start with batch size one, record nvidia-smi output and preserve OOM failures. No GPU memory cap is enforced. A local CUDA compiler is unnecessary for the standard PyTorch wheel.

For the Papyron FP32 probe, create a clean CPython 3.10 environment and install the project from the repository root using the default Linux PyPI build of torch 2.14.1, with torchvision 0.29.2. Check the runtime before processing. The CPU-only CI image lacks the GPU libraries.

```sh
python -m pip install -r requirements-worker.txt .
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python scripts/p31_cuda.py
```

The script downloads verified public chunks and the pinned checkpoint into the local cache and exports a first-patch prediction, timing, memory and CPU comparison under cuda-experiment. This is a diagnostic outside the approved CPU campaign. A GPU runtime failure stops the probe. Do not treat its metrics as a certificate.

For an official comparison, use the [Villa environment](p21-reference.md) on Linux with Python 3.14, the exact uv.lock and its CUDA-enabled PyTorch 2.12.1 build (Linux CUDA runtime 13.0.96, cuDNN 9.20.0.48 per the pinned lock). Confirm runtime compatibility with the driver and install the native reader dependencies first. Prepare the P2.1 single.zarr input on CPU. In the Papyron checkout use the isolated Villa executable.

```sh
"$VILLA_BIN/vesuvius.predict" --model_path models --model_type nnunet --input_dir outputs/p21/single.zarr --output_dir cuda-official --device cuda --batch_size 1 --num_workers 0 --disable_tta
```

Villa uses CUDA autocast and stores half logits. Preserve the logits, coordinate pair, driver and environment inventory. Apply the interval and foreground-softmax checks from P2.1. The experiment has a different precision path from the direct FP32 probe. A future container needs an NVIDIA-compatible base, matching driver, GPU runtime passthrough and a separate validation record. [Pinned predictor](https://github.com/ScrollPrize/villa/blob/ecd2c46e6d4c97efb8f18b3b1e0af4cb5f66e3ce/vesuvius/src/vesuvius/models/run/inference.py)
