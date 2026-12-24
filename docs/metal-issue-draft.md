# Draft for review — large MPS depth-tap convolution error with sliced weights

On Apple M4, macOS 26.6.2 arm64, Python 3.14.7, torch 2.12.1 and Villa ecd2c46e6d4c97efb8f18b3b1e0af4cb5f66e3ce, the optimized Conv3d path can produce very different values from CPU. This report is unpublished.

Run the [operator sweep](../scripts/p31_metal.py) and [isolated weight experiment](../scripts/p31_taps.py) in the locked [Villa environment](p21-reference.md), with PYTORCH_ENABLE_MPS_FALLBACK=0. No checkpoint or scan is needed. Inputs are seeded synthetic float32 tensors. Expected behavior is agreement with CPU Conv3d within ordinary FP32 accumulation differences.

With shape (1,32,96,96,96), 8 output channels, kernel 3, stride 1 and padding 1, the default stack limit selects the depth-tap path in vesuvius/models/utilities/mps_conv3d.py. Maximum absolute error measured 4.15836 and persists in the interior. Making the input alone contiguous by cloning leaves the error unchanged. Cloning only the sliced weight passed to F.conv2d using contiguous_format reduces maximum error to 3.5763e-6. A forced tap path on a 16³ input exhibits the same pattern. The independent sweep also found large errors with 32 channels and stride 1 across three sizes. Native and stacked controls stayed below 3.6e-6. Both transposed-convolution controls matched CPU exactly.

Investigate the MPS treatment of conv.weight[:, :, k] and its strides. The experiment implicates the weight layout on this stack. Attribution between Villa and PyTorch requires further testing. No normalization or softmax occurs in the reproducer. A candidate mitigation is to materialize contiguous kernel planes. Test on additional PyTorch releases and machines before adopting it. The full optimized model remains experimental.

[Raw sweep](../benchmarks/p31/metal.json) · [Layout results](../benchmarks/p31/taps.json) · [Earlier scientific comparison](../benchmarks/P2.1.md)
