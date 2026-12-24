"""Additional CPU control in Villa's environment, using bounded workspace only."""

from pathlib import Path
import sys
import numpy as np
import torch
from vesuvius.models.run import inference

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from papyron.inference.cpu import bound_workspace

torch.set_num_threads(4)
original = inference.load_model_for_inference


def cpu_control(*args, **kwargs):
    info = original(*args, **kwargs)
    model = info["network"]
    bound_workspace(model)

    def capture(module, inputs, output):
        np.save("outputs/p21/cpu-control/float32.npy", output.detach().cpu().numpy()[0])

    model.register_forward_hook(capture)
    return info


if __name__ == "__main__":
    inference.load_model_for_inference = cpu_control
    inference.main()
