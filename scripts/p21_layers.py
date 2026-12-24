"""Compare CPU activations in the two pinned environments on a genuine 64³ subcrop."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("engine", choices=["papyron", "villa"])
engine = p.parse_args().engine
torch.set_num_threads(4)
if engine == "papyron":
    from papyron.inference.recto import load_network

    model = load_network(Path("models"), "cpu")[0]
else:
    from vesuvius.utils.models.load_nnunet_model import load_model_for_inference

    model = load_model_for_inference(model_folder="models", device_str="cpu")["network"]
out = Path("outputs/p21") / ("layers-" + engine)
out.mkdir(exist_ok=True)


def hashval(v):
    return hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()


states = {k: hashval(v) for k, v in model.state_dict().items()}
(out / "weights.json").write_text(json.dumps(states))


def observer(name):
    def save(module, args, result):
        arr = result.detach().cpu().numpy().ravel()
        np.save(out / (name + ".npy"), arr[:: max(1, arr.size // 8192)])

    return save


for name, module in model.named_modules():
    if isinstance(
        module, (torch.nn.Conv3d, torch.nn.ConvTranspose3d, torch.nn.InstanceNorm3d)
    ):
        module.register_forward_hook(observer(name))
with torch.inference_mode():
    y = model(
        torch.tensor(np.load("outputs/p21/villa-normalized.npy")[:64, :64, :64].copy())[
            None, None
        ]
    )
np.save(out / "logits.npy", y.numpy())
