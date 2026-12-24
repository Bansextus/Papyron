"""Registered model adapters run exclusively in a disposable process."""

import time, torch
from papyron.inference.recto import MODEL, load_network
from papyron.inference.cpu import bound_workspace


class Recto:
    identifier = MODEL
    devices = ("cpu",)

    def prepare(self, folder):
        self.net, _, self.stats = load_network(folder, "cpu")
        bound_workspace(self.net)

    def infer(self, x, metrics, stage):
        s = self.stats
        tensor = torch.from_numpy(x.astype("float32")).clamp_(
            s["percentile_00_5"], s["percentile_99_5"]
        )
        tensor.sub_(s["mean"]).div_(s["std"])
        stage("RUNNING")
        start = time.perf_counter()
        with torch.inference_mode():
            y = self.net(tensor[None, None])[0].half().numpy()
        metrics["inference_s"] = time.perf_counter() - start
        return y


REGISTRY = {MODEL: Recto}
