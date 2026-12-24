import os
import platform
import shutil
import subprocess

import psutil
import torch


def discover():
    cpu = platform.processor()
    gpu = None
    if platform.system() == "Darwin":
        lines = subprocess.check_output(
            ["system_profiler", "SPHardwareDataType", "SPDisplaysDataType"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()
        cpu = next((s.split(":", 1)[1].strip() for s in lines if "Chip:" in s), cpu)
        gpu = next(
            (s.split(":", 1)[1].strip() for s in lines if "Chipset Model:" in s), None
        )
    cuda = torch.cuda.is_available()
    return dict(
        os=platform.platform(),
        architecture=platform.machine(),
        cpu=cpu,
        physical_cores=psutil.cpu_count(logical=False),
        logical_cores=os.cpu_count(),
        ram_bytes=psutil.virtual_memory().total,
        available_ram_bytes=psutil.virtual_memory().available,
        gpu=torch.cuda.get_device_name() if cuda else gpu,
        gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory
        if cuda
        else None,
        free_disk_bytes=shutil.disk_usage(".").free,
        python=platform.python_version(),
        torch=torch.__version__,
        torch_cpu=torch.ones(1).item() == 1,
        cuda=cuda,
        mps=torch.backends.mps.is_available(),
    )
