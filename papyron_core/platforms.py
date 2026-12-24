"""Cross-platform limits for a worker running natively or in a Linux container."""

from pathlib import Path
import sys


def memory_available(host_bytes, root=Path("/sys/fs/cgroup")):
    if sys.platform != "linux":
        return host_bytes
    for limit, usage in [
        ("memory.max", "memory.current"),
        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes"),
    ]:
        try:
            capacity = int((root / limit).read_text())
            used = int((root / usage).read_text())
        except (ValueError, OSError):
            continue
        return max(0, min(host_bytes, capacity - used))
    return host_bytes
