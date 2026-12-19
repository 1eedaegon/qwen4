import pytest

import thorbench.runner
import thorbench.runtime


@pytest.fixture(autouse=True)
def no_real_host_changes(monkeypatch):
    """Unit tests never touch the host Docker daemon, page cache, sysctl or GPU."""
    monkeypatch.setattr(thorbench.runtime, "managed_containers", lambda: [])
    monkeypatch.setattr(thorbench.runner, "drop_caches", lambda: None)
    monkeypatch.setattr(thorbench.runner, "gpu_healthy", lambda: True)
    monkeypatch.setattr(thorbench.runtime, "drop_caches", lambda: None)
    # The live benchmark on this Thor moves MemAvailable by tens of GiB; release
    # checks in fake-server tests must not depend on it.
    monkeypatch.setattr(thorbench.runner, "reusable_memory", lambda config: 100 * 2**30)
    monkeypatch.setattr(thorbench.runner, "driver_held_bytes", lambda: 0)
