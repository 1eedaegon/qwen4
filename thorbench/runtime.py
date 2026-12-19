import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path

import httpx


def read_text(path):
    try:
        return Path(path).read_text()
    except OSError as exc:
        return f"unavailable: {exc}"


def available_memory():
    lines = read_text("/proc/meminfo").splitlines()
    return next(int(line.split()[1]) * 1024 for line in lines if line.startswith("MemAvailable:"))


# Jetson keeps freed GPU pages cached in the driver (nvmap) for reuse by the next
# CUDA allocation. They are in no /proc/meminfo category, so MemAvailable drops after
# a large server exits although nothing leaked. Measured on this Thor: with 26 GiB
# retained, a fresh 32 GiB cudaMalloc+memset left MemAvailable unchanged, i.e. the
# cache is reused first and is larger than the nvmap `pool_size` parameter suggests.
NVMAP_POOL_PAGES = "/sys/module/nvmap/parameters/pool_size"
COUNTED = ("MemFree", "Buffers", "Cached", "SwapCached", "AnonPages", "Slab", "PageTables",
           "KernelStack", "VmallocUsed", "Percpu")


def parse_meminfo(text):
    values = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        fields = rest.split()
        if fields and fields[0].isdigit():
            values[name] = int(fields[0]) * 1024
    return values


def unaccounted_bytes(info):
    """Memory in no meminfo category: driver allocations, including the nvmap pool."""
    return info["MemTotal"] - sum(info.get(key, 0) for key in COUNTED)


def has_nvmap():
    return Path(NVMAP_POOL_PAGES).exists()


def effective_available(idle_unaccounted=None):
    """MemAvailable plus driver-cached GPU pages that a new server reuses first.

    The cache is estimated as growth of unaccounted memory over an idle reference
    taken before any large model ran. Only valid while no server is running (the
    runner guarantees that via container/port checks); a leaked *process* still
    shows up in AnonPages/Cached and is not credited. Without nvmap or a reference
    this is plain MemAvailable.
    """
    info = parse_meminfo(read_text("/proc/meminfo"))
    if idle_unaccounted is None or not has_nvmap():
        return info["MemAvailable"]
    return info["MemAvailable"] + max(0, unaccounted_bytes(info) - idle_unaccounted)


def capture(command, timeout=10):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        return {"returncode": result.returncode, "output": result.stdout + result.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}


def snapshot():
    return {"platform": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version(), "meminfo": read_text("/proc/meminfo"),
            "vmstat": read_text("/proc/vmstat"), "pressure": read_text("/proc/pressure/memory"),
            "jetpack": read_text("/etc/nv_tegra_release"),
            "nvidia_smi": capture(["nvidia-smi"]),
            "nvpmodel": capture(["nvpmodel", "-q"]),
            "jetson_clocks": capture(["jetson_clocks", "--show"]),
            # Recorded as performance factors (see factors.py).
            "gpu_power_control": read_text("/sys/bus/pci/devices/0000:01:00.0/power/control").strip(),
            "gpu_runtime_status": read_text("/sys/bus/pci/devices/0000:01:00.0/power/runtime_status").strip(),
            "min_free_kbytes": read_text("/proc/sys/vm/min_free_kbytes").strip()}


MANAGED_LABEL = "label=thorbench.managed=true"


class ReleaseError(RuntimeError):
    """Previous server did not give its memory back; never start the next one."""


def managed_containers():
    if shutil.which("docker") is None:
        return []  # No Docker means no container this harness could have started.
    listed = capture(["docker", "ps", "-aq", "--filter", MANAGED_LABEL], timeout=30)
    if listed.get("returncode") != 0:
        raise ReleaseError(f"cannot list managed containers: {listed}")
    return listed["output"].split()


def driver_held_bytes():
    return unaccounted_bytes(parse_meminfo(read_text("/proc/meminfo")))


def settled(history, now, window_s, slack_bytes):
    """True once driver-held memory stopped falling for a whole window."""
    if not history or now - history[0][0] < window_s:
        return False
    recent = [value for stamp, value in history if stamp >= now - window_s]
    return max(recent) - recent[-1] < slack_bytes


def ensure_released(baseline_bytes, tolerance_bytes, timeout_s, poll_s=2.0, measure=None,
                    held=None, settle_s=0, settle_slack=2**29):
    """Block until no owned container remains, the driver has finished returning
    the previous server's memory (held() stops falling for settle_s), and
    measured memory has recovered. Only labelled containers are force-removed.

    Observed on Thor: after a server exits the driver can still hold ~95 GiB for a
    while; starting the next server then left almost no free memory.
    """
    deadline = time.monotonic() + timeout_s
    forced, history = [], []
    while True:
        try:
            leftovers = managed_containers()
        except ReleaseError as exc:
            leftovers = [f"unknown ({exc})"]  # Transient docker error: keep polling.
        else:
            if leftovers:
                forced = forced + leftovers
                capture(["docker", "rm", "-f", *leftovers], timeout=60)
        now = time.monotonic()
        history = [] if leftovers or held is None else history + [(now, held())]
        quiet = held is None or settle_s <= 0 or settled(history, now, settle_s, settle_slack)
        available = (measure or available_memory)()
        if not leftovers and quiet and available >= baseline_bytes - tolerance_bytes:
            return {"available_bytes": available, "baseline_bytes": baseline_bytes,
                    "forced_container_removal": forced,
                    "driver_held_bytes": history[-1][1] if history else None}
        if now > deadline:
            raise ReleaseError(
                f"memory not released: available={available / 2**30:.1f} GiB, "
                f"before start={baseline_bytes / 2**30:.1f} GiB, containers={leftovers}, "
                f"driver still releasing={not quiet}")
        time.sleep(poll_s)


def clear_orphans(timeout_s=300, settle_bytes=2**29, poll_s=2.0):
    """Startup cleanup after a hard kill (SIGKILL/OOM) of a previous run.

    Removes containers carrying this harness's label, then waits until MemAvailable
    stops rising so the first preflight/baseline is not taken mid-release.
    """
    removed = ensure_released(0, 0, timeout_s, poll_s)["forced_container_removal"]
    if removed:
        deadline, previous = time.monotonic() + timeout_s, available_memory()
        while time.monotonic() < deadline:
            time.sleep(poll_s)
            current = available_memory()
            if current - previous < settle_bytes:
                break
            previous = current
        print(f"Removed orphan containers from an earlier run: {removed}", flush=True)
    return removed


class GpuError(RuntimeError):
    """GPU or NVIDIA container runtime is unusable; continuing would only skip work."""


# Jetson: the driver's own allocations (GSP firmware buffers, cudaMalloc) fail
# when MemFree is exhausted by page cache, even though MemAvailable looks large.
# Observed here: cudaMalloc OOM with 65 GiB MemAvailable, then a GSP
# NV_ERR_NO_MEMORY that took the GPU down until reboot.
SUDO = "/usr/bin/sudo"
DROP_CACHES = [SUDO, "-n", "/usr/bin/tee", "/proc/sys/vm/drop_caches"]
MIN_FREE_PATH = "/proc/sys/vm/min_free_kbytes"
MIN_FREE_KB = 2 * 1024 * 1024


def set_min_free(kb):
    return [SUDO, "-n", "/usr/sbin/sysctl", "-w", f"vm.min_free_kbytes={kb}"]


def gpu_healthy():
    result = capture(["nvidia-smi", "-L"], timeout=30)
    return result.get("returncode") == 0 and "GPU 0" in result.get("output", "")


def evict_files(paths):
    """Drop page cache of our own model files (unprivileged posix_fadvise)."""
    for path in paths:
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def drop_caches():
    os.sync()
    result = subprocess.run(DROP_CACHES, input="3\n", capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"drop_caches failed (passwordless sudo rule missing?): {result.stderr.strip()}")


GPU_POWER_CONTROL = "/sys/bus/pci/devices/0000:01:00.0/power/control"


def write_root(path, value):
    result = subprocess.run([SUDO, "-n", "/usr/bin/tee", path], input=f"{value}\n",
                            capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(f"cannot write {path} (passwordless sudo rule missing?): {result.stderr.strip()}")


def sudo_available():
    """True when the passwordless rule for drop_caches works (README)."""
    os.sync()
    result = subprocess.run(DROP_CACHES, input="3\n", capture_output=True, text=True, timeout=300)
    return result.returncode == 0


KEEPALIVE_LABEL = "thorbench.keepalive=true"  # Not the managed label: release checks ignore it.


class GpuKeepalive:
    """No-root alternative to power/control=on: a tiny kernel every 100 ms keeps
    the GPU from runtime-suspending while idle between servers."""

    def __init__(self, image, log_path, ready_timeout_s=180):
        self.image, self.log_path, self.ready_timeout_s = image, Path(log_path), ready_timeout_s
        self.name = f"thorbench-keepalive-{os.getpid()}"
        self.proc = self.log = None

    def argv(self):
        source = str(Path(__file__).with_name("keepalive.cu"))
        return ["docker", "run", "--rm", "--name", self.name, "--label", KEEPALIVE_LABEL,
                "--runtime=nvidia", "--env", "NVIDIA_VISIBLE_DEVICES=all",
                "--env", "NVIDIA_DRIVER_CAPABILITIES=compute,utility",
                "--mount", f"type=bind,src={source},dst=/k/keepalive.cu,readonly",
                "--entrypoint", "bash", self.image, "-c",
                "nvcc -arch=sm_110 -o /tmp/keepalive /k/keepalive.cu && exec /tmp/keepalive"]

    def __enter__(self):
        stale = capture(["docker", "ps", "-aq", "--filter", f"label={KEEPALIVE_LABEL}"], timeout=30)
        if stale.get("returncode") == 0 and stale["output"].split():
            capture(["docker", "rm", "-f", *stale["output"].split()], timeout=60)
        from .containers import clean_environment
        self.log = self.log_path.open("w")
        self.proc = subprocess.Popen(self.argv(), stdout=self.log, stderr=subprocess.STDOUT,
                                     env=clean_environment(os.environ), start_new_session=True)
        deadline = time.monotonic() + self.ready_timeout_s
        while time.monotonic() < deadline:
            text = read_text(self.log_path)
            if "KEEPALIVE READY" in text:
                return self
            if "KEEPALIVE FAIL" in text or self.proc.poll() is not None:
                break
            time.sleep(1)
        self.__exit__()
        raise GpuError(f"GPU keepalive did not start; see {self.log_path}")

    def __exit__(self, *_):
        capture(["docker", "rm", "-f", self.name], timeout=60)
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.log is not None:
            self.log.close()


class MemoryPolicy:
    """Run-wide host settings for Thor, all restored on exit (also on Ctrl-C/SIGTERM).

    - GPU runtime power management off (power/control=on). The crash on
      2026-11-04 was the driver failing to allocate the GSP save buffer during an
      idle autosuspend (autosuspend_delay 500 ms -> between every server restart).
    - vm.min_free_kbytes raised so driver allocations keep free pages.
    """

    def __init__(self, enabled=True, min_free_kb=MIN_FREE_KB, power_path=GPU_POWER_CONTROL,
                 probe=sudo_available):
        self.enabled, self.min_free_kb, self.power_path = enabled, min_free_kb, power_path
        self.probe = probe
        self.original_min_free = self.original_power = None
        self.sudo_ok = False

    def __enter__(self):
        if not self.enabled:
            return self
        self.sudo_ok = self.probe()
        if not self.sudo_ok:
            print("No passwordless sudo rule: using GPU keepalive and own-file cache eviction "
                  "instead of power/control, drop_caches and min_free_kbytes.", flush=True)
            return self
        self.original_power = read_text(self.power_path).strip()
        if self.original_power != "on":
            write_root(self.power_path, "on")
            if read_text(self.power_path).strip() != "on":
                raise RuntimeError("GPU runtime power management could not be disabled")
        self.original_min_free = int(read_text(MIN_FREE_PATH).strip())
        if self.original_min_free < self.min_free_kb:
            result = subprocess.run(set_min_free(self.min_free_kb), capture_output=True, text=True, timeout=30)
            if result.returncode != 0:
                raise RuntimeError(f"cannot set vm.min_free_kbytes: {result.stderr.strip()}")
        return self

    def __exit__(self, *_):
        if not self.enabled or not self.sudo_ok:
            return
        if self.original_min_free is not None and self.original_min_free < self.min_free_kb:
            subprocess.run(set_min_free(self.original_min_free), capture_output=True, timeout=30)
        if self.original_power not in (None, "on"):
            try:
                write_root(self.power_path, self.original_power)
            except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                print(f"WARNING: restore {self.power_path}={self.original_power} manually: {exc}", flush=True)


def recover_memory():
    """After a failure: remove leftover servers of this harness, wait until the
    driver has returned memory, and drop the page cache when sudo allows it."""
    removed = clear_orphans()
    try:
        drop_caches()
    except (RuntimeError, OSError, subprocess.SubprocessError):
        pass  # No sudo rule: own-file eviction still happens before each server.
    return removed


MAX_STEP_ATTEMPTS = 3


def with_recovery(step, label):
    """Run a pipeline step up to MAX_STEP_ATTEMPTS times, recovering memory between
    tries. GPU/release errors and interrupts are never retried."""
    for number in range(1, MAX_STEP_ATTEMPTS + 1):
        try:
            return step()
        except (GpuError, ReleaseError, KeyboardInterrupt):
            raise
        except Exception as exc:
            if number == MAX_STEP_ATTEMPTS:
                raise
            print(f"{label} failed ({type(exc).__name__}: {exc}); recovering memory, "
                  f"retry {number + 1}/{MAX_STEP_ATTEMPTS}", flush=True)
            recover_memory()


def port_available(port):
    try:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False


def stop_group(proc, timeout):
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        proc.wait()
        return
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        proc.poll()  # Reap the group leader while still checking remaining children.
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(.05)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait(timeout=max(timeout, 1))


class Server:
    def __init__(self, command, env, port, directory, startup_timeout=1800,
                 stop_timeout=30, min_available_bytes=0):
        self.command, self.env, self.port = command, env, port
        self.directory = Path(directory)
        self.startup_timeout, self.stop_timeout = startup_timeout, stop_timeout
        self.min_available_bytes = min_available_bytes
        self.proc = self.telemetry = self.monitor = None
        self.handles = []
        self.stopped = threading.Event()
        self.memory_abort = False
        self.url = f"http://127.0.0.1:{port}"

    def __enter__(self):
        if not port_available(self.port):
            raise RuntimeError(f"port {self.port} already occupied; refusing to touch existing server")
        self.directory.mkdir(parents=True, exist_ok=True)
        log = (self.directory / "server.log").open("w")
        self.handles = [log]
        try:
            self.proc = subprocess.Popen(self.command, env={**os.environ, **self.env},
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            self.start_telemetry()
            self.monitor = threading.Thread(target=self.watch_memory, daemon=True)
            self.monitor.start()
            self.wait_ready()
            return self
        except BaseException:
            self.close()
            raise

    def start_telemetry(self):
        log = (self.directory / "tegrastats.log").open("w")
        self.handles = self.handles + [log]
        try:
            self.telemetry = subprocess.Popen(["tegrastats", "--interval", "1000"],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            log.write(f"unavailable: {exc}\n")
            log.flush()

    def watch_memory(self):
        try:
            with (self.directory / "memory.jsonl").open("w") as output:
                while not self.stopped.is_set():
                    try:
                        available = available_memory()
                    except (OSError, ValueError, StopIteration) as exc:
                        output.write(json.dumps({'time': time.time(), 'monitor_error': type(exc).__name__}) + '\n')
                        raise
                    output.write(f'{{"time":{time.time()},"available_bytes":{available}}}\n')
                    output.flush()
                    if available < self.min_available_bytes:
                        self.abort_for_memory()
                        return
                    self.stopped.wait(1)
        except (OSError, ValueError, StopIteration):
            self.abort_for_memory()

    def abort_for_memory(self):
        self.memory_abort = True
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    def wait_ready(self):
        deadline = time.monotonic() + self.startup_timeout
        with httpx.Client(base_url=self.url, timeout=1, trust_env=False) as client:
            while time.monotonic() < deadline:
                if self.memory_abort:
                    raise RuntimeError("available memory fell below configured guard")
                if self.proc.poll() is not None:
                    raise RuntimeError(f"server exited {self.proc.returncode}; see server.log")
                try:
                    if client.get("/health").status_code == 200:
                        return
                except httpx.HTTPError:
                    pass  # Connection refusal is expected during model loading.
                time.sleep(.1)
        raise TimeoutError("server readiness deadline exceeded")

    def close(self):
        self.stopped.set()
        if self.monitor:
            self.monitor.join(timeout=2)
        try:
            stop_group(self.proc, self.stop_timeout)
        finally:
            stop_group(self.telemetry, self.stop_timeout)
            for handle in self.handles:
                handle.close()

    def __exit__(self, *_):
        self.close()
