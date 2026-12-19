"""Sequential experiment runner: exactly one server alive at any time.

Every attempt is start -> ready -> smoke -> warmup -> measure -> stop, followed by
a release check. The next server never starts until the previous one's container
is gone and MemAvailable has recovered (runtime.ensure_released).
"""
import asyncio
import contextlib
import fcntl
import fnmatch
import hashlib
import json
import random
import re
import time
from pathlib import Path

from .client import generate, measure_workload
from .config import GIB
from .matrix import artifact_files, command_for, experiments, placement, preflight, workloads
from .runtime import (GpuError, Server, capture, driver_held_bytes, drop_caches, effective_available,
                      ensure_released, evict_files, gpu_healthy, recover_memory, snapshot)


MEASUREMENT_MODULES = ("client.py", "matrix.py", "metrics.py", "engines.py", "runner.py", "config.py")


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def inventory(config):
    result = {}
    for model, details in config["models"].items():
        for name, path in details["artifacts"].items():
            try:
                result[f"{model}/{name}"] = [{"path": str(p.resolve()), "bytes": p.stat().st_size,
                    "mtime_ns": p.stat().st_mtime_ns} for p in artifact_files(path)]
            except (ValueError, OSError) as exc:
                result[f"{model}/{name}"] = {"error": str(exc)}
    return result


def capability_check(command, help_text):
    flags = set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", help_text))
    return [flag for flag in command if flag.startswith("--") and flag not in flags]


def prepare(config, out, suite, select, resume, cases=None):
    prompt_file = config["benchmark"].get("prompt_file")
    # Artifact paths (in config) embed the pinned Hub revision and files are SHA256
    # verified, so file stat data is recorded but not fingerprinted: a download that
    # lands after a skip, or a refetched corrupt file, must not block resume.
    identity = {"config": config, "suite": suite, "selection": select,
                "cases": sorted((c for c in cases if matches(c["id"], select)), key=lambda c: c["id"])
                         if cases is not None else None,
                "prompt_sha256": hashlib.sha256(Path(prompt_file).read_bytes()).hexdigest() if prompt_file else None,
                # Include engine launch settings and seed/warmup policy as well as
                # metrics: changed measurements must use a new output directory.
                "harness_sha256": hashlib.sha256(b"".join(
                    (Path(__file__).parent / name).read_bytes() for name in MEASUREMENT_MODULES)).hexdigest()}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if not resume:
            raise ValueError("output already exists; choose a new directory or resume")
        if previous["fingerprint"] != fingerprint:
            raise ValueError("resume fingerprint mismatch: configuration, artifacts, or harness changed")
    else:
        out.mkdir(parents=True, exist_ok=True)
        write_json(manifest_path, {**identity, "fingerprint": fingerprint, "inventory": inventory(config),
                                  "created_at": time.time(), "host": snapshot()})
    (out / "state").mkdir(exist_ok=True)
    (out / "attempts").mkdir(exist_ok=True)
    return fingerprint


@contextlib.contextmanager
def exclusive_port(port):
    directory = Path.home() / ".cache" / "thorbench"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / f"port-{port}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another thorbench run owns port {port}") from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def matches(case_id, select):
    if isinstance(select, str):
        return fnmatch.fnmatchcase(case_id, select)
    return case_id in select


def schedule(config, suite, select, cases=None):
    pool = experiments(config) if cases is None else cases
    selected = [c for c in pool if matches(c["id"], select)]
    if not selected:
        raise ValueError(f"no experiment matches {select!r}")
    # Interleave repetitions to avoid confounding one configuration with drift.
    jobs = []
    for repeat in range(config["benchmark"]["repeats"]):
        order = sorted(selected, key=lambda c: c["id"])
        random.Random(config["benchmark"]["seed"] + repeat).shuffle(order)
        jobs += [(case, shape, repeat) for case in order for shape in workloads(suite)]
    return jobs


def no_activity():
    return (False, 0)


def measurement_seed(benchmark, repeat):
    """Keep a fixed prompt set across restarts when explicitly requested."""
    return benchmark["seed"] if benchmark.get("fixed_seed", False) else benchmark["seed"] + repeat


def run(config, out, suite="screen", select="*", port=18080, resume=False,
        retry_failed=False, activity=no_activity, cases=None):
    """activity() -> (busy, generation) of background downloads, for overlap flags.
    cases: explicit case list instead of matrix.experiments(config) (campaign stages)."""
    if not 1024 <= port <= 65535:
        raise ValueError("port must be in 1024..65535")
    out = Path(out)
    jobs = schedule(config, suite, select, cases)
    with exclusive_port(port):
        prepare(config, out, suite, select, resume, cases)
        return run_jobs(config, out, jobs, port, retry_failed, activity)


def settle_memory(config):
    """Give the driver free pages: evict our model files, then drop caches."""
    from .engines import checkpoint_files
    files = []
    for details in config["models"].values():
        for path in details["artifacts"].values():
            try:
                files += artifact_files(path) if Path(path).is_file() else checkpoint_files(path)
            except ValueError:
                pass
    evict_files(files)
    if config["limits"].get("drop_caches"):
        drop_caches()


def reusable_memory(config):
    """Memory a new server can use (MemAvailable + reusable nvmap pool)."""
    return effective_available(config["limits"].get("idle_unaccounted_bytes"))


# Connection-level drops (no server crash) seen on this Thor; the attempt is rerun
# on a fresh server instead of becoming a permanent failure.
# Any failed attempt is retried after memory is recovered; a key gets at most
# MAX_ATTEMPTS in total (also counting earlier runs of the same output), then the
# failure is final and the run moves on. "invalid" (wrong token counts) and
# "skipped" (gate) are not failures of the server and follow their own rules.
MAX_ATTEMPTS = 3


def attempts_so_far(out, key):
    """Failed attempts only: an interrupted run (Ctrl-C, stop, restart) is not a failure."""
    count = 0
    for result in (out / "attempts").glob(f"*-{key}/result.json"):
        try:
            count += json.loads(result.read_text()).get("status") == "failed"
        except (OSError, ValueError):
            pass
    return count


def needs_run(out, key, retry_failed):
    state = out / "state" / f"{key}.json"
    if not state.exists():
        return True
    status = json.loads(state.read_text())["status"]
    if status == "skipped":  # Missing download, memory dip, docker hiccup: never final.
        return True
    if status == "failed":
        return retry_failed or attempts_so_far(out, key) < MAX_ATTEMPTS
    return retry_failed and status != "ok"


def run_jobs(config, out, jobs, port, retry_failed, activity):
    started, attempted = time.monotonic(), 0
    limits = config["limits"]
    for case, shape, repeat in jobs:
        key = f"{case['id']}--{shape['id']}--r{repeat + 1}"
        if not needs_run(out, key, retry_failed):
            continue
        while True:
            if attempted >= limits["max_runs"] or time.monotonic() - started >= limits["max_hours"] * 3600:
                print("Budget reached; rerun the same command to continue", flush=True)
                return load_states(out)
            tries = attempts_so_far(out, key)
            print(f"[{attempted + 1}] {key}" + (f" (attempt {tries + 1}/{MAX_ATTEMPTS})" if tries else ""),
                  flush=True)
            complete = one_attempt(config, out, case, shape, repeat, key, port, activity)
            attempted += 1
            if complete["status"] != "failed" or attempts_so_far(out, key) >= MAX_ATTEMPTS:
                break
            print("  failed: recovering memory before retry", flush=True)
            recover_memory()
    return load_states(out)


def load_states(out):
    return [json.loads(p.read_text()) for p in sorted((out / "state").glob("*.json"))]


def one_attempt(config, out, case, shape, repeat, key, port, activity):
    limits = config["limits"]
    state = out / "state" / f"{key}.json"
    directory = out / "attempts" / f"{time.time_ns()}-{key}"
    directory.mkdir()
    base = {"key": key, "case": case, "workload": shape, "repeat": repeat + 1,
            "directory": str(directory.resolve()), "started_at": time.time()}
    write_json(directory / "started.json", base)
    if not gpu_healthy():
        raise GpuError("nvidia-smi sees no GPU; reboot needed. Rerun the same command afterwards.")
    settle_memory(config)
    before_memory, before_activity = reusable_memory(config), activity()
    try:
        result = attempt(config, case, shape, port, directory, repeat)
    except (KeyboardInterrupt, SystemExit):
        write_json(directory / "result.json", {**base, "status": "interrupted"})
        raise
    except Exception as exc:
        result = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    after_activity = activity()
    complete = {**base, **result, "finished_at": time.time(),
                "concurrent_download": bool(before_activity[0] or after_activity[0]
                                            or before_activity[1] != after_activity[1])}
    # Persist the measurement before the release check so a ReleaseError
    # cannot discard it.
    write_json(directory / "result.json", complete)
    write_json(state, complete)
    # Always: even a skipped attempt may have run a `--help` container.
    # Raises ReleaseError (not caught here): stop rather than stack servers.
    ran_server = result["status"] != "skipped"
    if ran_server:
        settle_memory(config)
    complete = {**complete, "release": ensure_released(
        before_memory if ran_server else 0, limits["release_tolerance_gib"] * GIB,
        limits["release_timeout_s"], measure=lambda: reusable_memory(config),
        held=driver_held_bytes, settle_s=limits.get("release_settle_s", 0))}
    write_json(directory / "result.json", complete)
    write_json(state, complete)
    print(f"  {complete['status']}: {complete.get('reason', complete.get('summary', {}))}", flush=True)
    if ran_server:
        time.sleep(limits["cooldown_s"])
    return complete


def with_load_mode(command, config, case):
    """Per-model load mode for fully GPU-resident cases.

    GLM IQ1_S (86 GiB, all on GPU) with mmap dropped MemAvailable from 116 to
    1.1 GiB while loading: file pages stayed pinned next to the CUDA copy.
    DirectIO ("dio") reads straight into the buffer without the page cache.
    Cases that rely on mmap (CPU experts, lazy PLE, explicit no-mmap) are untouched.
    """
    mode = config["models"][case["model"]].get("load_mode")
    if not mode or case["load"] != "mmap" or case["lazy"] != "off" or case["moe"] != "gpu":
        return command
    index = command.index("--load-mode")
    return command[:index + 1] + [mode] + command[index + 2:]


MEMORY_RECHECKS, MEMORY_RECHECK_S = 12, 5


def check_preflight(config, case):
    """matrix.preflight, but a case may declare resident_gib: the memory it really
    keeps resident (e.g. NVFP4 with PLE read lazily from disk) instead of file size."""
    available = reusable_memory(config)
    if "resident_gib" not in case:
        return preflight(config, case, available)
    reason = preflight(config, case, 2**62)  # Files and executable only.
    if reason:
        return reason
    needed = (case["resident_gib"] + config["limits"]["reserve_gib"]) * GIB
    if needed > available:
        return (f"memory gate: resident+reserve={needed / GIB:.1f} GiB > "
                f"available={available / GIB:.1f} GiB")
    return None


def engine_attempt(config, case, shape, port, directory, repeat):
    """vLLM / SGLang run (engines.py): same start -> measure -> stop -> release protocol."""
    from . import engines
    spec = config["engines"][case["engine"]]
    path = config["models"][case["model"]]["artifacts"][case["artifact"]]
    reserve = config["limits"]["reserve_gib"]
    check = spec.get("tokenizer", path) if spec["kind"] == "shell" else path
    gate = (lambda: engines.memory_only(case, reusable_memory(config), reserve)) if spec["kind"] == "shell" \
        else (lambda: engines.preflight(case, path, reusable_memory(config), reserve))
    reason = None if Path(check).exists() else f"missing artifact: {check}"
    reason = reason or gate()
    for _ in range(MEMORY_RECHECKS):
        if not (reason or "").startswith("memory gate"):
            break
        time.sleep(MEMORY_RECHECK_S)
        reason = gate()
    if reason:
        return {"status": "skipped", "reason": reason}
    total = parse_total_memory()
    fraction = engines.memory_fraction(reusable_memory(config), total)
    context = shape["input_tokens"] + shape["output_tokens"] + 256
    cache = spec.get("cache") or Path(config["engine_cache"]) / case["engine"]  # Shell runtimes reuse their ladder's cache.
    command = engines.command(spec, case, path, port, context, shape["concurrency"], fraction,
                              config["engine_store"], cache)
    write_json(directory / "launch.json", {"argv": command, "env_overrides": {},
                                           "engine_image": spec["image"], "gpu_memory_fraction": fraction})
    bench, limits = config["benchmark"], config["limits"]
    source = Path(bench["prompt_file"]).read_text() if bench.get("prompt_file") else None
    return execute(config, case, shape, port, directory, repeat, command, {},
                   measure=lambda url: engines.measure_workload(
                       url, case["model"], spec.get("tokenizer", path), shape, bench["warmups"],
                       bench["requests_per_slot"], limits["request_timeout_s"], measurement_seed(bench, repeat), source,
                       api=spec.get("api", "completions"),
                       fresh_connections=case.get("client_fresh", bench.get("fresh_connections", False))),
                   smoke=lambda url: engines.smoke(url, case["model"], spec.get("tokenizer", path),
                                                   limits["request_timeout_s"], api=spec.get("api", "completions")))


def parse_total_memory():
    text = Path("/proc/meminfo").read_text()
    return next(int(line.split()[1]) * 1024 for line in text.splitlines() if line.startswith("MemTotal:"))


def attempt(config, case, shape, port, directory, repeat):
    if case.get("engine"):
        return engine_attempt(config, case, shape, port, directory, repeat)
    reason = check_preflight(config, case)
    for _ in range(MEMORY_RECHECKS):  # Ride out a transient MemAvailable dip.
        if not (reason or "").startswith("memory gate"):
            break
        time.sleep(MEMORY_RECHECK_S)
        reason = check_preflight(config, case)
    if reason:
        return {"status": "skipped", "reason": reason}
    context = shape["input_tokens"] + shape["output_tokens"] + 256
    command = with_load_mode(command_for(config, case, port, context, shape["concurrency"]),
                             config, case) + list(case.get("server_args", []))
    runtime = config["runtimes"]["llama"]["command"]
    help_result = capture(runtime + ["--help"], timeout=60)
    write_json(directory / "runtime-help.json", help_result)
    if help_result.get("returncode") != 0:
        if not gpu_healthy():
            raise GpuError(f"GPU lost while probing the runtime: {help_result}")
        return {"status": "failed", "reason": f"runtime --help failed: {str(help_result)[-300:]}"}
    missing = capability_check(command[len(runtime):], help_result.get("output", ""))
    if missing:
        return {"status": "skipped", "reason": f"runtime flags unsupported: {missing}"}
    env = {"HF_HUB_OFFLINE": "1"}
    write_json(directory / "launch.json", {"argv": command, "env_overrides": env})
    return execute(config, case, shape, port, directory, repeat, command, env)


def execute(config, case, shape, port, directory, repeat, command, env, measure=None, smoke=None):
    limits, bench = config["limits"], config["benchmark"]
    write_json(directory / "host-before.json", snapshot())
    start = time.perf_counter()
    try:
        with Server(command, env, port, directory, limits["startup_timeout_s"],
                    limits["stop_timeout_s"], limits["min_available_gib"] * GIB) as server:
            startup = time.perf_counter() - start
            where = placement((directory / "server.log").read_text(errors="replace"))
            smoked = asyncio.run(smoke(server.url) if smoke else
                                 protocol_smoke(server.url, limits["request_timeout_s"]))
            write_json(directory / "smoke.json", smoked)
            source = Path(bench["prompt_file"]).read_text() if bench.get("prompt_file") else None
            transport = client_limits(bench, case)
            timeout = case.get("client_timeout_s", limits["request_timeout_s"])
            measured = asyncio.run(measure(server.url) if measure else (
                transport_measure(transport, server.url, shape, bench["warmups"], bench["requests_per_slot"],
                                  timeout, measurement_seed(bench, repeat), source) if transport else
                measure_workload(server.url, shape, bench["warmups"], bench["requests_per_slot"],
                                 timeout, measurement_seed(bench, repeat), source)))
            if server.memory_abort or server.proc.poll() is not None:
                raise RuntimeError("server exited or available-memory guard triggered")
        return {"status": "ok" if measured["summary"]["valid"] else "invalid",
                "startup_s": startup, "placement": where, **measured}
    except Exception as exc:
        return {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    finally:
        write_json(directory / "host-after.json", snapshot())


def client_limits(bench, case):
    """httpx connection-pool settings for this run, or None for httpx defaults.
    fresh: a new connection per request; keepalive_expiry_s: how long an idle pooled
    connection may be reused (httpx default 5 s)."""
    import httpx
    if case.get("client_fresh", bench.get("fresh_connections")):
        return httpx.Limits(max_keepalive_connections=0)
    expiry = case.get("client_keepalive_s")
    return httpx.Limits(keepalive_expiry=expiry) if expiry else None


async def transport_measure(limits, url, workload, warmups, requests_per_slot, timeout, seed, source_text=None):
    """client.measure_workload with a different connection pool. llama-server dropped
    reused keep-alive connections right after ~75 s CPU-MoE requests (GLM moe-cpu 3/3);
    the diagnosis stage varies this transport. Recorded as factors."""
    from . import client as client_module
    original = client_module.httpx.AsyncClient

    def pooled(*args, **kwargs):
        return original(*args, limits=limits, **kwargs)
    client_module.httpx.AsyncClient = pooled
    try:
        return await client_module.measure_workload(url, workload, warmups, requests_per_slot, timeout, seed,
                                                    source_text)
    finally:
        client_module.httpx.AsyncClient = original


async def fresh_measure(url, workload, warmups, requests_per_slot, timeout, seed, source_text=None):
    import httpx
    return await transport_measure(httpx.Limits(max_keepalive_connections=0), url, workload, warmups,
                                   requests_per_slot, timeout, seed, source_text)


async def protocol_smoke(url, timeout):
    import httpx
    async with httpx.AsyncClient(base_url=url, timeout=timeout, trust_env=False) as client:
        return await generate(client, "Question: What is 2+2?\nAnswer:", 16, timeout,
                              ignore_eos=False)
