"""Docker server launcher with explicit ownership and graceful cleanup."""
import argparse
import os
import signal
import subprocess
import sys
import uuid
from pathlib import Path


def clean_environment(environ):
    blocked = {"LD_LIBRARY_PATH", "LD_PRELOAD", "CUDA_HOME", "CUDA_PATH", "LIBRARY_PATH"}
    return {key: value for key, value in environ.items() if key not in blocked}


def docker_argv(image, name, store, args, entrypoint=None, env=(), cache=None, engine=False, service_scope=None):
    """env: extra KEY=VALUE pairs. cache: host dir mounted read-write at /root/.cache
    (engine compile/kernel caches); the model store itself is always read-only.
    engine: vLLM/SGLang need host IPC and a large /dev/shm; llama.cpp keeps the
    exact settings it was measured with (1g shm, private IPC)."""
    store = str(Path(store).resolve())
    if any(ch in store for ch in (",", "\n")):
        raise ValueError("container store path cannot contain comma or newline")
    command = ["docker", "run", "--rm", "--name", name, "--label", "thorbench.managed=true",
               "--runtime=nvidia", "--network=host", *(["--ipc=host", "--shm-size=16g"] if engine else ["--shm-size=1g"]),
               "--env", "NVIDIA_VISIBLE_DEVICES=all", "--env", "NVIDIA_DRIVER_CAPABILITIES=compute,utility",
               "--mount", f"type=bind,src={store},dst={store},readonly"]
    if service_scope is not None:
        if service_scope != 'thor-qwen':
            raise ValueError('unknown service scope')
        command += ['--label', 'thorbench.service=thor-qwen']
    for pair in env:
        if "=" not in pair or "\n" in pair:
            raise ValueError(f"bad env pair: {pair!r}")
        command += ["--env", pair]
    if cache:
        cache = str(Path(cache).resolve())
        if any(ch in cache for ch in (",", "\n")):
            raise ValueError("cache path cannot contain comma or newline")
        Path(cache).mkdir(parents=True, exist_ok=True)
        command += ["--mount", f"type=bind,src={cache},dst=/root/.cache"]
    return command + (["--entrypoint", entrypoint] if entrypoint else []) + [image] + args


def remove_owned(name):
    result = subprocess.run(["docker", "inspect", "--format", '{{index .Config.Labels "thorbench.managed"}}', name],
                            capture_output=True, text=True, timeout=10, env=clean_environment(os.environ))
    if result.returncode != 0:
        return  # --rm already removed it, or creation failed.
    if result.stdout.strip() != "true":
        raise RuntimeError(f"refusing to remove unowned container {name}")
    subprocess.run(["docker", "stop", "--time", "10", name], capture_output=True, timeout=15,
                   env=clean_environment(os.environ))
    removed = subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10,
                             env=clean_environment(os.environ))
    if removed.returncode and b"No such container" not in removed.stderr:
        raise RuntimeError(f"container cleanup failed: {removed.stderr.decode(errors='replace')}")


def launch(image, store, args, entrypoint=None, env=(), cache=None, engine=False):
    name = "thorbench-" + uuid.uuid4().hex
    proc = None
    try:
        proc = subprocess.Popen(docker_argv(image, name, store, args, entrypoint, env, cache, engine,
                                           os.environ.get('THORBENCH_SERVICE_SCOPE')),
                                env=clean_environment(os.environ), start_new_session=True)
        return proc.wait()
    finally:
        remove_owned(name)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--image", required=True)
    parser.add_argument("--store", required=True)
    parser.add_argument("--entrypoint")
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("--cache")
    parser.add_argument("--engine", action="store_true")
    args, remaining = parser.parse_known_args(argv)
    if remaining[:1] == ["--"]:
        remaining = remaining[1:]
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        return launch(args.image, args.store, remaining, args.entrypoint, args.env, args.cache, args.engine)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
