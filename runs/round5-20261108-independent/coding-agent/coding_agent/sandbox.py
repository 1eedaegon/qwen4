"""Only this module can execute generated code, exclusively in bounded Docker."""
import asyncio
import json
import os
from pathlib import Path
import re
import time
import uuid

MAX_OUTPUT = 32_768
MARKER = "THORBENCH_TEST_RESULT="
IMAGE_PATTERN = r"(?:[A-Za-z0-9][A-Za-z0-9._:/-]*@)?sha256:[a-f0-9]{64}"


class CleanupError(RuntimeError):
    """An owned container's release is unconfirmed; stop the whole evaluation."""

    def __init__(self, message, evidence=None):
        super().__init__(message)
        self.evidence = evidence


def validate_image(image):
    if not isinstance(image, str) or not re.fullmatch(IMAGE_PATTERN, image):
        raise ValueError("sandbox image must be a pinned sha256 image ID or registry digest")


def docker_argv(image, name, root):
    validate_image(image)
    if not re.fullmatch(r"thorbench-coding-[a-f0-9]{32}", name):
        raise ValueError("invalid owned sandbox name")
    if Path(root).is_symlink():
        raise ValueError("task mount cannot be a symlink")
    path = str(Path(root).resolve(strict=True))
    if any(c in path for c in (",", "\n")):
        raise ValueError("invalid task bind mount")
    return ["docker", "run", "--rm", "-i", "--pull=never", "--log-driver=none", "--name", name,
            "--label", "thorbench.coding=" + name.removeprefix("thorbench-coding-"),
            "--runtime=runc", "--network=none", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--read-only", "--user=65534:65534", "--cpus=1", "--memory=256m", "--memory-swap=256m",
            "--pids-limit=64", "--ulimit=nofile=128:128", "--ulimit=fsize=1048576:1048576",
            "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m", "--workdir=/workspace",
            "--env", "NVIDIA_VISIBLE_DEVICES=void", "--env", "PYTHONDONTWRITEBYTECODE=1",
            "--mount", f"type=bind,src={path},dst=/workspace,readonly", "--entrypoint=python3",
            image, "-I", "-S", "-B", "-"]


async def _drain(stream):
    kept, total = b"", 0
    while block := await stream.read(8192):
        total += len(block)
        kept = kept + block[:max(0, MAX_OUTPUT - len(kept))]
    return kept.decode(errors="replace"), total > MAX_OUTPUT


async def process(argv, text="", timeout=20):
    start = time.perf_counter()
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "DOCKER_HOST", "XDG_RUNTIME_DIR")}
    proc = await asyncio.create_subprocess_exec(*argv, stdin=asyncio.subprocess.PIPE,
                 stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=env)
    readers = [asyncio.create_task(_drain(proc.stdout)), asyncio.create_task(_drain(proc.stderr))]
    timed_out = False
    try:
        proc.stdin.write(text.encode()); await proc.stdin.drain(); proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), timeout)
        except asyncio.TimeoutError:
            timed_out = True
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        captured = await asyncio.gather(*readers)
    return {"returncode": proc.returncode, "stdout": captured[0][0], "stderr": captured[1][0],
            "output_truncated": any(x[1] for x in captured), "timed_out": timed_out,
            "elapsed_s": time.perf_counter() - start}


async def _cleanup_process(argv):
    try:
        return await process(argv, timeout=10)
    except Exception as exc:
        raise CleanupError(f"cleanup command failed: {type(exc).__name__}: {exc}", {"argv": argv}) from exc


async def cleanup(name):
    checked = await _cleanup_process(["docker", "inspect", "--format", '{{index .Config.Labels "thorbench.coding"}}', name])
    if checked["returncode"]:
        pattern = r"(?:error(?: response from daemon)?:\s*)?no such (?:object|container):\s*" + re.escape(name)
        if re.fullmatch(pattern, checked["stderr"].strip(), re.IGNORECASE):
            return checked
        raise CleanupError("sandbox cleanup inspect failed: " + checked["stderr"][:500])
    if checked["stdout"].strip() != name.removeprefix("thorbench-coding-"):
        raise CleanupError("sandbox ownership label mismatch")
    removed = await _cleanup_process(["docker", "rm", "--force", name])
    if removed["returncode"] or removed.get("timed_out"):
        raise CleanupError("sandbox cleanup failed: " + removed["stderr"][:500])
    return removed


def test_program(tests):
    return ("import sys, json, unittest\nsys.path.insert(0, '/workspace')\n"
            "try:\n"
            f"    exec(compile({tests!r}, '<fixed-tests>', 'exec'))\n"
            "    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)\n"
            "    result = unittest.TextTestRunner(verbosity=2).run(suite)\n"
            "    report = {'passed': result.wasSuccessful(), 'tests_run': result.testsRun}\n"
            "except Exception as exc:\n"
            "    report = {'passed': False, 'tests_run': 0, 'load_error': type(exc).__name__ + ': ' + str(exc)[:1000]}\n"
            f"print({MARKER!r} + json.dumps(report), flush=True)\n"
            "sys.exit(0 if report['passed'] else 1)\n")


def parse_report(result, expected):
    lines = [line[len(MARKER):] for line in result["stdout"].splitlines() if line.startswith(MARKER)]
    try:
        report = json.loads(lines[0]) if len(lines) == 1 else {}
        count_valid = report.get("tests_run") == expected or (report.get("tests_run") == 0
                      and report.get("passed") is False and isinstance(report.get("load_error"), str)
                      and bool(report["load_error"]))
        valid = (type(report.get("passed")) is bool and type(report.get("tests_run")) is int
                 and count_valid and not result.get("timed_out")
                 and not result.get("output_truncated")
                 and result["returncode"] == (0 if report["passed"] else 1))
    except (ValueError, TypeError, AttributeError):
        report, valid = {}, False
    return {**result, "execution_complete": valid, "passed": valid and report.get("passed", False),
            "tests_run": report.get("tests_run"), "load_error": report.get("load_error")}


class DockerSandbox:
    def __init__(self, image):
        validate_image(image)
        self.image = image

    async def run(self, root, tests, expected):
        name = "thorbench-coding-" + uuid.uuid4().hex
        argv = docker_argv(self.image, name, root)
        result = None
        try:
            result = await process(argv, test_program(tests), timeout=20)
        finally:
            cleanup_task = asyncio.create_task(cleanup(name))
            try:
                released = await asyncio.shield(cleanup_task)
            except asyncio.CancelledError:
                await cleanup_task
                raise
            except CleanupError as exc:
                raise CleanupError(str(exc), {"argv": argv, "process": result, "cleanup": exc.evidence}) from exc
        return {**parse_report(result, expected), "argv": argv, "cleanup": released}
