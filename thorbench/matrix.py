"""llama.cpp experiment matrix: one option changed at a time from a baseline."""
import os
import re
import shutil
from pathlib import Path

from .config import GIB

VARIANTS = [
    ("baseline", {}),
    ("kv-q8", {"kv": "q8_0"}),
    ("kv-q4", {"kv": "q4_0"}),
    ("no-mmap", {"load": "none", "lazy": "off"}),
    ("flash-off", {"flash": "off"}),
    ("moe-cpu", {"moe": "cpu"}),
    ("moe-first8", {"moe": "first8"}),
    ("moe-cache", {"moe": "cache"}),
    ("ubatch128", {"ubatch": 128}),
    ("threads8", {"threads": 8}),
]
MTP_DRAFT_TOKENS = 3


def experiments(config):
    threads = os.cpu_count() or 8
    cases = []
    for model, details in config["models"].items():
        artifacts = details["artifacts"]
        artifact = details["baseline_artifact"]
        base = {"model": model, "artifact": artifact, "kv": "f16", "load": "mmap",
                "lazy": "off", "flash": "on", "moe": "gpu", "ubatch": 512,
                "threads": threads, "mtp": 0}
        cases += [{**base, **changes, "id": f"{model}-gguf-{name}"} for name, changes in VARIANTS]
        if "mtp" in artifacts:
            cases += [{**base, "mtp": MTP_DRAFT_TOKENS, "id": f"{model}-gguf-mtp{MTP_DRAFT_TOKENS}"}]
        if model == "qwen":
            cases += [{**base, "lazy": "on", "id": "qwen-gguf-ple-lazy"}]
        cases += [{**base, "artifact": quant, "id": f"{model}-gguf-{quant}"}
                  for quant in artifacts if quant not in (artifact, "mtp")]
    return cases


def workloads(suite):
    shapes = [(512, 256, 1)]
    if suite == "full":
        shapes += [(2048, 512, 1), (8192, 256, 1), (32768, 256, 1),
                   (512, 256, 4), (2048, 256, 4)]
    return [{"id": f"p{p}-o{o}-c{c}", "input_tokens": p, "output_tokens": o,
             "concurrency": c} for p, o, c in shapes]


def command_for(config, case, port, context, concurrency):
    prefix = config["runtimes"]["llama"]["command"]
    artifacts = config["models"][case["model"]]["artifacts"]
    spec = (["--spec-type", "draft-mtp", "--spec-draft-model", artifacts["mtp"],
             "--spec-draft-n-max", str(case["mtp"]), "--spec-draft-ngl", "999"]
            if case.get("mtp") else [])
    moe = {"gpu": [], "cpu": ["--cpu-moe"], "first8": ["--n-cpu-moe", "8"],
           "cache": ["--cpu-moe", "--moe-cache-mib", "4096"]}[case["moe"]]
    # --fit off: this llama.cpp revision otherwise rewrites unset placement options.
    return prefix + ["--model", artifacts[case["artifact"]], "--alias", case["model"],
        "--gpu-layers", "999", "--fit", "off", "--ctx-size", str(context * concurrency),
        "--parallel", str(concurrency), "--batch-size", "2048",
        "--ubatch-size", str(case["ubatch"]), "--threads", str(case["threads"]),
        "--flash-attn", case["flash"], "--cache-type-k", case["kv"],
        "--cache-type-v", case["kv"], "--load-mode", case["load"],
        "--lazy-mode", case["lazy"], "--no-context-shift", "--log-verbosity", "4",
        "--host", "127.0.0.1", "--port", str(port)] + moe + spec


GPU_LAYERS = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
FA_ON_CPU = "Flash Attention is assigned to device CPU"


def placement(log_text):
    """Where llama.cpp actually put the model; recorded, never used as a pass/fail."""
    match = GPU_LAYERS.search(log_text)
    return {"gpu_layers": f"{match[1]}/{match[2]}" if match else None,
            "fa_on_cpu": FA_ON_CPU in log_text}


def artifact_files(path):
    file = Path(path)
    if not file.is_file():
        raise ValueError(f"missing artifact: {path}")
    match = re.fullmatch(r"(.*)-\d{5}-of-(\d{5})\.gguf", file.name)
    files = ([file.with_name(f"{match[1]}-{i:05d}-of-{match[2]}.gguf")
              for i in range(1, int(match[2]) + 1)] if match else [file])
    if any(not p.is_file() for p in files):
        raise ValueError("missing model shard(s)")
    return files


def preflight(config, case, available_bytes):
    artifacts = config["models"][case["model"]]["artifacts"]
    try:
        files = artifact_files(artifacts[case["artifact"]])
        if case.get("mtp"):
            files = files + artifact_files(artifacts["mtp"])
    except (ValueError, KeyError) as exc:
        return str(exc)
    if shutil.which(config["runtimes"]["llama"]["command"][0]) is None:
        return f"missing executable: {config['runtimes']['llama']['command'][0]}"
    needed = sum(p.stat().st_size for p in files) + config["limits"]["reserve_gib"] * GIB
    if needed > available_bytes:
        return (f"memory gate: weights+reserve={needed / GIB:.1f} GiB > "
                f"available={available_bytes / GIB:.1f} GiB")
    return None
