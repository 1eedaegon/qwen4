"""Benchmark defaults. The one-shot pipeline fills in models and runtime command."""

GIB = 2**30

# Two-level memory policy (bytes are checkpoint file sizes, not resident sizes):
# - SELECTION_RESERVE_GIB decides once, at plan time, what is worth downloading.
# - ATTEMPT_RESERVE_GIB re-checks before every server start. It is smaller so
#   normal MemAvailable fluctuation cannot flip an already-selected model to skip.
# - MIN_AVAILABLE_GIB is the live guard that stops a running server.
SELECTION_RESERVE_GIB = 8
ATTEMPT_RESERVE_GIB = 6
MIN_AVAILABLE_GIB = 4


def base_config():
    return {
        "runtimes": {"llama": {"command": ["llama-server"]}},
        "models": {},
        "limits": {"startup_timeout_s": 1800, "request_timeout_s": 600,
                   "stop_timeout_s": 45, "cooldown_s": 5,
                   "reserve_gib": ATTEMPT_RESERVE_GIB,
                   "min_available_gib": MIN_AVAILABLE_GIB,
                   # After a server stops, memory must come back to within this of
                   # the pre-start value before the next server may start.
                   "release_tolerance_gib": 3, "release_timeout_s": 600,
                   # Driver-held memory must stop falling for this long before the
                   # next server starts (runtime.ensure_released).
                   "release_settle_s": 20,
                   # Unaccounted memory before any large model ran (see
                   # runtime.effective_available); set by the one-shot pipeline.
                   "idle_unaccounted_bytes": None,
                   # sudo drop_caches before/after every server (see runtime.MemoryPolicy).
                   "drop_caches": True,
                   "max_runs": 10000, "max_hours": 168},
        "benchmark": {"repeats": 3, "warmups": 2, "requests_per_slot": 3,
                      "target_tps": 40, "target_metric": "e2e", "seed": 20261104,
                      "prompt_file": None},
    }
