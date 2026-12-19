import math
import statistics


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def summarize(rows, wall_s, expected_tokens):
    valid = bool(rows) and all(r["output_tokens"] == expected_tokens for r in rows)
    server = [r["server_decode_tps"] for r in rows if r["server_decode_tps"] is not None]
    prefill = [r["server_prefill_tps"] for r in rows if r.get("server_prefill_tps") is not None]
    return {
        "valid": valid, "requests": len(rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "aggregate_tps": sum(r["output_tokens"] for r in rows) / wall_s,
        "e2e_tps_median": statistics.median(r["output_tokens"] / r["elapsed_s"] for r in rows),
        "e2e_tps_min": min(r["output_tokens"] / r["elapsed_s"] for r in rows),
        "server_decode_tps_median": statistics.median(server) if len(server) == len(rows) else None,
        "server_prefill_tps_median": statistics.median(prefill) if len(prefill) == len(rows) else None,
        "ttft_p50_s": percentile([r["ttft_s"] for r in rows], .5),
        "ttft_p95_s": percentile([r["ttft_s"] for r in rows], .95),
        "latency_p95_s": percentile([r["elapsed_s"] for r in rows], .95),
        "chunk_gap_p95_s": percentile([v for r in rows for v in r["chunk_gaps_s"]], .95),
    }


def qualify(results, metric, threshold):
    key = {"e2e": "e2e_tps_median", "server_decode": "server_decode_tps_median"}[metric]
    return len(results) >= 3 and all(
        r["valid"] and r["concurrency"] == 1 and r.get(key) is not None
        and math.isfinite(r[key]) and r[key] >= threshold for r in results)
