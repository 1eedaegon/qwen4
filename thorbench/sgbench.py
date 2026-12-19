"""Preserve the public sgbench C1 request protocol and retain every response.

This is a Python HTTP wrapper, not byte-for-byte shell timing reproduction.
Prompt arrays are parsed as data; the supplied shell file is never executed.
"""
import asyncio
import hashlib
import json
import math
import re
import shlex
import time
from pathlib import Path

import httpx

CATEGORIES = (("qa", "Q&A", 256), ("code", "Code", 512), ("json", "JSON", 1024),
              ("math", "Math", 64), ("longcode", "LongCode", 2048))


def read_prompts(script):
    return parse_prompts(Path(script).read_text())


def parse_prompts(text):
    return [{'category': pool['category'], 'prompt': pool['prompts'][0],
             'max_tokens': pool['max_tokens']} for pool in parse_pools(text)]


def parse_pools(text):
    prompts = []
    for name, category, cap in CATEGORIES:
        pattern = rf"^{name}_prompts=\(\s*\n(.*?)^\s*\)\s*$"
        matches = re.findall(pattern, text, flags=re.MULTILINE | re.DOTALL)
        if len(matches) != 1:
            raise ValueError(f"expected one {name}_prompts array")
        values = shlex.split(matches[0], comments=True, posix=True)
        if not values or not values[0].strip():
            raise ValueError(f"empty {name}_prompts array")
        prompts = prompts + [{"category": category, "prompts": values, "max_tokens": cap}]
    return prompts


def endpoint(url):
    base = httpx.URL(url)
    if base.scheme not in ("http", "https") or not base.host or base.query or base.fragment:
        raise ValueError("HTTP base URL without query or fragment is required")
    path = base.path.rstrip("/")
    path += "/chat/completions" if path.endswith("/v1") else "/v1/chat/completions"
    return str(base.copy_with(path=path))


def response_fields(data):
    if not isinstance(data, dict):
        raise ValueError("response must be a JSON object")
    choices, usage = data.get("choices"), data.get("usage")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("expected one completion choice")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ValueError("missing assistant message")
    content = message.get("content")
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if not any(isinstance(value, str) and value.strip() for value in (content, reasoning)):
        raise ValueError("empty content and reasoning")
    if choice.get("finish_reason") not in ("stop", "length"):
        raise ValueError("missing or unsuccessful finish_reason")
    if not isinstance(usage, dict) or not all(type(usage.get(key)) is int and usage[key] > 0
                                            for key in ("prompt_tokens", "completion_tokens")):
        raise ValueError("missing or invalid authoritative token usage")
    return {"content": content, "reasoning": reasoning, "finish_reason": choice["finish_reason"],
            "usage": usage}


def raw_fields(data):
    if not isinstance(data, dict):
        return {}
    choices = data.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    message = choice.get("message")
    message = message if isinstance(message, dict) else {}
    return {"content": message.get("content"), "reasoning": message.get("reasoning_content") or message.get("reasoning"),
            "finish_reason": choice.get("finish_reason"), "usage": data.get("usage")}


def finite_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite JSON number")
    return number


async def request(client, url, payload, timeout):
    record = {"request_payload": payload, "http_status": None, "response_text": None,
              "response_json": None, "content": None, "reasoning": None, "usage": None,
              "finish_reason": None, "valid": False, "error": None, "e2e_tps": None}
    started = time.perf_counter()
    try:
        async with asyncio.timeout(timeout):
            response = await client.post(url, json=payload)
        elapsed = time.perf_counter() - started
        record = {**record, "elapsed_s": elapsed, "http_status": response.status_code,
                  "response_text": response.text}
        data = json.loads(response.content, parse_float=finite_number, parse_constant=finite_number)
        record = {**record, "response_json": data, **raw_fields(data)}
        response.raise_for_status()
        fields = response_fields(data)
        if fields["usage"]["completion_tokens"] > payload["max_tokens"]:
            raise ValueError("completion token usage exceeds requested cap")
        return {**record, **fields, "valid": True,
                "e2e_tps": fields["usage"]["completion_tokens"] / elapsed}
    except (httpx.HTTPError, TimeoutError, ValueError) as exc:
        return {**record, "elapsed_s": record.get("elapsed_s", time.perf_counter() - started),
                "error": f"{type(exc).__name__}: {exc}"}


def summary(rows, expected):
    valid = len(rows) == expected and all(row["valid"] for row in rows)
    elapsed = sum(row["elapsed_s"] for row in rows)
    completion = sum(row["usage"]["completion_tokens"] for row in rows) if valid else None
    return {"valid": valid, "expected_requests": expected,
            "valid_requests": sum(row["valid"] for row in rows),
            "completion_tokens": completion, "elapsed_s": elapsed,
            "aggregate_tps": completion / elapsed if valid else None}


def result_document(target, model, script, source, repeats, timeout, rows, thinking=None):
    mode = "on" if thinking else "off"
    suffix = "" if thinking is None else f"-thinking-{mode}"
    policy = "upstream-default" if thinking is None else f"explicit-{mode}"
    return {"benchmark": "sgbench-c1-python" + suffix, "endpoint": target, "model": model,
            "source": {"path": str(Path(script).resolve()), "sha256": hashlib.sha256(source).hexdigest()},
            "metadata": {"concurrency": 1, "repeats": repeats, "timeout_s": timeout,
                         "thinking": thinking, "thinking_policy": policy,
                         "fresh_connections": True, "warmups": 0, "semantic_quality_checked": False,
                         "timing_difference": "Python HTTP wall time at full precision; upstream shell "
                                              "uses curl process wall time truncated to two decimal places.",
                         "aggregation": "sum completion tokens / sum request elapsed seconds; "
                                        "undefined if any request fails validation"},
            "requests": rows, "summary": summary(rows, len(CATEGORIES) * repeats)}


async def benchmark(url, model, script, *, repeats=2, timeout=600, transport=None, on_result=None,
                    thinking=None):
    """Sequential five-category C1 test; return JSON-serializable raw evidence.

    The default preserves upstream's four-field request body. Optional thinking
    adds only chat_template_kwargs.enable_thinking, with a distinct result name.
    Errors are retained and invalidate the aggregate; no retries.
    Optional synchronous on_result receives a complete snapshot after each
    request; callback errors propagate so callers can preserve partial evidence.
    """
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    if thinking is not None and type(thinking) is not bool:
        raise ValueError("thinking must be None or a boolean")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be nonempty")
    target = endpoint(url)
    source = Path(script).read_bytes()
    prompts = parse_prompts(source.decode("utf-8"))
    rows = []
    async with httpx.AsyncClient(timeout=timeout, transport=transport, trust_env=False,
                                 limits=httpx.Limits(max_keepalive_connections=0)) as client:
        for repeat in range(1, repeats + 1):
            for prompt in prompts:
                payload = {"model": model, "messages": [{"role": "user", "content": prompt["prompt"]}],
                           "max_tokens": prompt["max_tokens"], "temperature": 0.0}
                if thinking is not None:
                    payload = {**payload, "chat_template_kwargs": {"enable_thinking": thinking}}
                result = await request(client, target, payload, timeout)
                rows = rows + [{"repeat": repeat, **prompt, **result}]
                if on_result is not None:
                    on_result(result_document(target, model, script, source, repeats, timeout, rows, thinking))
    return result_document(target, model, script, source, repeats, timeout, rows, thinking)
