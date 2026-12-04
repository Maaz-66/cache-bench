#!/usr/bin/env python3
import argparse
import csv
import hashlib
import hmac
import json
import secrets
import sys
from pathlib import Path


def keyed_hash(secret_key: bytes, obj) -> str:
    if obj is None or obj == "" or obj == [] or obj == {}:
        return "empty"
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hmac.new(secret_key, canonical.encode("utf-8"), hashlib.sha256).hexdigest()[:16]


def extract_sections(record: dict):
    req = record.get("request", record)
    system = req.get("system") or req.get("systemInstruction")
    tools = req.get("tools")
    messages = req.get("messages") or req.get("contents") or []

    if system is None and isinstance(messages, list):
        sys_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") in ("system", "developer")]
        non_sys = [m for m in messages if not (isinstance(m, dict) and m.get("role") in ("system", "developer"))]
        if sys_msgs:
            system = sys_msgs
            messages = non_sys

    return system, tools, messages


def extract_usage(record: dict):
    usage = record.get("usage") or record.get("usageMetadata") or {}
    prompt_tok = (
        usage.get("prompt_tokens")
        or usage.get("input_tokens")
        or usage.get("promptTokenCount")
        or 0
    )
    cached_tok = 0
    details = usage.get("prompt_tokens_details") or {}
    if isinstance(details, dict):
        cached_tok = details.get("cached_tokens", 0)
    if not cached_tok:
        cached_tok = (
            usage.get("cache_read_input_tokens")
            or usage.get("cachedContentTokenCount")
            or 0
        )
    cache_write_tok = usage.get("cache_creation_input_tokens") or 0
    return int(prompt_tok), int(cached_tok), int(cache_write_tok)


def process_logs(input_path: Path, output_path: Path):
    local_salt = secrets.token_bytes(32)
    rows = []

    with input_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            system, tools, messages = extract_sections(rec)
            prompt_tok, cached_tok, cache_write_tok = extract_usage(rec)

            rows.append({
                "call_index": idx,
                "session_id": keyed_hash(local_salt, rec.get("session_id", f"row_{idx}")),
                "model": rec.get("model", rec.get("request", {}).get("model", "unknown")),
                "system_hash": keyed_hash(local_salt, system),
                "tools_hash": keyed_hash(local_salt, tools),
                "messages_prefix_hash": keyed_hash(local_salt, messages[:-1] if isinstance(messages, list) and len(messages) > 1 else messages),
                "prompt_tokens": prompt_tok,
                "cached_tokens": cached_tok,
                "cache_write_tokens": cache_write_tok,
            })

    fieldnames = [
        "call_index",
        "session_id",
        "model",
        "system_hash",
        "tools_hash",
        "messages_prefix_hash",
        "prompt_tokens",
        "cached_tokens",
        "cache_write_tokens",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Done. Wrote {len(rows)} metadata rows to {output_path} (0 prompts, 0 keys, 0 network calls).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline zero-egress prompt-cache trace auditor")
    parser.add_argument("input_jsonl", type=Path, help="Path to local request/usage JSONL log")
    parser.add_argument("-o", "--output", type=Path, default=Path("cache_audit.csv"), help="Output CSV path")
    args = parser.parse_args()

    if not args.input_jsonl.exists():
        print(f"Error: File not found: {args.input_jsonl}", file=sys.stderr)
        sys.exit(1)

    process_logs(args.input_jsonl, args.output)
