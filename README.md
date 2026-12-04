# cache-bench

Measures which request changes break prompt-cache prefix matching, and audits production logs offline using metadata only.

## 1. Per-Section Trace Audit (`audit_trace.py` — Zero-Egress)

Run `audit_trace.py` locally on your OpenAI or Anthropic JSONL request logs to pinpoint whether prefix caching is breaking in your system prompt, tool definitions, or message history. It uses only the Python standard library, makes **zero network calls**, and never records prompt text, completions, API keys, or PII.

```bash
python audit_trace.py your_logs.jsonl -o cache_audit.csv
```

**Exports (`cache_audit.csv`):**
- Token counts (`prompt_tokens`, `cached_tokens`, `cache_write_tokens`) and `model`
- Per-run salted 16-char HMAC-SHA256 hashes: `system_hash`, `tools_hash`, and `messages_prefix_hash`

## 2. Aggregate Log Receipt (`extract_metadata.py` — Offline & Metadata-Only)

Run `extract_metadata.py` inside your own network to summarize aggregate cache hit rates and prefix drift across logs with zero network calls.

```bash
python extract_metadata.py logs.jsonl -o metadata.csv
```

### Example Cache Receipt Output
```text
========================================================
  TOKENVAULT AI — OFFLINE CACHE RECEIPT (METADATA-ONLY)
========================================================
  Calls Analyzed : 1,240 (18,450,000 input tokens)
  Cache Hit Rate : 14.2%  (Target: 85.0%+)
  Top Leak Cause : Prefix drift (412 unique prefixes across 1240 calls)
  Est. Leakage   : ~\$1,175.00 / month (at \$3/M base)
--------------------------------------------------------
  Exported: metadata.csv (0 prompts, 0 keys, 0 network calls)
  Next: Send metadata.csv for a 48h fix brief
========================================================
```

### Verify Before/After Fixes
```bash
python extract_metadata.py --before old_logs.jsonl --after new_logs.jsonl
```

## 3. Synthetic Prefix Benchmark

```bash
pip install anthropic openai
python cache_bench.py --provider dry --n 4   # no API calls
```

**What it tests:** `seq_stable`, `par_cold`, `par_warm`, `ts_top`, `ts_user`, `tools_reordered`, `keys_shuffled`, `ttl_gap`

### Dry-mode result (4 calls each)
- **ts_top:** 4 prefixes
- **tools_reordered:** 4 prefixes
- **keys_shuffled:** 4 prefixes
- **ts_user:** 1 prefix
- **seq_stable / par_cold / par_warm:** 1 prefix

**Note:** Dry mode hashes the request prefix only. It makes no API calls and reports no hit rates. Live mode reads provider usage fields.

## Limits
Synthetic requests, not your production traffic. Verify provider cache rules in their current docs.
