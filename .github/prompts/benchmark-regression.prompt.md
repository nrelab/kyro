---
mode: agent
---

Design and run a reproducible Kyro serving benchmark for <feature/change>.

Record exact commit, CPU, GPU, driver/runtime, model revision, weight format, KV dtype, tokenizer/template, prompt and output distributions, concurrency, warm/cold cache state, and test duration.

Report at minimum:
- TTFT p50/p95/p99
- Inter-token latency p50/p95/p99
- Output tokens/sec and aggregate tokens/sec
- Queue wait and request throughput
- Prefix-cache hit ratio by tokens reused, evictions, and KV occupancy
- Peak GPU/host memory
- Error, timeout, cancellation, and admission-rejection rates
- Output quality / correctness delta for precision or decoding changes

Compare baseline and candidate with repeated runs. Explain variance. Do not claim a speedup unless it exceeds noise and no correctness/quality gate regresses. Do not fabricate a benchmark if execution hardware is unavailable; provide the harness and label results pending.
