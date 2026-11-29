---
name: kyro-llm-serving
description: Safe engineering practices for Kyro's Rust LLM serving engine, scheduler, KV cache, API, model loaders, and GPU backends.
---

# Kyro LLM Serving Skill

## Read first

- `AGENTS.md`
- `AUDIT_REPORT.md`
- `ROADMAP.md`
- `TODO.md`
- `docs/architecture/target-state.md`

## Mental model

A request enters the Axum API, is validated and rendered with the correct model chat template, tokenized, admitted by the scheduler, assigned KV blocks, processed by a worker/model backend, streamed or returned, and finally cleaned up. The API, scheduler, worker, model, tokenizer, and KV cache must share explicit request and model identities.

## Critical invariants

- Request lifecycle: accepted → queued → prefilling → decoding → completed/cancelled/timed out/failed. Exactly one terminal transition.
- KV blocks: ownership and refcount transitions are atomic at scheduler boundaries; a live request cannot observe an evicted block.
- Admission: reserve enough KV capacity for the chosen policy; do not over-admit full prompts or silently OOM.
- Backpressure: bounded queues and channels; slow clients must not create unbounded memory.
- Tokenization: model tokenizer, special tokens, vocabulary, chat template, and EOS handling must match the model revision.
- Structured output: grammar state must be tokenizer-aware and incremental; a static token allowlist is not grammar decoding.
- Tools: prompt hints are not tool calls; tool calls require structured outputs and validated arguments.
- Readiness: set only after the worker is able to serve; clear on fatal failure.
- Security: authenticate principals, scope cancellation and adapters, limit request resources, and protect metrics.

## Performance feature sequence

1. Correct memory planner and queue admission.
2. Prefix-cache accounting and cache-aware scheduling.
3. Host KV offload with measured transfer/recompute tradeoff.
4. Correct speculative verification; then plug in draft strategies.
5. Optional FP8/FP4 and accelerated kernels with device gating and quality tests.
6. Tensor/pipeline parallelism and prefill/decode disaggregation after single-device correctness.

## Validation checklist

- Unit tests for data structures and transitions.
- Integration tests for non-streaming, streaming, cancellation, timeouts, and saturation.
- Model/tokenizer compatibility tests.
- CPU correctness and CUDA integration where available.
- Reproducible benchmarks with hardware and workload metadata.
- Documentation/feature matrix updated with evidence.
