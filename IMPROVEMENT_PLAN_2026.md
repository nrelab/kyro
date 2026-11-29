# Kyro Improvement Plan — 2026 Edition

**Baseline:** public `main` audit dated 2026-11-29  
**Goal:** evolve Kyro from an early single-device LLM runtime into a safe, measurable, extensible inference server without sacrificing correctness for feature count.

## Product principles

1. Correctness and truthful feature contracts before feature expansion.
2. One source of truth for feature maturity: `implemented`, `experimental`, `planned`, `unsupported`.
3. Every performance claim has a reproducible benchmark, hardware profile, workload, and baseline.
4. Every externally reachable endpoint has an explicit security boundary.
5. Keep the Candle path as a portable baseline; make hardware-specific backends optional and measurable.
6. Do not merge stubs as user-visible functionality.

## Phase 0 — Stabilize truth and the deployment boundary (1–2 weeks)

**Scope:** P0 blockers and documentation accuracy.

- Correct Kubernetes readiness to `/ready`; add startup probe.
- Make worker readiness transition happen only after successful initialization/warm-up/first tick.
- Replace misleading JSON/regex claims with accurate status; disable unsupported constraints until implemented.
- Change tool-call wording from “support” to “prompt hint only” until structured protocol exists.
- Add an explicit production guard against dummy-model and synthetic-token modes.
- Decide authentication boundary: built-in API-key auth or mandatory authenticated gateway. Document and test the choice.
- Reconcile `IMPROVEMENT_PLAN.md` with source and CI; preserve history, remove stale “done” statuses.
- Fix SLO semantics: readiness and request success are not the same as process liveness.

**Exit criteria:** all P0 tests pass; Kubernetes manifest validates; `/ready` is false before worker handshake and after worker failure; production mode refuses dummy inference; docs match the tested behavior.

## Phase 1 — Runtime correctness and resource safety (2–4 weeks)

**Scope:** KV capacity, queue limits, cancellation, tokenizer/model consistency.

- Introduce a `MemoryPlanner` derived from model shape, KV heads, head dimension, cache dtype, block size, and reserved memory.
- Connect planner estimates to the block allocator and actual KV tensor allocation; expose current/peak allocated bytes.
- Add full-request KV admission checks, safety watermark, bounded queue, max in-flight requests, and explicit backpressure errors.
- Replace unbounded per-request token channels with bounded channels and define slow-client behavior.
- Add cancellation and disconnect tests that verify scheduler removal and block release.
- Make tokenizer/model vocabulary and chat-template compatibility a startup contract.
- Add worker supervision: fatal exit clears readiness; controlled restart policy is explicit and does not silently reuse corrupted device state.

**Exit criteria:** no allocator oversubscription in synthetic stress tests; predictable 429/503 behavior under saturation; cancellation frees all associated blocks; slow consumers cannot cause unbounded memory growth.

## Phase 2 — Reliable API and model extensibility (3–6 weeks)

**Scope:** structured outputs, tool protocol, model abstraction, LoRA.

- Integrate a real grammar-constrained decoder with tokenizer-aware finite-state transitions.
- Add JSON Schema constraints and regression corpus.
- Implement OpenAI-style structured tool-call responses and streaming deltas; keep execution client-side or in an isolated tool service.
- Define `Model` / `ModelArchitecture` contracts for loading, forward, tokenizer/template metadata, KV layout, and supported capabilities.
- Add Qwen and Mistral-family support only after architecture compatibility tests exist.
- Integrate LoRA into model forward; add load/unload, versioning, request-level adapter identity, and per-adapter memory quotas.
- Add a feature compatibility matrix for each model family and quantization type.

**Exit criteria:** API conformance tests pass for normal completions, streams, structured output, and tool calls; two model families run end-to-end; LoRA isolation tests show no cross-request adapter leakage.

## Phase 3 — Serving performance and modern cache strategy (4–8 weeks; parallel after Phase 1)

**Scope:** measured single-node efficiency before distributed complexity.

- Establish a reproducible benchmark harness with short/long prompts, short/long generations, cache warm/cold cases, and concurrency sweeps.
- Add cache-aware request admission with bounded look-ahead and KV watermarks.
- Implement prefix-cache observability: hit rate by token count, bytes saved, eviction rate, refcount pressure, and tenant attribution.
- Add a KV backend abstraction and experimental CPU-host offload; test transfer overhead against recomputation.
- Add optional FP8 weights/KV support only for validated models and hardware. Add FP4 only behind hardware capability checks and quality gates.
- Define a GPU-kernel backend trait. Keep Candle as baseline; prototype FlashInfer or another backend only where integration cost and measured gains justify it.
- Implement correct speculative verification before plugging in draft-model, MTP/EAGLE, or prompt-lookup algorithms.

**Exit criteria:** benchmarks publish TTFT, inter-token latency, output tokens/sec, request throughput, p50/p95/p99, cache hit ratio, VRAM, and quality deltas; new paths show repeatable wins on documented hardware and no correctness regression.

## Phase 4 — Horizontal scale and workload expansion (6–12+ weeks)

**Scope:** advanced capability after single-device acceptance.

- Implement tensor parallelism with explicit process-group lifecycle and validated collectives.
- Add pipeline parallelism only after tensor-parallel model partitioning and failure behavior are stable.
- Add disaggregated prefill/decode through a versioned KV connector protocol. Treat it as a latency isolation / capacity-planning feature, not an automatic throughput multiplier.
- Add multi-model routing, model warm pools, weighted/fair scheduling, and per-model concurrency controls.
- Add vision/audio content pipeline only for models with an implemented encoder and tokenizer/template support.
- Consider Responses API, embeddings, reranking, and batch API based on product demand.

**Exit criteria:** multi-GPU correctness suite, failure recovery, documented topology, network/KV-transfer benchmarks, and workload-specific scale measurements pass before production status.

## Non-functional requirements

### Reliability

- `/health` = process liveness; `/ready` = can accept inference traffic.
- Graceful shutdown stops admission, drains or cancels requests within a configured deadline, then releases device resources.
- All queues and channels are bounded.
- Every request has a stable trace/request ID and terminal reason.

### Security

- Authenticated identity on generation and cancellation; model allowlists; per-principal quotas.
- No API keys in logs. Hash stored keys and support rotation/revocation.
- TLS at trusted gateway or in process; restrict metrics endpoints.
- Model paths are read-only and validated; no runtime arbitrary file access from request content.
- Container runs non-root, read-only root FS, dropped capabilities, seccomp, and bounded resources.

### Performance measurement

Every report records: GPU/CPU model, driver/runtime, model ID/revision, weight format, KV dtype, prompt/output length distribution, concurrency, warm/cold cache, test duration, and the exact Kyro commit.

Required metrics: TTFT, inter-token latency, output tokens/sec, aggregate tokens/sec, queue wait, p50/p95/p99, prefix-cache token hit rate, KV occupancy/eviction, GPU memory, and error/cancel rate.

## Release gates

- `cargo fmt --check`, `cargo clippy -D warnings`, `cargo test --all-targets`.
- Feature CI for `otlp`; compile/check CUDA where toolchain allows; GPU integration on a self-hosted runner.
- `cargo audit` and dependency update review.
- API contract and security tests.
- Benchmark baseline comparison; no silent performance regression beyond agreed tolerance.
- All release claims map to a test, benchmark, or deployment example.
