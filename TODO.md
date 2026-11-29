# Kyro TODO Backlog

Use one task per PR where practical. Do not mark an item done based on code presence alone; attach test or benchmark evidence.

## P0 — Correctness and exposure blockers

- [x] **KYRO-001 — Replace heuristic JSON mask.** Implement tokenizer-aware grammar transitions; support nested JSON and escapes; add positive/negative tests. Until complete, reject `json_object` as unsupported or label experimental.
- [x] **KYRO-002 — Make regex status truthful.** Do not accept regex as constrained output while it masks no tokens. Return explicit unsupported until the DFA/grammar path exists.
- [x] **KYRO-003 — Fix Kubernetes probes.** Liveness `/health`; readiness `/ready`; add startup probe and manifest test.
- [x] **KYRO-004 — Worker-owned readiness.** Set ready after successful worker warm-up/first tick; clear immediately on fatal worker exit.
- [x] **KYRO-005 — Define authentication boundary.** Add API-key middleware or ship a mandatory-authenticated-gateway deployment profile; protect generation and cancellation; restrict metrics.
- [x] **KYRO-006 — Fail closed in production.** Dummy model and synthetic tokenizer only behind explicit development flag; startup rejects accidental production use.
- [x] **KYRO-007 — Reconcile feature matrix.** Correct README, `docs/limits.md`, API docs, and improvement plan; label features implemented/experimental/planned/unsupported.
- [x] **KYRO-008 — Correct SLO semantics.** Split process liveness, readiness, and successful inference request SLI.

## P1 — Runtime and API safety

- [x] **KYRO-009 — Add memory planner.** Derive KV cache capacity from model config, layer count, KV heads, head dimension, dtype, block size, free device memory, and reserve.
- [ ] **KYRO-010 — Connect logical blocks to actual KV allocation.** Ensure block-table ownership/refcount invariants match allocated tensors; add allocation/free property tests.
- [x] **KYRO-011 — Add KV admission control.** Estimate full prompt and generation demand; add configurable safety watermark; reject/defer safely when capacity is insufficient.
- [x] **KYRO-012 — Bound all queues and channels.** Configure max waiting requests, max in-flight, bounded token channels, and deterministic overload responses.
- [x] **KYRO-013 — Add fair scheduling.** Prevent permanent starvation from priority-only ordering; introduce aging or weighted fair queueing with per-tenant limits.
- [x] **KYRO-014 — Cancellation and disconnect correctness.** Test queued, prefill, decode, timed-out, and client-disconnected requests; ensure resources release once.
- [x] **KYRO-015 — Tokenizer/model/template validation.** Validate vocabulary, EOS/BOS, special tokens, chat template, and model revision at startup.
- [ ] **KYRO-016 — Add API conformance tests.** Test SSE framing, finish reasons, error schema, response IDs, request cancellation, timeout behavior, and model listing.
- [x] **KYRO-017 — Harden stream lifecycle.** Emit explicit terminal reasons; do not always label aborted/timed-out streams as normal `stop`.
- [x] **KYRO-018 — Make tool behavior explicit.** Until full structured tool calls exist, document tools as prompt hints, not OpenAI tool-call compatibility.
- [ ] **KYRO-019 — Structured tool-call protocol.** Validate tool schemas, return typed tool calls, support tool results, streaming deltas, and `tool_choice`; keep execution external/isolated.
- [x] **KYRO-020 — Fix multimodal contract.** Either reject image items on the text-only path or implement an image encoder pipeline before accepting `image_url` as supported.

## P2 — Features and performance

- [ ] **KYRO-021 — Define model architecture interface.** Encapsulate config, weight mapping, forward, KV layout, tokenizer, chat template, and capabilities.
- [ ] **KYRO-022 — Integrate LoRA end-to-end.** Load/unload/version adapters; route requests by adapter ID; memory limits; no cross-request leakage.
- [ ] **KYRO-023 — Add Qwen and Mistral.** Use model-specific tokenizer/templates and end-to-end tests.
- [ ] **KYRO-024 — Add reproducible benchmark harness.** Vary prompt/output lengths, concurrency, warm/cold prefix cache, and scheduler settings.
- [x] **KYRO-025 — Expand metrics.** Queue wait, admission failures, request cancellation, prefix tokens reused, evictions, KV bytes, memory high-water mark, per-model latency.
- [ ] **KYRO-026 — Cache-aware admission.** Bounded look-ahead for prefix hits; full-sequence resource check; configurable KV watermark.
- [ ] **KYRO-027 — Host KV offload prototype.** Versioned connector interface; pin host memory where appropriate; transfer/restore metrics; compare with recomputation.
- [ ] **KYRO-028 — Correct speculative verification.** Implement target verification, acceptance/rejection correction, target KV rollback, and sampling-equivalence tests.
- [ ] **KYRO-029 — Pluggable draft strategies.** Add small-model, MTP/EAGLE-style, and prompt-lookup drafters only after KYRO-028 passes.
- [ ] **KYRO-030 — Quantization compatibility matrix.** Test BF16/FP16, supported GGUF formats, FP8, and later FP4 per model/GPU; record quality and throughput.
- [ ] **KYRO-031 — Kernel backend abstraction.** Candle baseline plus optional accelerated backend; gate by hardware capability and measured end-to-end improvement.
- [ ] **KYRO-032 — Rust toolchain policy.** Declare MSRV, add MSRV CI, plan Rust 2024 migration, and keep stable/nightly tests purposeful.
- [ ] **KYRO-033 — CI becomes fully meaningful.** Make required notebook failures blocking; add cargo all-targets and feature checks; add CUDA compile/GPU test lanes where feasible.

## P3 — Scale and modality

- [ ] **KYRO-034 — Tensor parallelism.** Process group lifecycle, weight sharding, collectives, rank failure handling, 2+ GPU tests.
- [ ] **KYRO-035 — Pipeline parallelism.** Layer partition, activation handoff, backpressure, and multi-stage recovery.
- [ ] **KYRO-036 — KV transfer protocol.** Versioned metadata, model/tokenizer/cache-dtype compatibility, checksums, tenant identity, timeouts, cancellation, and retries.
- [ ] **KYRO-037 — Prefill/decode disaggregation.** Separate node pools and benchmark TTFT/ITL and transfer costs; do not claim throughput benefit without evidence.
- [ ] **KYRO-038 — Multimodal model support.** Vision encoder first; then audio/video only with explicit model contracts and payload size limits.
- [ ] **KYRO-039 — Multi-model routing and warm pools.** Per-model limits, isolation, queue admission, and lifecycle management.
- [ ] **KYRO-040 — Optional API expansion.** Evaluate Responses, embeddings, rerank, batch, and tokenization APIs based on actual user demand.

## Done means

- [ ] Tests cover expected behavior and failure behavior.
- [ ] CI passes on declared supported targets/features.
- [ ] Performance-sensitive tasks include a reproducible before/after benchmark.
- [ ] Security-sensitive tasks include abuse/negative tests.
- [ ] README/API/deployment docs and feature matrix are updated.
- [ ] Feature status is changed only after end-to-end evidence exists.
