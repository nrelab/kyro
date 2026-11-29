# Agent Instructions for Kyro

You are working on Kyro, an early-stage Rust LLM inference server. Prefer correctness, explicit contracts, and measurable improvements over broad feature claims.

## Mandatory workflow

1. Read `AUDIT_REPORT.md`, `ROADMAP.md`, and the relevant source/docs before changing code.
2. Identify the exact task ID from `TODO.md`. Do not silently widen scope.
3. Inspect model, tokenizer, scheduler, KV-cache, and API interactions before editing a subsystem.
4. Write or update tests first for externally visible behavior and failure modes.
5. Keep Candle as the correctness baseline unless a task explicitly adds a backend abstraction.
6. Run formatting, Clippy, targeted tests, and relevant feature/build checks. Record commands and results honestly.
7. Update feature status, API docs, deployment docs, and benchmark evidence when behavior changes.
8. Never mark a feature implemented because a type, module, stub, or compile-only test exists.

## Invariants

- Each request owns its scheduler state, cancellation token, stream, and KV blocks until exactly one terminal outcome.
- KV block refcounts never underflow; a block is not reused while referenced by a live request or cache entry.
- All queues/channels exposed to untrusted or slow clients are bounded.
- Model/tokenizer/chat-template compatibility is validated before readiness.
- `/health` is liveness; `/ready` is serving readiness.
- A fatal worker error clears readiness immediately.
- JSON/regex constraints must be real tokenizer-aware constraints or return unsupported.
- Tool definitions are not tool execution. Never execute model-generated code or shell commands in the inference process.
- No tenant can select another tenant's model, adapter, metrics, or cancellation target.
- Hardware-specific optimizations are feature-gated and must preserve a tested portable path.

## Performance rules

- Benchmark end-to-end, not only kernels or scheduler microbenchmarks.
- Report TTFT, inter-token latency, output and aggregate tokens/sec, queue wait, p50/p95/p99, cache reuse, KV occupancy, GPU memory, and errors.
- Record commit, GPU, driver/runtime, model revision, precision, prompt/output distribution, concurrency, and cache state.
- Never claim a speedup without a repeatable baseline and quality check.

## Security rules

- Do not log API keys, prompt bodies by default, or raw secrets.
- Validate all request fields and enforce request/body/token limits before allocation.
- Treat model files, tokenizer files, and adapters as untrusted inputs until validated.
- Preserve non-root deployment and least-privilege defaults.
- Test unauthorized access, cross-request cancellation, malformed JSON, and resource exhaustion paths.

## PR completion checklist

- [ ] Task ID and scope named.
- [ ] Tests cover normal and failure paths.
- [ ] No TODO/stub is described as implemented.
- [ ] `cargo fmt --all -- --check` passes.
- [ ] `cargo clippy -- -D warnings` passes.
- [ ] Targeted `cargo test` passes.
- [ ] Relevant feature and platform checks pass or are explicitly blocked.
- [ ] Docs and feature matrix updated.
- [ ] Benchmark/security evidence attached when applicable.
