# Kyro Repository Gap Audit

**Snapshot date:** 2026-11-29  
**Repository:** `nrelab/kyro` (`main`)  
**Audit type:** public-source static review  
**Execution status:** source was inspected through GitHub raw files; no local `cargo test`, CUDA build, GPU benchmark, or security test was run.

## 1. Executive assessment

Kyro has a coherent early-stage single-device inference skeleton: Axum HTTP front end, Tokio async runtime, Candle model operations, a continuous-batching scheduler, a prefix/radix cache, chunked prefill, a Prometheus registry, optional OTLP, and basic container deployment files.

The most important engineering risk is not the absence of every advanced feature. It is **feature-contract drift**: some names in the README and improvement plan imply capabilities that the source currently implements only as stubs, token heuristics, or prompt conventions. Fix these contracts before adding more surface area.

### Overall maturity snapshot

| Area | Public-source status | Assessment |
|---|---|---|
| Single-device serving skeleton | Present | Early-stage; requires workload and GPU validation |
| Continuous batching / chunked prefill | Present | Needs fairness, admission, and saturation tests |
| Prefix caching / block manager | Present | Capacity is fixed in startup code; validate ownership and real KV allocation integration |
| JSON constrained decoding | Partial / misleading | Current mask is a hard-coded token-ID allowlist, not a JSON grammar |
| Regex constrained decoding | Not implemented | Regex branch allows the full vocabulary |
| Tool calling | Prompt-only | Tool metadata is rendered into the prompt; no structured tool-call lifecycle |
| Distributed inference | Stub | Rank is fixed to 0 and world size to 1 |
| Speculative decoding | Draft-only scaffold | No target-model verification / acceptance-rejection path |
| LoRA | Math helper only | Not integrated into model loading, forward path, or request selection |
| Model family support | Llama path | Model loader constructs Llama-specific config/model types |
| Multimodal | Text-only in practice | Image URL fields are parsed, but image content is ignored during prompt rendering |
| Authentication / tenant controls | Absent in app router | Deployment guide itself says the engine is unauthenticated |
| Deployment probes | Misconfigured | Kubernetes readiness points to `/health` rather than `/ready` |
| CI / quality gates | Useful baseline | Coverage gate is 70%; notebook failures are warnings; no CUDA GPU integration job is visible |

## 2. Critical findings

### KYRO-001 — JSON mode is not grammar-constrained

**Severity:** P0  
**Evidence:** `src/api/grammar.rs`, `get_valid_tokens()` returns the fixed token IDs `[0, 10, 32, 34, 91, 93, 123, 125]` for JSON and returns every token for Regex. The state object is not used to track JSON grammar transitions. `docs/limits.md` also states regex currently falls back to no masking.  
**Impact:** callers can receive syntactically invalid JSON while believing `response_format: json_object` enforces validity. A fixed list of vocabulary IDs is tokenizer-dependent and cannot describe JSON strings, numbers, escapes, keys, nesting, or schema constraints.  
**Action:** replace the heuristic with a real incremental grammar backend (e.g. a maintained grammar-constrained decoding library or a tested internal DFA), keyed to the exact tokenizer vocabulary. Support JSON Schema separately from the simple JSON-object contract. Until that ships, return an explicit unsupported error or mark the feature experimental; never silently claim a guarantee.  
**Acceptance:** tokenizer-aware tests prove valid outputs across nested objects, arrays, strings, escapes, numbers, booleans, null, and schema constraints; negative tests prove invalid next tokens are masked at every grammar state; regex is rejected until implemented.

### KYRO-002 — Tool definitions are prompt text, not OpenAI tool calling

**Severity:** P0  
**Evidence:** `src/api/openai.rs` parses `tools`, renders them as a prompt suffix, and appends that text to the prompt. The response model exposes ordinary message content; the API docs say responses are not auto-executed.  
**Impact:** no structured `tool_calls`, tool-call IDs, argument validation, `tool` role messages, tool-result continuation, or explicit tool-choice contract exists. “OpenAI-compatible tools” is therefore an overstatement.  
**Action:** implement a structured tool-call protocol: validate tool definitions against JSON Schema; constrain arguments; parse model tool-call outputs into typed response fields; let the client or a separately permissioned tool runner execute tools; feed tool results back through a subsequent request. Do not execute arbitrary tool code inside the inference worker.  
**Acceptance:** compatibility tests cover `tool_choice` (`none`, `auto`, named), multiple calls, invalid arguments, streaming deltas, tool-result continuation, and no implicit server-side execution.

### KYRO-003 — Kubernetes readiness probe targets the wrong endpoint

**Severity:** P0  
**Evidence:** `deploy/k8s-deployment.yaml` configures both liveness and readiness to `/health`. The API provides `/ready`; `docs/deployment.md` explicitly says Kubernetes readiness should use `/ready`.  
**Impact:** Kubernetes can continue routing traffic to an engine whose worker circuit breaker has tripped or whose worker is not ready.  
**Action:** keep liveness on `/health`, switch readiness to `/ready`, and add a startup probe for slow model loading.  
**Acceptance:** manifest test asserts the exact paths; an integration test flips readiness false and verifies the pod would be removed from service.

### KYRO-004 — Readiness is set before the worker proves it is running

**Severity:** P0  
**Evidence:** `src/main.rs` sets the shared ready flag to `true` immediately before constructing/spawning the worker task. The worker can subsequently fail, and the circuit breaker only flips readiness after repeated iteration errors.  
**Impact:** `/ready` can report success before the worker has completed a successful scheduler/model iteration.  
**Action:** make the worker own the ready transition. Set ready only after initialization, warm-up, and a successful first tick; clear it immediately on fatal worker exit.  
**Acceptance:** deterministic test proves `/ready` remains 503 before worker handshake, becomes 200 after the first successful tick, and returns to 503 after worker failure.

### KYRO-005 — No built-in authentication or tenant boundary

**Severity:** P0 for public exposure; P1 for private single-user use  
**Evidence:** the Axum router registers model, generation, cancellation, readiness, health, and metrics routes without an auth layer. `docs/deployment.md` states that Kyro itself is unauthenticated and recommends an authenticating reverse proxy.  
**Impact:** a network-reachable instance has no application-level caller identity, request quota, model authorization, tenant accounting, or cancellation ownership boundary.  
**Action:** either require a trusted authenticated gateway and enforce that assumption at deployment, or add API-key authentication with hashed key storage, key rotation, per-key model allowlists, rate/concurrency/token quotas, and request ownership checks. Restrict metrics separately. Default to loopback for local development; require an explicit secure configuration before binding publicly.  
**Acceptance:** unauthenticated generation/cancel calls fail when auth is enabled; a key cannot cancel another key's request; rate and token quota tests pass; docs show TLS and secret handling.

## 3. High-priority findings

### KYRO-006 — Distributed context is a single-rank placeholder

`src/distributed.rs` always constructs `rank = 0`, `world_size = 1`; no process group, collective, tensor sharding, pipeline transfer, or failure coordination is wired. `src/model/loader.rs` passes this context into a Llama-specific load path. Do not advertise TP/PP until an end-to-end multi-GPU test succeeds.

### KYRO-007 — Speculative decoding lacks verification

`src/speculative.rs` advances the draft model and returns draft token IDs. There is no target-model verification, acceptance probability, rejection correction, target KV rollback, or sampling-equivalence contract. Integrate only after ordinary sampling and KV-cache state transitions are stable.

### KYRO-008 — LoRA is not connected to the serving path

`src/model/lora.rs` defines adapter math in a helper type, but `LoadedModel` and `ModelLoader` expose only standard and quantized Llama models. The request type does not carry a validated adapter selection. Add safe load/unload, adapter identity, memory budgeting, and request isolation before claiming LoRA support.

### KYRO-009 — Model support is Llama-specific

The model loader parses `LlamaConfig`, constructs `LlamaModel`, and returns `QuantizedLlama` for GGUF. Introduce a model-family trait only after defining common contracts for attention, KV layout, tokenizer/chat template, weight mapping, and supported quantization. Prioritize Qwen and Mistral-family text models before broad architecture claims.

### KYRO-010 — Image content is accepted but not consumed

`MessageContent` allows multimodal content and `ContentItem` has an `image_url`; `messages_to_prompt()` collects only `item.text`. Image payloads therefore do not reach a vision encoder. Rename this to text-only input until image preprocessing, model support, and tests exist.

### KYRO-011 — KV block capacity is hard-coded

`src/main.rs` creates `BlockManager::new(16, 1024, 256)`. This is not tied to actual free device memory, model layer count, KV heads, head dimension, cache dtype, or a safety reserve. The block manager tracks logical IDs/refcounts; the runtime needs a memory planner that connects its capacity to actual KV tensor allocation. Add admission control rather than relying on a constant.

### KYRO-012 — Dummy model and synthetic token path need a production guard

Without a model path, `main.rs` loads a dummy model. Without a tokenizer, the API maps whitespace-separated words to synthetic token IDs. This is useful for tests and demos but must be impossible to mistake for real inference in a production deployment. Require an explicit `KYRO_ALLOW_DUMMY_MODEL=true` in development mode and fail closed in production mode.

### KYRO-013 — Feature-status documentation is inconsistent

`IMPROVEMENT_PLAN.md` marks observability, error handling, deployment docs, and API compatibility as complete, while the current README and `docs/limits.md` still describe distributed, quantization, LoRA, speculative, and regex features as planned or incomplete. The plan also states a 75% coverage goal while CI and the README badge use 70%. Establish one source-of-truth feature matrix with statuses: `implemented`, `experimental`, `planned`, `unsupported`.

### KYRO-014 — CI does not make every notebook failure blocking

`.github/workflows/ci.yml` executes notebooks with `|| echo "WARNING"`, so a failed notebook does not fail the workflow. Make required notebooks a gating job or classify non-gating experiments explicitly and publish their outcome separately.

### KYRO-015 — CI does not visibly validate CUDA runtime behavior

The manifest has an optional `cuda` feature and the deploy guide describes CUDA builds, but the public workflow shown builds/tests default and `otlp` paths and has no GPU-backed correctness/performance job. Add at least compile coverage for the CUDA feature and a self-hosted GPU integration lane for actual kernel behavior.

### KYRO-016 — SLO semantics need correction

`docs/slos.md` defines availability using `/health`, while `/health` is a static liveness response and `/ready` expresses serving readiness. Define request success and readiness separately; avoid treating a live but non-serving process as available. Add queue wait and cancellation/error dimensions.

## 4. Medium-priority improvements

- Replace the single global priority queue with bounded admission, fair scheduling, and per-tenant quotas. Priority alone allows starvation of lower-priority work.
- Bound token channels and HTTP request concurrency to apply backpressure; avoid unbounded memory growth under slow clients.
- Make stream cancellation propagate immediately to scheduler and free KV blocks; verify disconnect handling.
- Add model warm-up and startup validation for tokenizer/model vocabulary compatibility.
- Add chat-template support per model; role concatenation with plain labels is not a substitute for model-specific templates.
- Add request IDs and structured tracing consistently to logs, metrics, and streams.
- Set an explicit Rust MSRV; consider Rust 2024 edition after migration tests. The edition has been stable since Rust 1.85; the Rust release announcements list 1.100.1 on 2026-11-27.
- Pin container images by immutable digest for release deployments; avoid mutable `latest` tags.
- Add non-root, read-only-root-filesystem, seccomp, dropped Linux capabilities, resource requests/limits, termination grace, PDB, and topology constraints to Kubernetes manifests.
- Add reproducible benchmark workloads and artifact retention; a scheduler microbenchmark alone cannot substantiate end-to-end serving claims.

## 5. Current-generation advantages worth adding

Prioritize features that have a direct, measured effect on this engine rather than copying a competitor's entire feature list.

1. **Cache-aware admission and KV watermarks.** Reserve headroom, estimate the full prompt's KV demand before admission, and optionally prefer cached-prefix hits within a bounded look-ahead window. This reduces repeated eviction/preemption and KV thrashing. vLLM documents full-input reservation, watermarks, and cache-aware admission controls: <https://docs.vllm.ai/en/latest/cli/preload/>.
2. **Tiered KV cache.** Add a backend interface for GPU-resident KV, host-memory offload, and later optional remote KV connectors. Track block format, model revision, tokenizer, cache dtype, and tenant in cache identity. vLLM documents CPU and connector-based KV offloading: <https://docs.vllm.ai/en/latest/api/vllm/config/> and <https://docs.vllm.ai/en/latest/features/disagg_prefill/>.
3. **Prefill/decode disaggregation.** Separate prompt processing from token generation only when workload measurements show long prompts are harming decode tail latency. It allows TTFT and inter-token latency to be tuned independently, but vLLM explicitly notes that disaggregated prefill does not itself improve throughput: <https://docs.vllm.ai/en/latest/features/disagg_prefill/>.
4. **Modern speculative decoding.** Build a correct target-verification core first, then make draft algorithms pluggable: small draft model, MTP, EAGLE-style draft, and prompt-lookup/suffix-automaton. NVIDIA's current TensorRT-LLM documentation describes MTP and EAGLE variants: <https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/speculative-decoding.md>.
5. **Hardware-aware precision and kernels.** Establish BF16/FP16 correctness baselines, then add FP8 weights/KV and a hardware-gated FP4 path. Keep the kernel backend optional (Candle baseline plus accelerated backend) and validate quality and latency per GPU family. NVIDIA published an NVFP4/FlashInfer Blackwell attention optimization on 2026-11-25: <https://developer.nvidia.com/blog/how-to-optimize-nvfp4-attention-on-nvidia-rtx-blackwell-through-register-recycling/>.
6. **Real structured output and tool-call protocol.** Support JSON Schema, constrained tool arguments, streaming structured deltas, and client-mediated tool execution instead of prompt-only tool definitions.
7. **Model adapters and model families.** Add Qwen and Mistral-family models behind a stable model interface; implement adapter hot swap with memory limits and no cross-request leakage.
8. **Multimodal after text serving is stable.** Introduce a content-part pipeline and image encoder interface; only advertise image/audio/video modalities after a real end-to-end test.
9. **Rust toolchain modernization.** Consider the Rust 2024 edition and define an MSRV/CI matrix rather than tracking an unbounded stable toolchain. Rust 2024 is stable from 1.85: <https://doc.rust-lang.org/edition-guide/rust-2024/>. Current release announcements: <https://blog.rust-lang.org/releases/>.

## 6. External evidence and source map

All code evidence below was read from the public `main` branch on the snapshot date. Verify line numbers against the commit you intend to modify.

| Repository file | What it shows |
|---|---|
| `README.md` | Project feature claims and feature statuses |
| `Cargo.toml` | Workspace, Rust edition, dependencies, optional CUDA and OTLP features |
| `.github/workflows/ci.yml` | CI gates, coverage threshold, notebook behavior, benchmark/build jobs |
| `src/main.rs` | Fixed block-manager sizing, dummy-model fallback, readiness transition, server lifecycle |
| `src/distributed.rs` | Rank 0 / world size 1 placeholder |
| `src/speculative.rs` | Draft-only token generation |
| `src/model/lora.rs` | Standalone LoRA linear helper |
| `src/model/loader.rs` | Llama-specific model loading and GGUF path |
| `src/api/grammar.rs` | Static token allowlist and regex no-op |
| `src/api/openai.rs` | API schema, prompt-only tools, text-only rendering, route list |
| `src/scheduler/continuous_batching.rs` | Fixed scheduling token budget and chunk size |
| `src/scheduler/block_manager.rs` | Fixed block count metadata and prefix-cache allocation |
| `docs/limits.md` | Explicit operational limitations and regex/distributed notes |
| `docs/api.md` | API contract and readiness semantics |
| `docs/deployment.md` | Deployment guidance and unauthenticated-server warning |
| `deploy/k8s-deployment.yaml` | Readiness/liveness probe paths and security settings |
| `docs/slos.md` | Existing SLO and alert definitions |

## 7. What was not verified

- Whether all default tests pass on the current `main` commit.
- Actual GPU KV tensor allocation and memory footprint on supported devices.
- Performance numbers, multi-GPU scaling, numerical parity, or model quality.
- Whether `QuantizedLlama` supports every quantized format named in documentation.
- Full streaming disconnect/cancellation behavior under load.
- External reverse-proxy configuration, TLS, secrets, and network policy in real deployments.
- License and redistribution compatibility of any third-party kernel/grammar backend before adoption.

Do not convert any unverified item into a production claim without new test evidence.
