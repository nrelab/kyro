# Kyro Target Architecture

## Design objective

Make each layer independently testable while keeping a clear request identity and resource contract from ingress to terminal response.

## Proposed layers

```mermaid
flowchart TD
    C[Client / SDK] --> G[HTTP Gateway: auth, limits, trace ID]
    G --> A[API Contract: chat, structured output, tools]
    A --> T[Chat Template + Tokenizer]
    T --> S[Admission + Fair Scheduler]
    S --> K[KV Manager: GPU / host tiers]
    S --> W[Worker Runtime]
    W --> M[Model Architecture Interface]
    M --> B[Backend: Candle baseline / optional GPU kernels]
    B --> W
    K --> W
    W --> A
    A --> C
    S --> O[Metrics / Traces / Events]
    W --> O
    K --> O
```

## Contracts

### Request context

Every request should carry:

- opaque request ID and authenticated principal/tenant ID;
- model ID and immutable model revision;
- tokenizer/template revision;
- validated sampling and output constraints;
- deadline, cancellation token, priority class, and quota reservation;
- optional adapter ID and its revision;
- terminal outcome and trace context.

Do not use a caller-supplied model name or request ID as an authorization decision.

### Scheduler

- Bounded waiting queue and bounded per-request token channel.
- Admission based on full prompt KV demand and configured generation reservation policy.
- Priority with aging/fairness so low priority traffic cannot starve forever.
- Cache-aware admission is bounded to a configurable look-ahead window.
- Prefill and decode budgets are independently observable and configurable.

### KV manager

- Memory planner estimates bytes using model geometry, KV heads, head dimension, block size, dtype, parallel layout, and reserved device memory.
- Block identity includes model revision, tokenizer/template revision where relevant, cache dtype, and tenant/security domain.
- GPU is the fast tier; host memory is an optional spill tier; remote KV transfer is a later connector.
- Refcount and eviction transitions have property tests.
- KV connector operations are versioned, cancellable, bounded, and authenticated.

### Model interface

A model adapter reports:

- architecture and supported revisions;
- loader and tokenizer/template compatibility;
- forward/prefill/decode operations;
- KV layout and memory calculator;
- supported weight/KV precision;
- optional LoRA, speculative-draft, and multimodal capabilities.

A capability must be reported as unsupported unless both the implementation and its tests exist.

### Backend interface

Keep Candle as a supported baseline. Add optimized backends behind capability checks and feature flags. Backend selection is per device/model/precision; fallback must be explicit and observable, not silent.

### API

- `/health`: process liveness only.
- `/ready`: readiness to accept inference.
- `/v1/chat/completions`: validated request/response contract.
- structured outputs use a real grammar/schema engine or return unsupported.
- tools return structured calls; execution is performed by the client or a separate authorized service.
- cancellation is scoped to the authenticated request owner.
- metrics and traces do not expose prompt bodies, secrets, or tenant-sensitive data.

## Advanced deployment patterns

### Host KV offload

Use when GPU KV pressure or repeated long context workloads justify transfer cost. Measure transfer latency, host RAM pressure, cache hit ratio, and recomputation baseline.

### Prefill/decode disaggregation

Use separate prefill and decode pools only when production traffic shows a need to tune TTFT and inter-token latency independently. A versioned KV connector must transfer compatible cache layout and metadata. This is a latency isolation and capacity-placement feature; throughput improvement must be demonstrated, not assumed.

### Multi-GPU

Start with tensor parallelism for one architecture and a small topology. Add pipeline parallelism after rank lifecycle, collectives, KV mapping, and failures are tested. Do not enable scale-out flags until a two-device integration suite passes.
