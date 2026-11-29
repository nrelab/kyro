# Kyro Engineering Roadmap

| Order | Workstream | Depends on | Priority | Exit gate |
|---|---|---|---|---|
| 0.1 | Correct readiness and Kubernetes probes | None | P0 | `/ready` reflects real worker state; manifest uses `/ready` |
| 0.2 | Fix structured-output claims and grammar implementation | None | P0 | JSON/regex tests pass or feature returns explicit unsupported |
| 0.3 | Auth boundary and request ownership | None | P0 | unauthenticated requests denied where required; cross-key cancel impossible |
| 0.4 | Production-mode guard for dummy model/tokenizer | None | P0 | production startup fails closed without real assets |
| 1.1 | KV memory planner and real block capacity | 0.1 | P1 | capacity is derived from runtime/model and validated against allocated bytes |
| 1.2 | Bounded queue/channel and backpressure | 0.1 | P1 | saturation and slow-client tests bounded in memory |
| 1.3 | Cancellation/disconnect correctness | 1.2 | P1 | requests and blocks are released exactly once |
| 1.4 | Model/tokenizer/chat-template contract | 0.4 | P1 | startup rejects incompatible model/tokenizer/template |
| 2.1 | Model architecture abstraction | 1.4 | P1 | Llama path passes trait conformance tests |
| 2.2 | Structured tool calls and JSON Schema | 0.2 | P1 | conformance suite passes, no implicit tool execution |
| 2.3 | LoRA runtime integration | 2.1 | P2 | mixed-adapter load test has no leakage |
| 2.4 | Qwen and Mistral model families | 2.1 | P2 | two non-Llama model families run end-to-end |
| 3.1 | Reproducible end-to-end benchmark suite | 1.1, 1.2 | P1 | benchmark artifacts include hardware/workload metadata |
| 3.2 | Cache-aware admission + KV watermarks | 3.1 | P2 | reduced evictions / stable tail latency in defined workloads |
| 3.3 | Host KV offload prototype | 3.1 | P2 | offload gains exceed transfer overhead on target workloads |
| 3.4 | Optional FP8/FP4 and accelerated-kernel backend | 3.1, 2.1 | P2 | numerical quality and measured speedup validated per hardware |
| 3.5 | Verified speculative decoding + pluggable drafters | 1.3, 3.1 | P2 | sampling correctness and measured speedup validated |
| 4.1 | Tensor parallelism | 2.1, 3.1 | P3 | 2+ GPU correctness and scaling report |
| 4.2 | Pipeline parallelism | 4.1 | P3 | layer partitioning / recovery tests pass |
| 4.3 | Prefill/decode disaggregation | 3.3, 4.1 | P3 | KV transfer and TTFT/ITL tradeoff benchmarked |
| 4.4 | Multimodal content pipeline | 2.1 | P3 | image/audio path works end-to-end for named models |

## Dependency graph

```mermaid
flowchart TD
    A[Truthful feature contracts] --> B[Readiness and security boundary]
    B --> C[Runtime resource safety]
    C --> D[API and model contracts]
    D --> E[Benchmark baseline]
    E --> F[Cache and kernel optimization]
    F --> G[Verified speculative decoding]
    E --> H[Tensor parallelism]
    H --> I[Prefill/decode disaggregation]
    D --> J[Multimodal support]
```

## Suggested release slices

- **0.2.0 — Safe single-device preview:** readiness, auth boundary, truthful feature matrix, fail-closed production config, bounded admission.
- **0.3.0 — Reliable single-device engine:** memory planner, cancellation, structured output, tool protocol, benchmark harness.
- **0.4.0 — Expanded text workloads:** model abstraction, Qwen/Mistral, LoRA, cache-aware admission, optional host KV tier.
- **0.5.0 — Optimized serving:** validated FP8/FP4, accelerated kernels, verified speculative decoding.
- **0.6.0+ — Scale-out preview:** tensor/pipeline parallelism and disaggregated prefill/decode after GPU integration gates.

These are capability slices, not calendar promises. Cut a release only when its exit gates pass.
