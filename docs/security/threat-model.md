# Kyro Security Threat Model

## Assets

- Model weights, tokenizer files, adapters, and model configuration.
- API keys, tenant identities, quotas, and request metadata.
- Prompts, completions, tool definitions, and streamed responses.
- GPU memory, KV-cache blocks, host memory, CPU time, and queue capacity.
- Operational telemetry and deployment secrets.

## Trust boundaries

1. Public/client network → HTTP server.
2. Authenticated principal → request/model/adapter selection.
3. API → scheduler and worker.
4. Model-generated output → client/tool executor.
5. Runtime container → mounted model files and host GPU driver.
6. Engine → Prometheus/OTLP backends.

## Threats and controls

| Threat | Required controls | Verification |
|---|---|---|
| Unauthenticated inference abuse | API key or mandatory authenticated gateway; rate/concurrency/token quotas | Requests without identity fail; quota tests |
| Cross-tenant cancellation | Bind request ownership to authenticated principal | Principal A cannot cancel principal B's request |
| Queue/memory exhaustion | Body/token limits, bounded queues/channels, KV admission, deadlines | Saturation and slow-client tests |
| Prompt or tool injection | Never auto-execute tool text; structured validated tool-call schema; isolated executor | Invalid/unapproved tool call is never executed |
| Malformed structured output | Tokenizer-aware grammar; schema validation; fail closed | Nested JSON and invalid-token tests |
| Model/adapter path abuse | Allowlisted read-only model roots; validated manifests; no request-controlled file paths | Path traversal and malformed asset tests |
| Sensitive telemetry leakage | No API keys or prompt content in logs by default; metrics labels avoid high-cardinality/user data | Log/metric inspection tests |
| Container compromise | Non-root, read-only root FS, seccomp, dropped capabilities, resource limits | Manifest/policy checks |
| Supply-chain compromise | Pinned actions/images, dependency audit, reproducible releases | CI policy and release attestations |
| Worker/device failure | Readiness clears on fatal failure; bounded restart/drain behavior | Fault injection and probe tests |

## Deployment rule

Kyro supports built-in bearer API-key authentication (`KYRO_API_KEY_HASHES`,
stored as SHA-256 digests) on inference, cancellation, model listing, and
metrics routes. `/health` and `/ready` remain unauthenticated probes. If
built-in auth is not used, production deployments must set
`KYRO_TRUSTED_GATEWAY=true` only when a trusted authenticated gateway fronts
Kyro and the inference port is not directly reachable. Production startup
fails when neither boundary is configured. Cancellation is scoped to the
authenticated principal.

## Secrets and data handling

- Store only hashed API keys; support key IDs, rotation, and revocation.
- Never log raw credentials.
- Prompt logging is opt-in, redacted, and retention-bounded.
- Metrics use bounded labels; never label by prompt, API key, request ID, or arbitrary tenant-supplied values.
- Model and adapter volumes are read-only.
