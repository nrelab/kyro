# Deployment

## Docker

```bash
docker build -t kyro:latest .
docker run --rm -p 3000:3000 \
  -v /path/to/models:/models:ro \
  -e KYRO_MODEL_PATH=/models/llama3 \
  -e KYRO_TOKENIZER_PATH=/models/llama3/tokenizer.json \
  -e KYRO_MODEL_NAME=llama3 \
  kyro:latest
```

The runtime image is Debian-slim, non-root (`kyro` user), and ships a
`curl`-based `/health` healthcheck.

### Multi-arch builds

```bash
docker buildx build --platform linux/amd64,linux/arm64 \
  -t kyro:latest --push .
```

GPU builds require the CUDA runtime and `--features cuda`; the default image
runs on CPU only.

## Docker Compose

See `deploy/docker-compose.yml`. GPU passthrough is commented in; enable the
`deploy.resources` block with an NVIDIA container toolkit.

## Kubernetes

See `deploy/k8s-deployment.yaml`: Deployment with a startup probe on
`/health`, liveness on `/health`, readiness on `/ready`, GPU limit of 1,
read-only model volume, non-root/read-only-root-filesystem security context,
and a ClusterIP Service on port 3000.

The manifest sets `KYRO_ENV=production` and `KYRO_TRUSTED_GATEWAY=true`
because it assumes an authenticating gateway in front of Kyro. To use
built-in bearer auth instead, remove the trusted-gateway acknowledgement and
populate `KYRO_API_KEY_HASHES` from a Secret.

## Environment variables

| Variable | Default | Notes |
| -------- | ------- | ----- |
| `KYRO_MODEL_PATH` | — | Safetensors dir or `.gguf` file |
| `KYRO_TOKENIZER_PATH` | — | `tokenizer.json` |
| `KYRO_MODEL_NAME` | `kyro` | Advertised/served model id |
| `KYRO_HOST` / `KYRO_PORT` | `0.0.0.0` / `3000` | Bind |
| `KYRO_MAX_TOKENS_CAP` | 4096 | Per-request cap |
| `KYRO_MAX_PROMPT_BYTES` | 65536 | Per-request prompt cap |
| `KYRO_MAX_MESSAGES` | 256 | Per-request message cap |
| `KYRO_REQUEST_TIMEOUT_SECS` | 600 | Per-request timeout (streaming and non-streaming) |
| `KYRO_TOKEN_CHANNEL_CAPACITY` | 256 | Bounded per-request token channel capacity |
| `KYRO_TOTAL_MEMORY_BYTES` | 4294967296 | KV memory-planner total budget |
| `KYRO_RESERVED_MEMORY_BYTES` | 1073741824 | Memory reserved for weights/runtime |
| `KYRO_KV_SAFETY_WATERMARK` | 0.9 | Admission watermark in (0,1] |
| `KYRO_OTLP_ENDPOINT` | — | OpenTelemetry collector (requires `otlp` cargo feature) |
| `KYRO_ENV` | `development` | `production` enables fail-closed startup checks |
| `KYRO_ALLOW_DUMMY_MODEL` | `false` | Development-only dummy model/synthetic tokenizer opt-in |
| `KYRO_API_KEY_HASHES` | — | Comma-separated SHA-256 hex digests of bearer keys |
| `KYRO_TRUSTED_GATEWAY` | `false` | Acknowledge an authenticating gateway in production |
| `RUST_LOG` | `info` | Tracing filter |

## Production checklist

Before exposing Kyro to traffic:

- [ ] **Production mode**: set `KYRO_ENV=production`; startup rejects the dummy model and synthetic tokenizer.
- [ ] **Model and tokenizer verified**: engine starts with `KYRO_MODEL_PATH` and `KYRO_TOKENIZER_PATH`; `/ready` returns 200 only after worker warm-up.
- [ ] **Authentication boundary**: set `KYRO_API_KEY_HASHES` for built-in bearer auth, or set `KYRO_TRUSTED_GATEWAY=true` only when a trusted authenticating gateway fronts Kyro.
- [ ] **Resource limits set**: `KYRO_MAX_TOKENS_CAP`, `KYRO_MAX_PROMPT_BYTES`, `KYRO_MAX_MESSAGES` sized for the deployment.
- [ ] **Timeout configured**: `KYRO_REQUEST_TIMEOUT_SECS` matches the client's patience (default 600s).
- [ ] **Kubernetes probes**: startup/liveness → `GET /health`; readiness → `GET /ready`.
- [ ] **Metrics scraped**: Prometheus target on `:3000/metrics` with credentials if auth is enabled; Grafana dashboard imported from `deploy/grafana-dashboard.json`.
- [ ] **Alerting installed**: rules from `docs/slos.md` loaded into Prometheus (readiness, request errors, TTFT/TBT, queue depth, KV cache, circuit breaker).
- [ ] **Graceful shutdown**: SIGTERM/SIGINT handled; rolling deploys drain in-flight requests.
- [ ] **Reverse proxy in front**: TLS termination; either built-in bearer auth or an authenticated gateway.
- [ ] **KV cache sized**: monitor `kyro_kv_cache_usage_percent`; alert above 90%.
- [ ] **OTLP tracing** (optional): build with `--features otlp` and set `KYRO_OTLP_ENDPOINT` for distributed tracing.

## Security notes

Choose one authentication boundary in production: built-in bearer keys
(`KYRO_API_KEY_HASHES`) or a trusted authenticating gateway
(`KYRO_TRUSTED_GATEWAY=true`). Production startup fails if neither is set.
API input limits above are the first line of defense. Model files are
validated at startup; invalid paths fail fast with a clear error. API keys
are stored as SHA-256 hashes and are never logged.
