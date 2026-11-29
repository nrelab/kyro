# Kyro Copilot Instructions

- Read `/AGENTS.md` and the relevant task in `/TODO.md` before changing files.
- Kyro is an early-stage Rust inference server. Do not assume README feature claims are implemented; verify code and tests.
- Preserve request/KV ownership invariants and bounded backpressure.
- Do not add a new model family without tokenizer, chat-template, KV layout, and end-to-end tests.
- Do not claim JSON Schema, regex, tool calling, LoRA, speculative decoding, or distributed inference is supported until tested end-to-end.
- Keep unsupported paths explicit; fail closed instead of silently degrading to unconstrained output or a dummy model.
- Security: no built-in auth currently exists in the audited router. Never suggest exposing it publicly without a documented authenticated boundary.
- Keep Candle as baseline and use feature-gated backends for hardware-specific kernels.
- Every performance change needs a repeatable benchmark with hardware/workload metadata.
- Run fmt, Clippy, targeted tests, and the relevant feature checks. Report failures honestly.
- Update `README.md`, `docs/`, and the feature compatibility matrix whenever a capability changes.
