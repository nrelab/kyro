---
mode: agent
---

Perform an evidence-based gap audit of this Kyro repository.

1. Read `AGENTS.md`, `TODO.md`, `ROADMAP.md`, README, Cargo manifest, CI, deployment files, docs, and relevant Rust source.
2. Verify each README and roadmap feature claim against call sites and tests; do not count stubs or dead code as shipped functionality.
3. Inspect request lifecycle, KV block ownership, tokenizer/model/template compatibility, structured output, tool calling, security, observability, deployment, and GPU validation.
4. Classify findings P0–P3 with file/line evidence, impact, confidence, recommended fix, acceptance criteria, and dependencies.
5. Identify contradictions between documentation, tests, and implementation.
6. Produce a prioritized TODO and dependency-ordered roadmap.

Do not modify code during this audit. Do not invent execution or benchmark results. State what was not verified.
