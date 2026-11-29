---
mode: agent
---

Implement exactly one task from `TODO.md`.

Inputs:
- Task ID: <KYRO-NNN>
- Scope/constraints: <optional>

Workflow:
1. Read `AGENTS.md`, task entry, related audit finding, target-state architecture, and source.
2. Confirm the task is still valid on the current commit. If already fixed, provide evidence and stop rather than duplicate work.
3. Write regression tests for the required behavior and failure modes.
4. Implement the smallest safe change that preserves existing contracts.
5. Run fmt, Clippy, targeted tests, broader tests, and relevant feature/platform checks.
6. Update docs and feature status. Add benchmark evidence for performance-sensitive changes.
7. Summarize changed files, tests/commands/results, compatibility risks, and follow-up tasks.

Never mark unsupported features as implemented. Never suppress a failing test to make CI green.
