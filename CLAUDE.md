# Project Context

`mist` is a single-model, deterministic, high-concurrency Rust + CUDA (`sm_120a`) inference engine for `Qwen4-35B-A3B` on a single RTX 5090 with pinned host RAM for the PLE n-gram table.

## Engineering Invariants

- **Language & linting:** Rust (edition 2024, `rustc 1.100.0`) and CUDA C++ (`sm_120a`, CUDA 13.2) only. Every change must pass `make fmt.check`, `make clippy`, `make clippy.cuda`, `make heisenberg.check`, `make lint.cuda`, `make test`, and `make test.cuda` (100% production coverage under `heisenberg`).
- **Single-purpose crates:** Every crate owns one concern and one `thiserror::Error` enum (`heisenberg H082`). `unsafe` is confined strictly to `mist_cuda_driver_api` (`heisenberg H016`).
- **Determinism & zero heuristics:** Bit-for-bit batch-invariant output regardless of concurrent batching or preemption. No string heuristics or silent fallbacks; all behavior follows from typed inputs, token IDs, and verified file schemas.
- **Objective resource measurability:** All GPU VRAM and pinned Host RAM are statically budgeted at startup and exported via `/v1/capacity`, `/v1/occupancy`, and `/v1/metrics`.
- **Single computation:** Never compute, parse, or infer the same data twice over the engine lifecycle.
- **Zero leaks & no spawned test binaries:** Strict RAII cleanup on all error paths; tests run in-process except CLI `main` and signal tests.
