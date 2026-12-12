# Mist

Deterministic, single-model Rust + CUDA (`sm_120a`) inference engine specialized for **`Qwen4-35B-A3B`** on a single RTX 5090 (32 GiB VRAM) with pinned host RAM for the FP8 Per-Layer Embedding (PLE) n-gram table.

## Principles

- **Single-model specialization:** Only `Qwen4-35B-A3B` (`RadixArk/Qwen4-35B-A3B-NVFP4`, BF16 dense/attention/hyper-connections + NVFP4 routed MoE experts + FP8 host-pinned PLE table).
- **Determinism & zero heuristics:** Bit-for-bit batch-invariant output across concurrency, chunked prefill, and prefix-cache replay. Behavior derives strictly from typed inputs, token IDs, and verified checkpoint schemas.
- **Static resource preallocation:** All VRAM pools (weights, 128K KV pages (`2,048 * 64` tokens), active + 10 snapshot recurrent state slots scaled to device VRAM, step workspace) and fixed-budget pinned host buffers (18.37 GiB FP8 PLE table + metadata/readout staging inside 20 GiB) are allocated once at startup and exported via `/v1/capacity`, `/v1/occupancy`, and `/v1/metrics`.
- **Single-purpose crates:** Each crate owns one concern and at most one `thiserror::Error` enum (`heisenberg H082`). `unsafe` is confined strictly to `mist_cuda_driver_api` (`heisenberg H016`).

## Usage

```bash
# Download pinned Qwen4-35B-A3B-NVFP4 checkpoint to HF cache
mist fetch qwen4-35b-a3b

# Serve OpenAI-compatible (/v1/models, /v1/chat/completions, /v1/completions) and native (/v1/generate, /v1/capacity, /v1/occupancy, /v1/metrics, /v1/health) APIs
mist serve qwen4-35b-a3b --listen 127.0.0.1:8080
```

## Verification

All checks require Rust 1.100.0 (edition 2024), CUDA 13.2 (`sm_120a`), `heisenberg`, and `clang-tidy`:

```bash
make fmt.check
make clippy && make clippy.cuda
make heisenberg.check
make lint.cuda
make test && make test.cuda
```

Always run tests through `heisenberg` (`make test` / `make test.cuda`), never `cargo test`.
