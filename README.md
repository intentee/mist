# Mist

Deterministic, single-model Rust + CUDA (`sm_120a`) inference engine specialized for **`Qwen4-35B-A3B`** on a single RTX 5090 (32 GiB VRAM) with host RAM for the FP8 Per-Layer Embedding (PLE) n-gram table and double-buffered pinned H2D staging.

## Principles

- **Single-model specialization:** Only `Qwen4-35B-A3B` (`RadixArk/Qwen4-35B-A3B-NVFP4`, BF16 dense/attention/hyper-connections + NVFP4 routed MoE experts + draft-only NVFP4 `lm_head` + host-RAM FP8 PLE table with double-buffered pinned staging).
- **Predictable latency & testability:** Deterministic sampling, exact lossless MTP (`k = 3`) speculative verification, and typed schema-validated inputs with zero string heuristics.
- **Static resource budgeting:** All VRAM arenas (weights, unified KV + recurrent-state pages, workspace, static headroom reserved for lazily captured per-bucket decode/verify/MTP-chain CUDA graphs) and fixed-budget host buffers (pageable FP8 PLE table + pinned ring-buffered staging) are sized once at startup and exported via `/v1/capacity`, `/v1/occupancy`, and `/v1/metrics`.
- **Single-purpose crates:** Each crate owns one concern and at most one `thiserror::Error` enum (`heisenberg H082`). `unsafe` is confined strictly to `mist_cuda_driver_api` (`heisenberg H016`).

## Usage

```bash
# Download pinned Qwen4-35B-A3B-NVFP4 checkpoint to HF cache
mist fetch qwen4-35b-a3b

# Serve OpenAI-compatible (/v1/models, /v1/chat/completions, /v1/completions)
# and native (/v1/generate, /v1/capacity, /v1/occupancy, /v1/metrics, /v1/health) APIs
mist serve qwen4-35b-a3b --listen 127.0.0.1:8080

# Cap per-GPU active slots to pin per-user decode SLO and convert freed slot memory into KV pages
mist serve qwen4-35b-a3b --listen 127.0.0.1:8080 --max-active-slots 16
```

## RTX 5090 SLO Knees & Scaling

Measured on a single RTX 5090 (`32 GiB` GDDR7, `1,792 GB/s`, lossless MTP `k = 3`):

- **`>= 200 tok/s/user` comfort zone:** `c = 1..4` (`254–351 tok/s/user` at `c = 1`, `227 tok/s/user` on `128/128` at `c = 4`).
- **`>= 100 tok/s/user` production SLO floor:** `c = 16` (`115–123 tok/s/user` p50, `103–111 tok/s/user` min, `1,531–1,769 tok/s` aggregate across `128/128` and `512`-token Rust code chat). Use `--max-active-slots 16` to enforce this knee per GPU and convert freed recurrent-state pages directly into KV cache.
- **Peak single-GPU throughput:** `3,841–4,244 tok/s` aggregate at `c = 64` (`70–71 tok/s/user`), `3,955 tok/s` at `c = 128`.
- **Multi-GPU Data Parallelism (DP):** Scale concurrent users at `>= 100 tok/s/user` linearly with independent replicas behind a router (e.g., `4× RTX 5090` with `--max-active-slots 16` serves `64` concurrent users at `>= 115 tok/s/user`, `> 7,000 tok/s` aggregate).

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
