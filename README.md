# Mist

Deterministic, single-model Rust + CUDA (`sm_120a`) inference engine specialized for **`Qwen4-35B-A3B`** on a single RTX 5090 (32 GiB VRAM) with host RAM for the FP8 Per-Layer Embedding (PLE) n-gram table and double-buffered pinned H2D staging.

## Principles

- **Single-model specialization:** Only `Qwen4-35B-A3B` (`RadixArk/Qwen4-35B-A3B-NVFP4`, BF16 dense/attention/hyper-connections + NVFP4 routed MoE experts + draft-only NVFP4 `lm_head` + host-RAM FP8 PLE table with double-buffered pinned staging).
- **Predictable latency & testability:** Deterministic sampling, exact lossless MTP (`k = 3`) speculative verification, and typed schema-validated inputs with zero string heuristics.
- **Static resource budgeting & startup SLA planning:** Pass `--active-slots N` (or omit to auto-solve the maximum SLA-compliant slot count); Mist solves an optimal bit-exact placement (`device`, `mapped_pinned_host` embeddings, or `dfloat11_static_bf16` static weights) against the interactive SLA (`>= 100 tok/s/user`, `>= 64k` context, `>= 16k` prompt, `>= 8,192` net unshared KV tokens/slot). Physically feasible counts outside the SLA start with a warning on stderr and in `/v1/capacity`; counts that cannot physically fit in device/host memory fail fast before loading weights. All static VRAM/host arenas are exported via `/v1/capacity`, `/v1/occupancy`, and `/v1/metrics`.
- **Single-purpose crates:** Each crate owns one concern and at most one `thiserror::Error` enum (`heisenberg H082`). `unsafe` is confined strictly to `mist_cuda_driver_api` (`heisenberg H016`).

## Usage

```bash
# Download pinned Qwen4-35B-A3B-NVFP4 checkpoint to HF cache
mist fetch qwen4-35b-a3b

# Serve OpenAI-compatible (/v1/models, /v1/chat/completions, /v1/completions),
# calibrated decision (/v1/systemone), and native (/v1/generate, /v1/capacity,
# /v1/occupancy, /v1/metrics, /v1/health) APIs
mist serve qwen4-35b-a3b --listen 127.0.0.1:8080

# Pin exact active slots (warns if outside SLA; fails fast only if physically impossible)
mist serve qwen4-35b-a3b --listen 127.0.0.1:8080 \
  --checkpoint-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --active-slots 32 \
  --decision-decode-window 3 \
  --max-decision-slots 4
```

### Chat API (`/v1/chat/completions`)

Defaults activate Qwen4's native thinking (`high`) with Qwen4's official sampling parameters locked per mode — unsupported or mismatched values are rejected immediately with HTTP `400`:

- **Trained `reasoning_effort` states:** `"none"` (disables thinking), `"low"`, `"high"` (default when omitted), `"xhigh"`. Untrained values (`"medium"`, `"minimal"`, `"max"`) are rejected.
- **Locked Qwen4 sampling parameters:** thinking uses `temperature = 1.0`, `top_p = 0.95`, `top_k = 20` (default budget `32,768` tokens); non-thinking uses `temperature = 0.7`, `top_p = 0.80`, `top_k = 20` (default budget `4,096` tokens). Omit them or pass matching values; pass `"seed"` for deterministic replay (omitted seeds advance a monotonic counter).
- **Compatibility:** incoming assistant turns accept `"reasoning_content"` or `"reasoning"` (conflicting values return HTTP `400`). `/v1/completions` and `/v1/generate` remain explicitly configurable (including greedy `temperature = 0.0`) for low-level logit fidelity and benchmarking.

### Decision API (`/v1/systemone`)

Defaults use `mode: "balanced"`, its held-out calibrated temperature (`2.8687`), and no thinking escalation:

```bash
curl -s http://127.0.0.1:8080/v1/systemone \
  -H 'content-type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "state": "Customer reports double billing on invoice #4412 after card retry.",
    "questions": [
      {
        "criterion": "Which queue should handle this ticket?",
        "options": ["Billing", "Technical Support", "Sales", "Abstain"]
      }
    ]
  }'
```

- **Modes (`"mode"`):** `"fast"` (1 pass, `T = 2.9045`), `"balanced"` (default, 2 canonical + reversed passes, `T = 2.8687`), `"invariant"` (`min(K, 6)` cyclic passes, `0.00%` cyclic flip for $K \le 6$, `T = 2.7130`).
- **Thinking escalation (`"escalate_below_confidence"`):** set a threshold in `0.0..=1.0` (e.g. `0.90`); questions with `confidence < threshold` automatically escalate to Qwen4 thinking mode on the same server and include an `"escalation": { "selected_option_index", "selected_option", "reasoning" }` object alongside the System-1 probabilities.
- **Extras:** pass multiple `"questions"` over one `"state"` for shared-prefix GDN+KV caching, `"option_scores"` for `"expected_option_score"`, or `"temperature"` to override default calibration.

### NixOS Service

Import `inputs.mist.nixosModules.default` and declare stateless, GPU-pinned instances under `services.mist.instances.<name>`:

```nix
services.mist.instances.gpu0 = {
  enable = true;
  checkpointDir = inputs.mist.packages.x86_64-linux.qwen4-35b-a3b-nvfp4;
  listenAddress = "127.0.0.1:8080";
  cudaDeviceIndex = 0;
  activeSlots = 32;
  decisionDecodeWindow = 3;
  maxDecisionSlots = 4;
};
```

Each instance runs with `Type=notify`, `DynamicUser=true`, `ProtectSystem=strict`, `IPAddressDeny=any`, and per-GPU `DeviceAllow` isolation.

## Benchmarks (Single RTX 5090, `RadixArk/Qwen4-35B-A3B-NVFP4`)

### Completion Benchmarks (Mist vs Real vLLM)

Streaming `/v1/completions` (`256 -> 128`, `seed = 42`) against `vllm/vllm-openai:qwen4` (`--engram-config '{"disk_offload": true}'`) on the same GPU:

| Concurrency | Mist tok/s | vLLM tok/s | Speedup | Mist p50 tok/s/user | vLLM p50 tok/s/user | Mist TTFT p50 | vLLM TTFT p50 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `299.8` | `160.8` | `1.86x` | `299.8` | `160.8` | `25.8 ms` | `53.3 ms` |
| `8` | `1,130.3` | `798.5` | `1.42x` | `151.1` | `99.6` | `87.0 ms` | `285.3 ms` |
| `16` | `1,708.3` | `1,328.2` | `1.29x` | `117.9` | `77.8` | `96.9 ms` | `291.6 ms` |
| `32` | `2,359.6` | `1,931.6` | `1.22x` | `85.1` | `59.7` | `224.1 ms` | `493.4 ms` |
| `64` | `3,211.2` | `1,906.0` | `1.68x` | `55.6` | `33.5` | `232.3 ms` | `2,368.6 ms` |

- **32-user RTX 5090 steady-state decode (`--active-slots 32`, FP32 GDN state, mapped-host embeddings, 1-pass warp-top-32 sampler, tiled HC kernels, bounded `2,048`-tok MTP KV ring):** **`102.9 tok/s/user`** (**`3,292.1 tok/s` aggregate**, **`150.4 ms`** median TTFT; **`1.70x`** aggregate and **`1.72x`** per-user vs vLLM `c = 32`'s `1,931.6 tok/s` / `59.7 tok/s/user`), with `376,000`-token max context and `8,640` guaranteed net unshared KV tokens/slot (`32` slots).
- **64-user RTX 5090 steady-state decode (`--active-slots 64`, outside-SLA warning, mapped-host embeddings, `5,415` unified pages / `2,176` net unshared KV tokens/slot):** **`74.7 tok/s/user`** p50 (**`4,772.5 tok/s` aggregate decode**, **`290.8 ms`** median TTFT; **`2.50x`** aggregate and **`2.23x`** per-user vs vLLM `c = 64`'s `1,906.0 tok/s` / `33.5 tok/s/user`); on `pi` `12k` shared + `1.5k` unique × `64` thinking users, **`42.6 tok/s/user`** p50 (**`1,363.3 tok/s`** wall aggregate, `7.30 s` p50 TTFT).
- **Real `pi` shared-prefix agent workload (`12k` shared + `1.5k` unique × `32` concurrent users, official thinking `T = 1.0, top_p = 0.95, top_k = 20`):** **`3.64 s`** p50 TTFT (**`6.07x`** faster than baseline) and **`1,175.5 tok/s`** aggregate (**`2.91x`** faster), with `100%` loop-free (`<= 2` periodic cycles, `p95` 16-gram repetition `<= 0.084`) and `100%` natural termination across the stability suite.
- **Mixed workload (`c = 16` completions + 2 concurrent `/v1/systemone` balanced workers):** `1,177.4 tok/s` completions (`81.8 tok/s/user`, `98.5 ms` TTFT p50) plus `3.06` balanced decisions/s simultaneously on the same RTX 5090.

### Decision Benchmarks (`/v1/systemone`, Zero-Shot Qwen4-35B-A3B vs Jev)

Live `/v1/systemone` (`balanced` mode, `0 B` extra weights, scalar temperature calibrated strictly on held-out dev data) vs published `Jev 1.13.0` and `kev 8B` baselines from [arXiv:2610.29052](https://arxiv.org/abs/2610.29052):

| Suite | n | Mist Acc | Jev 1.13.0 | kev 8B | vs Jev | Mist + Think | BSS | SmoothECE | AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `JevBench-Easy` | 48 | `100.0%` | — | — | — | — | `0.9985` | `0.0225` | — |
| `JevBench-Original` | 72 | `95.8%` | — | — | — | — | `0.9015` | `0.0820` | `0.961` |
| `JevBench-Hard` | 111 | `81.1%` | `73.0%` | `45.0%` | `+8.1 pp` | `94.6%` | `0.5486` | `0.0724` | `0.825` |
| `KEV-Transfer-v1` | 200 | `87.5%` | — | — | — | — | `0.7995` | `0.0342` | `0.910` |
| `KEV-Transfer-v2` | 200 | `72.5%` | — | — | — | — | `0.4609` | `0.0632` | `0.773` |
| `KEV-Hard-v1` | 200 | `66.5%` | — | — | — | — | `0.3784` | `0.0754` | `0.785` |

- **Additional quality metrics:** `KEV-Hard-v1` `Abstention F1 1.000`; `JevBench-Original` macro accuracy `97.6%`, `KEV-Transfer-v1` `93.0%`; permutation flip `0.000` (`JevBench-Easy`), `0.025` (`KEV-Transfer-v1`), `0.050` (`JevBench-Original`); LoRA-trained `arXiv:2610.29052` `Ours 35B-A3B` reference on `JevBench-Hard` is `79.3%` (exceeded zero-shot by Mist's `81.1%`).
- **Throughput & prefix-cache latency (`128`-tok state, 1Q × 4 options):** `fast` `56.0 ms` p50 (`35.0 req/s` at `c = 16`), `balanced` `74.5 ms` p50 (`27.8 req/s` at `c = 16`), `invariant` `116.0 ms` p50 (`12.5 req/s` at `c = 8`). Shared-prefix branching over a `2.5k`-token state yields a `4.27x` warm speedup (`347.9 ms` cold 4Q -> `81.5 ms` warm 2Q).

## Deterministic Autoscaling

Mist exports static pool sizes and SLA plan metadata at `/v1/capacity` (`active_slots`, `kv_page_count`, `kv_pages_per_recurrent_state`, `guaranteed_unshared_tokens_per_slot`, `served_context_tokens`, `max_prompt_tokens`, `predicted_decode_millitokens_per_second_per_slot`, `embedding_placement`, `weight_compression`, `mtp_draft_kv_window_tokens`, `sla_warning`) and live gauges at `/v1/occupancy` and `/v1/metrics` (`mist_admitted_generations`, `mist_queued_requests`, `mist_unreserved_sequence_slots`, `mist_unreserved_kv_pages`, `mist_evictable_kv_pages`, plus per-class `{completion,decision}` splits).

For each replica $i$, denote:
- $A_i$: `mist_admitted_generations`, $Q_i$: `mist_queued_requests`, $F_i$: `mist_unreserved_sequence_slots`
- $K$: `kv_page_count`, $P_{\mathrm{free},i}$: `mist_unreserved_kv_pages`, $P_{\mathrm{evict},i}$: `mist_evictable_kv_pages`

Slot capacity $S$ (pinned by `--active-slots`, e.g. $S = 32$ for a $\ge 100$ tok/s/user floor on RTX 5090) and pinned (non-evictable) KV pages $P_{\mathrm{pin},i}$ are:

```math
S = A_i + F_i, \qquad P_{\mathrm{pin},i} = K - (P_{\mathrm{free},i} + P_{\mathrm{evict},i})
```

Per-replica max-bottleneck pressure $U_i$:

```math
u_{\mathrm{slot},i} = \frac{A_i + Q_i}{S}, \qquad u_{\mathrm{kv},i} = \frac{P_{\mathrm{pin},i}}{K}, \qquad U_i = \max(u_{\mathrm{slot},i},\; u_{\mathrm{kv},i})
```

- $U_i \lt 1$: zero queueing (`mist_queued_requests == 0`); every active user stays above the `--active-slots` speed floor.
- $U_i \ge 1$: replica is saturated on slots or KV pages and requests are queueing.

Across $N$ replicas with target headroom $\tau \in (0, 1)$ (e.g. $\tau = 0.80$):

```math
N_{\mathrm{desired}} = \max\!\left( N_{\min},\; \left\lceil \frac{\sum_{i=1}^{N} (A_i + Q_i)}{\tau \cdot S} \right\rceil,\; \left\lceil \frac{\sum_{i=1}^{N} P_{\mathrm{pin},i}}{\tau \cdot K} \right\rceil \right)
```

- **Scale up:** when $N_{\mathrm{desired}} \gt N$ (or `mist_queued_requests > 0` persists past a short debounce window).
- **Scale down:** when $N_{\mathrm{desired}} \lt N$ for a cooldown window; stop routing new requests to the victim replica and drain cleanly via `SIGTERM` (`STOPPING=1`) until `admitted_generations == 0` and `queued_requests == 0`.

## Verification

All checks require Rust 1.100.0 (edition 2024), CUDA 13.2 (`sm_120a`), `heisenberg`, and `clang-tidy`:

```bash
make fmt.check
make clippy && make clippy.cuda
make heisenberg.check
make lint.cuda
make test && make test.cuda
nix flake check
```

Always run tests through `heisenberg` (`make test` / `make test.cuda`), never `cargo test`.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
