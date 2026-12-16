# Mist

**Run multiple agents on a single GPU.**

Mist is a high-throughput, deterministic Rust + CUDA (`sm_120a`) inference server for **`Qwen4-35B-A3B`**, built by [Intentee](https://intentee.com/) for parallel coding agents and production serving. It batches concurrent requests on one Blackwell GPU and can serve streaming completions and calibrated decisions at the same time from a single copy of the model.

Website & live benchmark charts: **[mist.intentee.com](https://mist.intentee.com/)**

## Principles

- **Specialized for one model:** Built exclusively for `Qwen4-35B-A3B` (`RadixArk/Qwen4-35B-A3B-NVFP4`) on Blackwell GPUs (`sm_120a`). Active weights stay in VRAM while the n-gram embedding table (~19.1 GiB) lives in host RAM.
- **Fast and deterministic:** Reproducible sampling via `seed`, lossless multi-token prediction (MTP `k = 3`, drafting 3 tokens ahead and verifying against the model), shared-prefix caching, and strict request validation.
- **Predictable per-GPU capacity:** At startup, Mist budgets VRAM and host RAM for your `--active-slots` target (or solves the maximum SLA-compliant slot count automatically). Counts that cannot fit in memory fail fast before loading weights; physically feasible counts outside the interactive SLA (`>= 100 tok/s/user`, `>= 64k` context, `>= 16k` prompt, `>= 8,192` unshared KV tokens/slot) start with a warning.
- **Completions and decisions together:** Serve streaming chat, tool calls, JSON Schema structured outputs, and calibrated multiple-choice decisions simultaneously from one loaded model, with slot isolation via `--max-decision-slots`.

## Supported Hardware

GeForce RTX 50 Series (`5090`, `5080`, `5070 Ti`, `5070`, `5060 Ti`, `5060`, `5050`) and RTX PRO Blackwell (`6000`, `5500`, `5000`, `4500`, `4000`, `2000`).

Benchmarks below were measured on a single RTX 5090 (32 GiB VRAM) with 30 GiB usable system RAM.

## Getting Started

Requires Rust 1.100 and CUDA 13.2 with `nvcc` on `PATH` (or Nix with flakes enabled via `nix build`).

```bash
git clone --recurse-submodules https://github.com/intentee/mist.git
cd mist
cargo install --locked --path mist_cli --features cuda

# Download the pinned Qwen4-35B-A3B-NVFP4 checkpoint to the Hugging Face cache
mist fetch qwen4-35b-a3b

# Start the server (OpenAI-compatible, decision, and operational APIs)
mist serve qwen4-35b-a3b --listen 127.0.0.1:8080
```

Connect any OpenAI-compatible client (such as Pi or OpenCode) to `http://127.0.0.1:8080/v1` and select `qwen4-35b-a3b`.

To pin concurrency and reserve headroom for completions during mixed workloads:

```bash
mist serve qwen4-35b-a3b \
  --listen 127.0.0.1:8080 \
  --checkpoint-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --active-slots 32 \
  --decision-decode-window 3 \
  --max-decision-slots 4
```

### Chat & Completions API (`/v1/chat/completions`, `/v1/completions`)

Supports streaming, tool calls, JSON Schema structured outputs, and deterministic replay via `"seed"`.

- **Thinking mode (`"reasoning_effort"`):** defaults to `"high"`; supported values are `"none"`, `"low"`, `"high"`, and `"xhigh"`.
- **Official Qwen4 sampling parameters:** thinking uses `temperature = 1.0`, `top_p = 0.95`, `top_k = 20` (`32,768` default token budget); non-thinking uses `temperature = 0.7`, `top_p = 0.80`, `top_k = 20` (`4,096` default token budget). Mismatched values on `/v1/chat/completions` return HTTP `400`.
- **Compatibility:** incoming assistant turns accept `"reasoning_content"` or `"reasoning"`. For custom sampling (including greedy `temperature = 0.0`), use `/v1/completions` or `/v1/generate`.

### Decision API (`/v1/systemone`)

Scores multiple-choice options with calibrated probabilities using the same loaded model (`0 B` extra weights):

```bash
curl -s http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "state": "Customer reports double billing on invoice #4412 after card retry.",
    "questions": [
      {
        "criterion": "Which queue should handle this ticket?",
        "options": ["Billing", "Technical Support", "Sales", "Abstain"]
      }
    ],
    "escalate_below_confidence": 0.9
  }'
```

- **Modes (`"mode"`):** `"fast"` (1 pass, `T = 2.9045`), `"balanced"` (default, 2 forward + reversed passes, `T = 2.8687`), `"invariant"` (`min(K, 6)` cyclic passes for `0.00%` cyclic flip when `K <= 6`, `T = 2.7130`).
- **Enhanced Thinking (`"escalate_below_confidence"`):** if the top option's confidence falls below your `0.0..=1.0` threshold, Mist takes a second pass in Qwen4 thinking mode on the same server and returns the chosen option alongside its reasoning. Omit the threshold to skip the second pass.
- **Shared-prefix batching:** send multiple `"questions"` over one `"state"` to reuse the cached context across questions. Also supports `"option_scores"` and custom `"temperature"`.

### NixOS Service

Import `inputs.mist.nixosModules.default` and declare one instance per GPU under `services.mist.instances.<name>`:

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

Each instance runs as a hardened systemd service (`Type=notify`, `DynamicUser=true`, `ProtectSystem=strict`, loopback-only by default, and per-GPU `DeviceAllow`).

## Benchmarks (Single RTX 5090, `Qwen4-35B-A3B`)

### Streaming Throughput (Mist vs Basalt vs vLLM)

Same 45–55 token prompts, 128 streamed output tokens per reply, median of three runs on one RTX 5090 (one server at a time, 64 slots configured on all three). Mist (`fcbb01f2`) and vLLM (`f247de72b`) used `RadixArk/Qwen4-35B-A3B-NVFP4`; Basalt `0.8.0` used `jesdga/Qwen4-35B-A3B-Basalt` with an INT8 cache. Mist and Basalt kept the n-gram table in RAM; vLLM offloaded it to disk. (For interactive use, Mist recommends up to 33 slots on this GPU.)

| Clients | Mist tok/s | Basalt tok/s | vLLM tok/s | Mist req | Basalt req | vLLM req | Mist TTFT | Basalt TTFT | vLLM TTFT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `295.2` | **`543.0`** | `161.9` | `427.4 ms` | **`231.7 ms`** | `791.1 ms` | **`19.8 ms`** | `73.5 ms` | `24.4 ms` |
| `2` | `452.9` | **`867.0`** | `273.9` | `564.0 ms` | **`294.5 ms`** | `934.3 ms` | **`38.1 ms`** | `78.1 ms` | `44.2 ms` |
| `4` | `724.0` | **`1,251.6`** | `501.7` | `699.7 ms` | **`384.1 ms`** | `1,014.7 ms` | **`49.7 ms`** | `110.7 ms` | `84.8 ms` |
| `8` | `1,058.1` | **`1,769.8`** | `867.4` | `939.4 ms` | **`534.9 ms`** | `1,183.4 ms` | **`62.1 ms`** | `148.4 ms` | `89.0 ms` |
| `16` | `2,058.7` | **`2,503.4`** | `1,445.4` | `927.5 ms` | **`789.2 ms`** | `1,413.6 ms` | **`84.0 ms`** | `288.0 ms` | `99.5 ms` |
| `32` | **`3,416.1`** | `3,088.0` | `2,452.2` | **`1,132.9 ms`** | `1,281.8 ms` | `1,645.8 ms` | **`101.1 ms`** | `533.4 ms` | `124.2 ms` |
| `64` | **`4,839.7`** | `3,180.1` | `2,748.7` | **`1,578.9 ms`** | `2,506.5 ms` | `2,063.8 ms` | **`127.4 ms`** | `1,101.3 ms` | `210.2 ms` |

Basalt led at 1–16 concurrent clients on total throughput; Mist led at 32 and 64 — generating **52% more tokens/s than Basalt** and **76% more than vLLM** at 64 clients — while maintaining the lowest median time to first token across every concurrency level. Raw measurements are published on [mist.intentee.com](https://mist.intentee.com/#benchmarks).

### Agent, Steady-State & Mixed Workloads

- **32-user steady-state decode (`--active-slots 32`, `fcbb01f2`):** **`102.9 tok/s/user`** (**`3,292.1 tok/s` aggregate**, **`150.4 ms`** median TTFT), with `376,000`-token max context and `8,640` guaranteed unshared KV tokens/slot.
- **64-user steady-state decode (`--active-slots 64`, outside-SLA warning, `fcbb01f2`):** **`74.7 tok/s/user`** p50 (**`4,772.5 tok/s` aggregate**, **`290.8 ms`** median TTFT).
- **Shared-prefix coding agent workload (`12k` shared + `1.5k` unique tokens × `32` concurrent thinking users, `T = 1.0, top_p = 0.95, top_k = 20`):** **`3.64 s`** p50 TTFT (**`6.07x`** faster than baseline) and **`1,175.5 tok/s`** aggregate (**`2.91x`** faster), with `100%` loop-free output (`<= 2` periodic cycles, `p95` 16-gram repetition `<= 0.084`) and `100%` natural termination. At `64` users: **`42.6 tok/s/user`** p50 (**`1,363.3 tok/s`** aggregate, `7.30 s` p50 TTFT).
- **Mixed completions + decisions (`16` streaming completions + `2` concurrent `/v1/systemone` balanced workers, `256 -> 128`, `3944e8fe`):** **`1,177.4 tok/s`** completions (`81.8 tok/s/user`, `98.5 ms` TTFT p50) alongside **`3.06` decisions/s** on the same GPU (31% lower completion throughput vs `1,708.3 tok/s` completions-only).

<details>
<summary>Earlier 256-token prompt test (Mist <code>3944e8fe</code> vs vLLM)</summary>

Streaming `/v1/completions` (`256 -> 128`, `seed = 42`) on `RadixArk/Qwen4-35B-A3B-NVFP4` against `vllm/vllm-openai:qwen4` (`--engram-config '{"disk_offload": true}'`):

| Concurrency | Mist tok/s | vLLM tok/s | Speedup | Mist p50 tok/s/user | vLLM p50 tok/s/user | Mist TTFT p50 | vLLM TTFT p50 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `299.8` | `160.8` | `1.86x` | `299.8` | `160.8` | `25.8 ms` | `53.3 ms` |
| `8` | `1,130.3` | `798.5` | `1.42x` | `151.1` | `99.6` | `87.0 ms` | `285.3 ms` |
| `16` | `1,708.3` | `1,328.2` | `1.29x` | `117.9` | `77.8` | `96.9 ms` | `291.6 ms` |
| `32` | `2,359.6` | `1,931.6` | `1.22x` | `85.1` | `59.7` | `224.1 ms` | `493.4 ms` |
| `64` | `3,211.2` | `1,906.0` | `1.68x` | `55.6` | `33.5` | `232.3 ms` | `2,368.6 ms` |

</details>

### Decision Benchmarks (`/v1/systemone`, Zero-Shot Qwen4-35B-A3B vs Jev)

Live `/v1/systemone` (`balanced` mode, `0 B` extra weights, scalar temperature calibrated strictly on held-out dev data) compared against published `Jev 1.13.0` and `kev 8B` baselines from [arXiv:2610.29052](https://arxiv.org/abs/2610.29052):

| Suite | n | Mist Acc | Jev 1.13.0 | kev 8B | vs Jev | Mist + Think | BSS | SmoothECE | AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `JevBench-Easy` | 48 | `100.0%` | — | — | — | — | `0.9985` | `0.0225` | — |
| `JevBench-Original` | 72 | `95.8%` | — | — | — | — | `0.9015` | `0.0820` | `0.961` |
| `JevBench-Hard` | 111 | `81.1%` | `73.0%` | `45.0%` | `+8.1 pp` | `98.2%` | `0.5486` | `0.0724` | `0.825` |
| `KEV-Transfer-v1` | 200 | `87.5%` | — | — | — | — | `0.7995` | `0.0342` | `0.910` |
| `KEV-Transfer-v2` | 200 | `72.5%` | — | — | — | — | `0.4609` | `0.0632` | `0.773` |
| `KEV-Hard-v1` | 200 | `66.5%` | — | — | — | — | `0.3784` | `0.0754` | `0.785` |

- **Enhanced Thinking on `JevBench-Hard` (`escalate_below_confidence = 0.90`):** **109 / 111 (`98.2%`)** correct — Mist answered 43 questions in a single pass (43/43 right) and escalated the remaining 68 to a second pass (66/68 right, with 1 failed request counted as incorrect).
- **Additional quality metrics:** `KEV-Hard-v1` `Abstention F1 1.000`; `JevBench-Original` macro accuracy `97.6%`, `KEV-Transfer-v1` `93.0%`; permutation flip `0.000` (`JevBench-Easy`), `0.025` (`KEV-Transfer-v1`), `0.050` (`JevBench-Original`); Mist's zero-shot `81.1%` on `JevBench-Hard` exceeds the LoRA-trained `Ours 35B-A3B` reference (`79.3%`) in `arXiv:2610.29052`.
- **Throughput & prefix-cache latency (`128`-tok state, 1Q × 4 options):** `fast` `56.0 ms` p50 (`35.0 req/s` at `c = 16`), `balanced` `74.5 ms` p50 (`27.8 req/s` at `c = 16`), `invariant` `116.0 ms` p50 (`12.5 req/s` at `c = 8`). Shared-prefix branching over a `2.5k`-token state gives a `4.27x` warm speedup (`347.9 ms` cold 4Q -> `81.5 ms` warm 2Q).

## Metrics & Scaling

Run one Mist instance per GPU behind your load balancer and inspect its capacity and live queue metrics directly:

- **`/v1/capacity`** — static limits computed at startup: configured `active_slots`, total `kv_page_count`, max context and prompt lengths, guaranteed unshared KV tokens per slot, and any `sla_warning`.
- **`/v1/occupancy` & `/v1/metrics`** — live JSON and Prometheus gauges (also split by `{completion,decision}`):
  - `mist_admitted_generations` — requests currently running on the GPU.
  - `mist_queued_requests` — requests waiting for a slot or KV cache pages (plus `mist_queued_completion_requests` and `mist_queued_decision_requests`).
  - `mist_unreserved_sequence_slots` — free concurrency slots.
  - `mist_unreserved_kv_pages` — free KV cache pages.
  - `mist_evictable_kv_pages` — cached prefix pages that can be reclaimed immediately for new requests.

**Scaling in practice:**
- **Scale up** when `mist_queued_requests > 0` persists, or when active slots or pinned (non-evictable) KV pages approach your headroom threshold (e.g. `80%`). Start another instance on a free GPU and add it to your load balancer.
- **Scale down** when utilization stays comfortably below target: stop routing new traffic to the instance and send `SIGTERM` so it drains in-flight requests cleanly until admitted and queued counts reach zero.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
