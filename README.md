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

We validated and tuned Mist on a **GeForce RTX 5090** (32 GB VRAM) with 30 GiB of usable system RAM. All benchmarks below use this GPU. The published build at [7009de55](https://github.com/intentee/mist/tree/7009de55b5acebc7b22bbc52d251efbe75618c07) recognizes only the RTX 5090.

**Experimental hardware support.** Development builds with hardware probing estimate capacity for other compute capability 12.0 (`sm_120a`) Blackwell GPUs using VRAM, memory bandwidth and SM count. These GPUs remain unverified.

For Qwen4-35B-A3B, plan for at least 24 GB VRAM (32 GB recommended) and about 21–22 GiB of available host RAM for the n-gram table and pinned buffers. Cards with 16 GB VRAM or less cannot fit the model. Configurations that fit but fall below the interactive SLA start with a warning.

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

- **Modes (`"mode"`):** `"fast"` (1 pass, `T = 2.9045`), `"balanced"` (default, original and reversed option orders, `T = 2.8687`), `"invariant"` (`min(K, 6)` cyclic passes for `0.00%` cyclic flip when `K <= 6`, `T = 2.7130`).
- **Enhanced Thinking** uses the same Qwen4 weights that serve completions. Set `escalate_below_confidence` to a number from 0 to 1 to enable it. Omit the field to use option scores alone.
- **Shared-prefix batching:** send multiple `"questions"` over one `"state"` to reuse the cached context across questions. Also supports `"option_scores"` and custom `"temperature"`.

#### How Enhanced Thinking works

Mist first scores the option labels with thinking disabled. If the highest calibrated probability falls below your threshold, Mist sends the original evidence, question and options through Qwen4 again with high reasoning effort. Qwen4 generates reasoning tokens before choosing a label. This uses Qwen4’s built-in reasoning ability. It costs extra inference time on those questions and requires no additional weights or training.

Both stages use the same loaded [RadixArk Qwen4 NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4). The decision API keeps the initial choice and probabilities. For each decision, use `escalation.selected_option` when present and `selected_option` otherwise. The explanation is in `escalation.reasoning`. The benchmark build allows up to 4,096 generated tokens for this step.

Check the HTTP status first. The benchmark build returned HTTP 500 on an invalid final label. Development builds with `escalation_error` can preserve the initial decision when the closing pass fails. Treat that field as a failed review.

For example, on [a public rounding question](https://github.com/fstandhartinger/jevbench/blob/609a664e81f46e03731600bd7bd9f1b7a61257c5/datasets/public/hard.jsonl#L80), Mist initially accepted 23.225 m² as the rounded value of 23.22576 m². Its 89.46% confidence fell below the 90% threshold. Enhanced Thinking rejected the answer. The correct value to three decimal places is 23.226 m².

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

[Results](https://github.com/intentee/mist-benchmarks/blob/fa2b4ae0520c24d27b5d391f9be5dbc58bb95704/study/RESULTS.md#streaming-completions--original) · [Methods](https://github.com/intentee/mist-benchmarks/blob/fa2b4ae0520c24d27b5d391f9be5dbc58bb95704/study/METHODS.md#serving-setup) · [Run the benchmarks](https://github.com/intentee/mist-benchmarks)

### Streaming throughput (output tokens/s)

Basalt led at 1–16 clients. Mist led at 32 and 64. At 64, Mist generated **52% more tokens/s than Basalt** and **58% more than the faster vLLM configuration**. With multi-token prediction (MTP), vLLM led Mist at 1–8 clients.

| Clients | Mist | Basalt | vLLM | vLLM + MTP |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 295.5 | **543.0** | 162.2 | 356.9 |
| 2 | 452.5 | **867.0** | 287.0 | 607.5 |
| 4 | 724.1 | **1,251.6** | 530.6 | 1,035.3 |
| 8 | 1,048.7 | **1,769.8** | 912.7 | 1,322.2 |
| 16 | 2,106.3 | **2,503.4** | 1,592.5 | 1,358.8 |
| 32 | **3,386.9** | 3,088.0 | 2,636.8 | 1,406.9 |
| 64 | **4,839.1** | 3,180.1 | 3,068.5 | 1,402.8 |

All three servers kept the n-gram table in RAM. We report median throughput over three trials after warmup, including queueing. Each client sent two 45–55 token prompts in sequence and received 128 tokens per reply at temperature zero. We did not measure coding task success.

<details>
<summary>Request time and time to first text</summary>

Median request time in milliseconds, including queueing

| Clients | Mist | Basalt | vLLM | vLLM + MTP |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 426.4 | **231.7** | 789.3 | 346.0 |
| 2 | 563.9 | **294.5** | 889.7 | 411.8 |
| 4 | 693.8 | **384.1** | 965.5 | 479.2 |
| 8 | 950.6 | **534.9** | 1,123.3 | 558.9 |
| 16 | 910.8 | **789.2** | 1,295.0 | 1,197.1 |
| 32 | **1,132.5** | 1,281.8 | 1,545.3 | 2,711.8 |
| 64 | **1,577.2** | 2,506.5 | 1,863.5 | 5,508.8 |

Median time to first nonempty streamed text in milliseconds

| Clients | Mist | Basalt | vLLM | vLLM + MTP |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 41.4 | 73.5 | **32.7** | 35.0 |
| 2 | 48.9 | 78.1 | 41.9 | **37.2** |
| 4 | 51.3 | 110.7 | 76.6 | **46.8** |
| 8 | 61.5 | 148.4 | 75.9 | **58.7** |
| 16 | **75.4** | 288.0 | 81.1 | 690.5 |
| 32 | 95.0 | 533.4 | **94.0** | 2,212.6 |
| 64 | **126.6** | 1,101.3 | 155.4 | 5,008.7 |

</details>

<details>
<summary>Server configurations and reproducibility</summary>

- Mist (`fcbb01f2`) and vLLM (`f247de72b`) used the same RadixArk NVFP4 checkpoint and kept the n-gram table in system RAM. We disabled disk offloading in both vLLM runs. Mist and vLLM + MTP used up to three draft tokens and NVFP4 draft heads. The vLLM column shows speculative decoding disabled.
- Basalt 0.8.0 used its own NVFP4 pack, DFlash 2, an INT8 cache and the n-gram table in RAM. We retained its earlier measurements on the same GPU.
- All servers had a limit of 64 concurrent requests. At 64 clients, we observed 44 requests running at once on vLLM without MTP and six with MTP. Mist admitted all 64, above its recommended limit of 33 for interactive use.

In eight further trials with fresh filenames, Mist produced 4,820.7 tokens/s at 64 clients and the faster vLLM configuration produced 3,030.5 (+59.1% for Mist). At 32 clients the difference was +27.8%. vLLM with MTP led Mist at 1 to 8 clients in both tests.

[Interactive charts](https://mist.intentee.com/#benchmarks) · [Repeat results](https://github.com/intentee/mist-benchmarks/blob/fa2b4ae0520c24d27b5d391f9be5dbc58bb95704/study/RESULTS.md#streaming-completions--repeat) · [Raw data](https://github.com/intentee/mist-benchmarks/tree/fa2b4ae0520c24d27b5d391f9be5dbc58bb95704/study/raw)

</details>

### Earlier workloads

The [steady-state and coding agent tests](https://github.com/intentee/mist/blob/080bdeed403936465d17cf9b7ee4df84650977f3/README.md#agent-steady-state--mixed-workloads) and [256-token prompt tests](https://github.com/intentee/mist/blob/3944e8fe5556d91135cc9c8a9e020b2be9a3f3c2/README.md#completion-benchmarks-mist-vs-real-vllm) predate the study. Their raw trials are outside the archive.

- **Mixed completions + decisions (`16` streaming completions + `2` concurrent `/v1/systemone` balanced workers, `256 -> 128`, `3944e8fe`):** **`1,177.4 tok/s`** completions (`81.8 tok/s/user`, `98.5 ms` TTFT p50) alongside **`3.06` decisions/s** on the same GPU (31% lower completion throughput vs `1,708.3 tok/s` completions-only).

<details>
<summary>Earlier 256-token prompt test with vLLM disk offloading (Mist <code>3944e8fe</code> vs vLLM)</summary>

Streaming `/v1/completions` (`256 -> 128`, `seed = 42`) on `RadixArk/Qwen4-35B-A3B-NVFP4` against `vllm/vllm-openai:qwen4` (`--engram-config '{"disk_offload": true}'`):

| Concurrency | Mist tok/s | vLLM tok/s | Speedup | Mist p50 tok/s/user | vLLM p50 tok/s/user | Mist TTFT p50 | vLLM TTFT p50 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `299.8` | `160.8` | `1.86x` | `299.8` | `160.8` | `25.8 ms` | `53.3 ms` |
| `8` | `1,130.3` | `798.5` | `1.42x` | `151.1` | `99.6` | `87.0 ms` | `285.3 ms` |
| `16` | `1,708.3` | `1,328.2` | `1.29x` | `117.9` | `77.8` | `96.9 ms` | `291.6 ms` |
| `32` | `2,359.6` | `1,931.6` | `1.22x` | `85.1` | `59.7` | `224.1 ms` | `493.4 ms` |
| `64` | `3,211.2` | `1,906.0` | `1.68x` | `55.6` | `33.5` | `232.3 ms` | `2,368.6 ms` |

</details>

### Decision Benchmarks (`/v1/systemone`)

We compared Mist with [Jev 1.13.0’s published outcomes](https://github.com/fstandhartinger/jevbench/blob/609a664e81f46e03731600bd7bd9f1b7a61257c5/results/v1.2/jevbench-v1.2-per-task.json) on the same [111 public JevBench-Hard questions](https://github.com/fstandhartinger/jevbench/blob/609a664e81f46e03731600bd7bd9f1b7a61257c5/datasets/public/hard.jsonl). We did not rerun Jev or evaluate the 109 nonpublic questions. The methods used different amounts of computation.

| System | Correct | Accuracy |
| --- | ---: | ---: |
| Mist Balanced with Enhanced Thinking | 109/111 | **98.2%** |
| Mist Balanced | 90/111 | 81.1% |
| Mist Fast | 85/111 | 76.6% |
| Jev 1.13.0 | 81/111 | 73.0% |

At a 90% threshold, all 43 direct answers were correct. Of 68 escalations, 21 corrected an error, 45 stayed correct, one regressed and one failed. We counted the failure as wrong. Repeating Balanced and Enhanced Thinking reproduced every final choice and the failure. Fast ran once.

Only Enhanced Thinking reached the 5% significance threshold in exploratory paired tests after Bonferroni correction. We did not compare cost or latency with Jev.

[Decision results](https://github.com/intentee/mist-benchmarks/blob/fa2b4ae0520c24d27b5d391f9be5dbc58bb95704/study/RESULTS.md#public-jevbench-hard) · [Scoring and statistical limits](https://github.com/intentee/mist-benchmarks/blob/fa2b4ae0520c24d27b5d391f9be5dbc58bb95704/study/METHODS.md#decision-accuracy)

On these 111 questions, Balanced scored 0.5486 Brier skill, 0.0724 SmoothECE and 0.825 error-detection AUROC. [Earlier evaluation suites and latency tests](https://github.com/intentee/mist/blob/080bdeed403936465d17cf9b7ee4df84650977f3/README.md#decision-benchmarks-v1systemone-zero-shot-qwen4-35b-a3b-vs-jev) are separate from this study.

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
