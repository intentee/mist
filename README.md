<img width="100%" src="https://github.com/user-attachments/assets/496ff5fb-39e8-4950-a524-fd109959d67d" />

# Mist

**Run multiple agents on a single GPU.**

Mist is a high-throughput LLM inference server for local and production use. It’s optimized for parallel agents and can serve **completions and decisions at the same time using one copy of Qwen4**.

[Benchmarks](#benchmarks) · [Local](#running-agents-locally) · [Production](#serving-in-production) · [Installation](#install-and-run-mist) · [Why we built Mist](#why-we-built-mist)

## Benchmarks

[Run the benchmarks](https://github.com/intentee/mist-benchmarks) · [Results](https://github.com/intentee/mist-benchmarks/blob/fa2b4ae0520c24d27b5d391f9be5dbc58bb95704/study/RESULTS.md) · [Methodology](https://github.com/intentee/mist-benchmarks/blob/fa2b4ae0520c24d27b5d391f9be5dbc58bb95704/study/METHODS.md)

### How does Mist compare?

Basalt led in throughput at 1–16 concurrent clients. Mist led at 32 and 64. At 64, Mist generated **52% more tokens per second than Basalt** and **58% more than the faster of the two vLLM configurations**.

We tested Qwen4-35B-A3B on one RTX 5090 with 45–55 token prompts and 128-token replies. All three servers kept the n-gram table in RAM. With multi-token prediction (MTP), vLLM outpaced Mist at 1–8 clients.

The charts space client counts evenly. The tables include all seven measurements.

**Total output tokens per second · higher is better**

```mermaid
xychart-beta
    x-axis "Concurrent clients" [1, 2, 8, 16, 32, 64]
    y-axis "Output tokens/s" 0 --> 5000
    line "Mist" [295.486, 452.549, 1048.72, 2106.261, 3386.869, 4839.135]
    line "Basalt" [543.039, 866.969, 1769.823, 2503.43, 3088.019, 3180.113]
    line "vLLM" [162.163, 287.027, 912.716, 1592.538, 2636.826, 3068.476]
    line "vLLM + MTP" [356.856, 607.518, 1322.186, 1358.761, 1406.904, 1402.803]
```

<details>
<summary>Throughput by client count (tokens/s)</summary>

| Clients | Mist | Basalt | vLLM | vLLM + MTP |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 295.5 | **543.0** | 162.2 | 356.9 |
| 2 | 452.5 | **867.0** | 287.0 | 607.5 |
| 4 | 724.1 | **1,251.6** | 530.6 | 1,035.3 |
| 8 | 1,048.7 | **1,769.8** | 912.7 | 1,322.2 |
| 16 | 2,106.3 | **2,503.4** | 1,592.5 | 1,358.8 |
| 32 | **3,386.9** | 3,088.0 | 2,636.8 | 1,406.9 |
| 64 | **4,839.1** | 3,180.1 | 3,068.5 | 1,402.8 |

</details>

<details>
<summary>Median time to finish a request in ms · lower is better</summary>

```mermaid
xychart-beta
    x-axis "Concurrent clients" [1, 2, 8, 16, 32, 64]
    y-axis "Request time (ms)" 0 --> 6000
    line "Mist" [426.427, 563.946, 950.553, 910.762, 1132.526, 1577.249]
    line "Basalt" [231.711, 294.542, 534.906, 789.159, 1281.838, 2506.526]
    line "vLLM" [789.311, 889.747, 1123.304, 1295.046, 1545.295, 1863.522]
    line "vLLM + MTP" [346.001, 411.844, 558.934, 1197.07, 2711.818, 5508.76]
```

| Clients | Mist | Basalt | vLLM | vLLM + MTP |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 426.4 | **231.7** | 789.3 | 346.0 |
| 2 | 563.9 | **294.5** | 889.7 | 411.8 |
| 4 | 693.8 | **384.1** | 965.5 | 479.2 |
| 8 | 950.6 | **534.9** | 1,123.3 | 558.9 |
| 16 | 910.8 | **789.2** | 1,295.0 | 1,197.1 |
| 32 | **1,132.5** | 1,281.8 | 1,545.3 | 2,711.8 |
| 64 | **1,577.2** | 2,506.5 | 1,863.5 | 5,508.8 |

</details>

At 64 clients, Mist’s median request time was 1.58 s and median time to first text was 126.6 ms.

### How accurate are Mist’s decisions?

On the public JevBench-Hard questions, Mist got **109 of 111 correct** with Enhanced Thinking. We used a 90% confidence threshold and counted one failed review as wrong.

**Accuracy on public JevBench-Hard**

```mermaid
xychart-beta horizontal
    x-axis ["Mist · Enhanced Thinking", "Mist · Balanced", "Mist · Fast", "Jev 1.13.0"]
    y-axis "Accuracy (%)" 60 --> 100
    bar [98.2, 81.1, 76.6, 73.0]
```

<details>
<summary>Correct answers and accuracy</summary>

| System | Correct | Accuracy |
| --- | ---: | ---: |
| Mist Balanced with Enhanced Thinking | 109/111 | **98.2%** |
| Mist Balanced | 90/111 | 81.1% |
| Mist Fast | 85/111 | 76.6% |
| [Jev 1.13.0 (published)](https://arxiv.org/html/2610.29052v1#S7.T3) | 81/111 | 73.0% |

</details>

### How does Enhanced Thinking work?

Mist first scores the options with thinking off. If confidence falls below your threshold, Mist reuses the same Qwen4 weights to reason through the original question and evidence before choosing again.

### Can I serve decisions and completions together?

With 16 concurrent completions, Mist handled **3.06 decisions/s** while generating **1,177 tokens/s** on one RTX 5090. Adding decisions reduced streaming throughput by 31% in this [separate test with 256-token prompts](https://github.com/intentee/mist/blob/3944e8fe5556d91135cc9c8a9e020b2be9a3f3c2/README.md#completion-benchmarks-mist-vs-real-vllm).

## Running agents locally

Try running several subagents in parallel. You can monitor active and queued requests at `/v1/occupancy`.

### Pi

[Add Mist as a local provider](https://mist.intentee.com/#pi) in `~/.pi/agent/models.json`. Then use `/model` in Pi to select `qwen4-35b-a3b`.

![Pi’s model selector showing qwen4-35b-a3b from Mist](https://github.com/user-attachments/assets/f3b55e95-b2eb-4907-966a-ae892cdcb016)

### OpenCode

[Add Mist as a local provider](https://mist.intentee.com/#use-cases) in `opencode.jsonc`. Set `model` to `mist/qwen4-35b-a3b`.

![OpenCode with Mist selected and a prompt to run two Explore subagents in parallel](https://github.com/user-attachments/assets/b218cb25-52e8-423f-a0cd-e95bf2b26495)

## Serving in production

Run one Mist instance per GPU. At startup, Mist sets a memory budget and chooses how many requests to run at once. Set `--active-slots` to choose that limit yourself and `--max-decision-slots` to limit decisions while completions are active or waiting.

If the queue keeps growing, start another instance on a free GPU and add it to your load balancer. This works across servers, too.

Check configured limits at `/v1/capacity`. [Monitor capacity and queues with Prometheus](https://mist.intentee.com/#production)

## Install and run Mist

### Supported Hardware

We tested Mist with Qwen4-35B-A3B on a **GeForce RTX 5090** with 32 GB of VRAM and 30 GiB of usable system RAM.

The [published build](https://github.com/intentee/mist/tree/7009de55b5acebc7b22bbc52d251efbe75618c07) recognizes only the RTX 5090. Support for other Blackwell GPUs with compute capability 12.0 (`sm_120a`) is experimental in development builds.

Allow at least 24 GB of VRAM (32 GB recommended) and 21–22 GiB of available system RAM for the n-gram table and pinned buffers.

### Install with Cargo

Use Rust 1.100 and CUDA 13.2 with `nvcc` on your `PATH`.

```bash
git clone --recurse-submodules https://github.com/intentee/mist.git
cd mist
cargo install --locked --path mist_cli --features cuda
```

Download [Qwen4-35B-A3B NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and start Mist.

```bash
mist fetch qwen4-35b-a3b
mist serve qwen4-35b-a3b --listen 127.0.0.1:8080
```

### Run Mist as a NixOS service

Add `inputs.mist.url = "github:intentee/mist";` to your `flake.nix`. Include `mist` in the arguments to `outputs` and add this module to your host’s `modules` list.

```nix
{
  imports = [ mist.nixosModules.default ];

  services.mist.instances.gpu0 = {
    enable = true;
    checkpointDir = mist.packages.x86_64-linux.qwen4-35b-a3b-nvfp4;
    listenAddress = "127.0.0.1:8080";
    cudaDeviceIndex = 0;
    activeSlots = 16;
    maxDecisionSlots = 4;
  };
}
```

Give each instance its own GPU and port. From your flake directory, rebuild NixOS and check the service.

```bash
sudo nixos-rebuild switch --flake .
systemctl status mist-gpu0
```

### Connect your client

Connect your client to `http://127.0.0.1:8080/v1` and select `qwen4-35b-a3b`.

### Try both APIs with curl

#### Score a passage

In another terminal, ask Mist whether a passage answers a question.

```bash
curl http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "state": "Question: How do I cap concurrent requests? Passage: --active-slots sets the number of active requests per GPU.",
    "questions": [{
      "criterion": "Does the passage answer the question?",
      "options": ["Yes", "No"]
    }],
    "escalate_below_confidence": 0.9
  }'
```

Below 90% confidence, Qwen4 reconsiders the question. Use `escalation.selected_option` for the revised choice and `escalation.reasoning` for the explanation. If no review was requested, use `selected_option`. If you see `escalation_error`, the review failed.

#### Stream the answer

You can keep scoring other search results on the same server while this request runs.

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "reasoning_effort": "none",
    "stream": true,
    "seed": 42,
    "messages": [{
      "role": "user",
      "content": "The docs say --active-slots sets the number of active requests per GPU. How do I cap concurrent requests at 16?"
    }]
  }'
```

The chat API also supports tool calls and structured responses with JSON Schema.

## Why we built Mist

We wanted to run several agents on a single GPU, each exploring a different part of the same codebase. We built our own inference engine to control how those agents share GPU time and memory.

Made by [Intentee](https://intentee.com/), the company behind [Paddler](https://paddler.intentee.com/).

[About Mist](https://mist.intentee.com/#about) · [Report an issue](https://github.com/intentee/mist/issues) · [Contributing](CONTRIBUTING.md) · [Apache License 2.0](LICENSE)
