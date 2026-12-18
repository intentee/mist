# Mist

**Run multiple agents on a single GPU.**

Mist is a high-throughput LLM inference server for local and production use. It’s optimized for parallel agents and can serve **completions and decisions at the same time using one copy of Qwen4**.

[Get started](#install-and-run-mist) · [NixOS](#run-mist-as-a-nixos-service) · [Benchmarks](#benchmarks) · [Try both APIs](#try-both-apis-with-curl) · [Pi](#pi) · [OpenCode](#opencode) · [Production](#serving-in-production)

## Install and run Mist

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

## Supported Hardware

We tested Mist with Qwen4-35B-A3B on a **GeForce RTX 5090** with 32 GB of VRAM and 30 GiB of usable system RAM.

The [published build](https://github.com/intentee/mist/tree/7009de55b5acebc7b22bbc52d251efbe75618c07) recognizes only the RTX 5090. Support for other Blackwell GPUs with compute capability 12.0 (`sm_120a`) is experimental in development builds.

Allow at least 24 GB of VRAM (32 GB recommended) and 21–22 GiB of available system RAM for the n-gram table and pinned buffers.

## Benchmarks

[Run the benchmarks](https://github.com/intentee/mist-benchmarks) · [Results](https://github.com/intentee/mist-benchmarks/blob/fa2b4ae0520c24d27b5d391f9be5dbc58bb95704/study/RESULTS.md) · [Methodology](https://github.com/intentee/mist-benchmarks/blob/fa2b4ae0520c24d27b5d391f9be5dbc58bb95704/study/METHODS.md) · [Interactive charts](https://mist.intentee.com/#benchmarks)

### Can I serve decisions and completions together?

With 16 concurrent completions, Mist handled **3.06 decisions/s** while generating **1,177 tokens/s** on one RTX 5090. Adding decisions reduced streaming throughput by 31% in this [separate test with 256-token prompts](https://github.com/intentee/mist/blob/3944e8fe5556d91135cc9c8a9e020b2be9a3f3c2/README.md#completion-benchmarks-mist-vs-real-vllm).

### How does Mist compare?

Basalt led in throughput at 1–16 concurrent clients. Mist led at 32 and 64. At 64, Mist generated **52% more tokens per second than Basalt** and **58% more than the faster of the two vLLM configurations**.

We tested Qwen4-35B-A3B on one RTX 5090 with 45–55 token prompts and 128-token replies. All three servers kept the n-gram table in RAM. With multi-token prediction (MTP), vLLM outpaced Mist at 1–8 clients.

**Streaming completions · Median total output tokens/s**

| Clients | Mist | Basalt | vLLM | vLLM + MTP |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 295.5 | **543.0** | 162.2 | 356.9 |
| 2 | 452.5 | **867.0** | 287.0 | 607.5 |
| 4 | 724.1 | **1,251.6** | 530.6 | 1,035.3 |
| 8 | 1,048.7 | **1,769.8** | 912.7 | 1,322.2 |
| 16 | 2,106.3 | **2,503.4** | 1,592.5 | 1,358.8 |
| 32 | **3,386.9** | 3,088.0 | 2,636.8 | 1,406.9 |
| 64 | **4,839.1** | 3,180.1 | 3,068.5 | 1,402.8 |

At 64 clients, Mist’s median request time was 1.58 s and median time to first text was 126.6 ms.

### How accurate are Mist’s decisions?

On the public JevBench-Hard questions, Mist got **109 of 111 correct** with Enhanced Thinking. We used a 90% confidence threshold and counted one failed review as wrong.

| System | Correct | Accuracy |
| --- | ---: | ---: |
| Mist Balanced with Enhanced Thinking | 109/111 | **98.2%** |
| Mist Balanced | 90/111 | 81.1% |
| Mist Fast | 85/111 | 76.6% |
| [Jev 1.13.0 (published)](https://arxiv.org/html/2610.29052v1#S7.T3) | 81/111 | 73.0% |

### How does Enhanced Thinking work?

Mist first scores the options with thinking off. If confidence falls below your threshold, Mist reuses the same Qwen4 weights to reason through the original question and evidence before choosing again.

## Try both APIs with curl

### Score a passage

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

### Stream the answer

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

## Why we built Mist

We wanted to run several agents on a single GPU, each exploring a different part of the same codebase. We built our own inference engine to control how those agents share GPU time and memory.

Made by [Intentee](https://intentee.com/), the company behind [Paddler](https://paddler.intentee.com/).

[About Mist](https://mist.intentee.com/#about) · [Report an issue](https://github.com/intentee/mist/issues) · [Contributing](CONTRIBUTING.md) · [Apache License 2.0](LICENSE)
