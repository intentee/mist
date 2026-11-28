# mist handoff, 2026-11-28

Everything a new session needs to continue the work.

The previous session ran on the desktop PC; this one continues on the benchmark host 192.168.2.70. The complete working log (about 2,500 lines, every measurement and decision since the project began) is on the host at `~/workspace/intentee/bench/handoff-2026-11-28/session_plan_log.md`. This file is the structured summary; consult the log for any detail not repeated here.

---

## 0. Start here

**State of the repository**
- `main` is at `44cf38d`, gated (gate 101: fmt, clippy in both configurations, Heisenberg check and both coverage checks, clang-tidy, the model trials, 592 default and 716 CUDA tests) and pushed.
- Branch `handoff-2026-11-28` holds two commits on top of `main`:
  1. this `TODO.md`;
  2. an **unfinished WIP commit**: the fused convolution and gate-derivation launch (section 9). It does not compile yet.
- `TODO.md` reaches `main` only through a passing gate, like every other commit.

**Files copied to the host** (under `~/workspace/intentee/bench/handoff-2026-11-28/`):

| Path | What it is |
|---|---|
| `session_plan_log.md` | The full plan and log |
| `heisenberg_main/` | The exact Heisenberg source the gate used (not a git checkout; copied without `target/`) |
| `tools/gate.sh` | The gate script; its paths still point at the desktop and must be adapted (see below) |
| `tools/closed_loop_bench.py` | The benchmark client, shared by mist and vLLM runs |
| `tools/profile_distinct.sh` | Local profiling with distinct seeded prompts |
| `tools/collect.sh`, `tools/collect_outputs.py` | Output identity check: generated token ids of fixed seeded prompts |
| `tools/host_*.sh` | Host scripts: vLLM baselines, mist benchmarks of 0.8B and 35B |
| `cupti/inject*.cpp` | CUPTI activity injectors: per-kernel totals, per-grid totals, overlap and gaps, idle-time histogram |
| `host_bench_<sha>.log` | Raw benchmark results per commit |

**Setup on the host**
- The global rules are already in `~/.claude/rules` on the host (58 files, the same set as the desktop).
- Install the gate's Heisenberg build:
  `cargo install --locked --path ~/workspace/intentee/bench/handoff-2026-11-28/heisenberg_main/heisenberg --root ~/.cargo/heisenberg-main`.
  Then use `HEISENBERG=$HOME/.cargo/heisenberg-main/bin/heisenberg`. Do **not** use `~/.cargo/bin/heisenberg` on the host: it is built from another revision.
- clang-tools 22.1.8 was copied into the host's nix store at the same path the gate uses: `/nix/store/wihmgavypnygcifpnpwayxwry6knx8rb-clang-tools-22.1.8/bin`.
- The host has no `python3`. Run the Python tools inside the pinned vLLM image (as `tools/host_mist_*_bench.sh` do), or through `nix shell nixpkgs#python3`.
- `mist serve` on the host needs `HF_HOME=$(readlink -f ~/hf_home)`. The model cache is at `/var/cache/mcharytoniuk/hf_home`.
- The repository on the host is `~/workspace/intentee/mist`, a clone of the same origin as the desktop (`git@github.com:intentee/mist.git`), on branch `handoff-2026-11-28`. Keep both machines in sync through that origin. The old stale rsync copy was moved to `~/workspace/intentee/bench/mist-stale-rsync-copy`; it has no repository of its own and can be deleted.
- Benchmarks use exclusive copies: `git archive` into `~/workspace/intentee/bench/mist-<sha>`, then build there.

**Adapting `tools/gate.sh`**
- Set `S` to the handoff directory or another log directory, and `cd` to `~/workspace/intentee/mist`.
- Keep the same target list:
  `make fmt.check clippy clippy.cuda heisenberg.check lint.cuda test.models test.models.cuda test test.cuda coverage coverage.cuda`.
- Keep the clang-tools `PATH` prefix and the `HEISENBERG=` override.
- It pushes `main` only on exit status 0 with exactly three "No errors found" lines (one Heisenberg check plus the two coverage checks).

**First actions**
1. Finish or drop the WIP fusion (section 9).
2. Gate it, then push.
3. Merge `TODO.md` into `main` with it.
4. Present the open decisions (section 8) to the user when they return.

---

## 1. User instructions, verbatim

Earlier sessions (the project brief) are summarized in section 3 and in the log. These were the instructions in force during this session:

> "i brought up benchmark host; also test with 27B and 35B models, compare to official benchmarks, make sure Mist is faster (or at least as fast)"

> "27B, 35B for sure work, you can use quantized versions / you can use both this host and 192.168.2.70 / and do not ask me whether to continue, just continue / i am going to take a nap, be back later; continue work as far as you can go, leave doubts and questions (if any) until the last moment, so you can do as much as possible until I return"

> "continue"

> "also remember, if you need unused PC you can ssh into 192.168.2.70 to do clean benchmarks"

> "i need you to document and transfer everything, save it into TODO.md file in the repo and i will run a claude session there"

## 2. Standing goals, verbatim (the stop hook checks all eleven)

1. make sure the plan is implemented
2. make sure that all the entire project respects all the local, and global rules
3. make sure the entire project has 100% code coverage (according to heisenberg linter)
4. make sure that the same data is never computed more than once, or inferred more than once over the entire lifecycle (only applies to Intentee-owned code, never vendored code)
5. make sure that there are no string heuristics (or any kind of heuristics and guessing) in the project; everything must be logically inferred and deterministically testable
6. make sure that every supported model is covered by automated tests (make sure that model loading time does not count towards the tests themselves - i do not want to test the host's IO)
7. make sure all the naming you introduced (structs, classes, functions, any item) is objectively understandable; do blind adversarial testing to confirm this
8. make sure there are no memory leaks or orphaned resources left (even in the case of failure) in the entire project
9. make sure that mist harness and tests do not spawn any binaries; the exception is testing `main`, and singnal handling (only if necessary)
10. mist must work on linux, and mac (but only test it in a current setup, so never cross-compile; if you are developing on linux only test on linux etc)
11. make sure that all the issues reported by heisenberg linter are correctly resolved

**Status at handoff**

| Goal | Status |
|---|---|
| 2, 3, 11 | Hold: gate 101 is clean |
| 4 | Holds after this session's fixes (section 5); one judgment is recorded there |
| 5 | Holds: a sweep of all 93 production crates finds no heuristics |
| 6 | Holds: all six served models have checkpoint and served trials, with load time excluded from trial time |
| 7 | Holds: blind naming rounds 38–50 cover every name introduced this session |
| 8 | Holds: no new resources; leak and release tests pass |
| 9 | Holds: process spawns only in the `mist` binary tests, `mist_cuda_build` (nvcc) and `MistServeProcess` (`setpriv` → `mist serve`, the SIGINT trial) |
| 1 | **Open:** the performance spec fails from 8 concurrent requests up; the remaining gap needs user decisions (section 8) |
| 10 | **Open:** macOS is untested; it can only be tested on a Mac, never cross-compiled |

## 3. Principles

**Project.** mist is a spec-driven Rust inference engine for a closed set of models, replacing llama.cpp and paddler.
- `CLAUDE.md` and `.claude/rules/mist_*.md` are the specs: api, capacity, chat, decision, determinism, grammar, models, no_guessing, performance, scheduling, stability, strictness.
- A spec changes only when the user decides so; code never bends a spec to pass a test.

**Global rules.** `~/.claude/rules/*.md` (58 files) bind every change. The ones that shaped this work most:
- **Fix it properly:** crash fast; fix the root cause; never relax linters or tests; no suppressions; no code comments.
- **Errors:** typed error variants, one `thiserror` enum per crate, specialized variants, no discarded errors.
- **Structure:** no tuples; no `Option` as state; no duplication (extract a third module); no circular dependencies; single source of truth.
- **Tests:** no mocks; TDD for bugs (a failing test first); meaningful tests only; never omit coverage; no `sleep`.
- **Process:** pin dependencies; never force push; minimal PR descriptions; no public actions without an explicit request; vet new dependencies.
- **Data:** no regex or string heuristics; no arbitrary values (every constant states its source or measurement).
- **Behaviour:** take responsibility; verify agent outputs and claims with evidence.

**Engine principles (spec-derived; violating them is a bug):**
- **Bit-exact determinism:** a request's output depends only on its input, model and seed, bit for bit, whatever else is batched with it. Every kernel keeps the same per-output summation order whatever the batch; there are no non-deterministic atomics.
- **Capacity is deterministic:** worst-case admission, no preemption, and one device's worth of queue. All device memory is reserved at startup.
- **Strictness:** every input is parsed strictly; any ambiguity is a typed error.
- **Every kernel is verified against an f64 reference** within a derived rounding bound (Higham-style γ terms, with the documented ULP error of each transcendental), or bit-identically against the kernel it replaces.
- **Performance changes must keep outputs bit-identical,** unless a numerics change is explicitly analysed and bounded.

**Conventions:**
- **Naming:** "and" means side by side, "or" means equal-shaped alternatives; "Past" for device limits, "Exceeds" for integer ranges.
- **Code layout:** one public item per module; methods sorted by name (Heisenberg MethodOutOfOrder); role types for CUDA kernel parameters (`kernel_arguments.cuh`); no cross-crate constants.
- **Process:** every introduced name goes through a blind adversarial review (an agent sees only the names) until no rename is necessary; each review round is recorded in the commit message.

## 4. Workflow

- **Gate before every push to `main`** (section 0). Never push a failing gate; never force push.
- **One GPU, one CUDA job at a time.** Never run CUDA tests, servers or benchmarks while a gate runs: both reserve the 28 GiB budget, and a concurrent run fails with `ArenaNotAllocated`. This happened once (gate 74).
- **Parallel work:** use a separate git worktree while a gate runs in the main checkout; never edit the checkout a gate is running in.
- **Identity check for every performance change.**
  - Run `tools/collect.sh` with base and new binaries for 24 generations of the 35B (`MODEL=qwen3.6-35b-a3b`, 8 concurrent) and 40 of the 0.8B (`C=13 N=40`), then `cmp` the token-id files.
  - Also run the CUDA kernel and backend tests: `cargo nextest run --features cuda -p mist_cuda_kernels -p mist_cuda_kernels_tests -p mist_backend_cuda_tests`.
- **Benchmark with distinct prompts.**
  - An earlier local script sent one identical prompt from every client, so the 35B's concurrent requests routed to the same few experts and the MoE profiles were wrong.
  - `tools/closed_loop_bench.py` seeds a distinct prompt per request: 128 input tokens, 128 greedy output tokens, closed loop at concurrency C, with 4·C requests (16 at C = 1).
- **Profiling:**
  - Build a binary with PDL off: set `allowed: 0` in `mist_cuda_kernels/src/programmatic_stream_serialization_attribute.rs`, build, then revert. Otherwise kernel durations include the dependency waits.
  - Run with `CUDA_INJECTION64_PATH=<libinject_grid.so> KERNEL_PROFILE_OUT=<file> KERNEL_PROFILE_GRID=1`.
  - Build the injectors with:
    `g++ -O2 -shared -fPIC -I$CUDA_PATH/include -I$CUDA_PATH/extras/CUPTI/include inject_X.cpp -o libinject_X.so -L$CUDA_PATH/lib -L$CUDA_PATH/extras/CUPTI/lib64 -lcupti -Wl,-rpath,$CUDA_PATH/lib`.
  - Nsight Compute from nixpkgs aborts at start, so CUPTI is the profiler.
- **Official numbers come from the benchmark host only:** run `tools/host_mist_0_8b_bench.sh` and `tools/host_mist_35b_bench.sh` with `MIST_SHA=<sha>` through `bash -s`. The host's login shell is fish.

## 5. Results

**Benchmark host, output tok/s** (128 input + 128 output tokens, closed loop, distinct seeded prompts). vLLM is v0.34.0, `vllm/vllm-openai@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`.

| Model | Requests | Session start | `d1ebf01` | vLLM | mist / vLLM |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B (RedHatAI NVFP4) | 1 | 157 | 207 | 200 | **1.04** |
| | 8 | 638 | 896 | 1,041 | 0.86 |
| | 32 | 1,065 | 1,485 | 2,672 | 0.56 |
| Qwen3.5-0.8B | 1 | 473 | 571 | 600 | 0.95 |
| | 8 | 2,910 | 3,410 | 3,764 | 0.91 |
| | 32 | 6,512 | 7,130 | 9,823 | 0.73 |
| | 64 | 7,256 | 7,645 | 15,765 | 0.48 |

Notes on the table:
- vLLM serves the 35B with `--max-model-len 32768`, because it refuses the model's default 262,144-token context on this GPU.
- At 64 requests mist rejects the 35B's excess requests with 429: its full-context reservation holds 26 sequences (decision 5).
- `736994f` and `445fd9a` (after `d1ebf01`) add about +0.7% for the 0.8B locally; they have no host numbers yet.

**What this session changed, oldest first.** Every change is bit-identical unless stated.

**Earlier in the session (`b29b64f` … `6cee79f`):**

*Fused launches:*
- the DeltaNet q, k, v, z, b and a projections;
- the convolution of q|k|v;
- the router with the shared-expert gate;
- the shared expert computed among the NVFP4 experts;
- the expert gate and up projections;
- the dense MLP gate and up projections;
- the residual add with the RMS norm.

*Other kernel changes:*
- programmatic dependent launch (PDL) for every kernel;
- attention with four key slices (deterministic; summation order changed, within the bound);
- a 64-slice highest-logit scan;
- the row-tile crossover set by measurement;
- a column-major delta-rule state;
- the expert tile bound;
- multi-row one-row kernels.

**`d65e1f1`, faster NVFP4 tiles:**
- tiles skip the rows they don't hold; full tiles keep a constant row count, so the guard folds away;
- each tile derives the 256 E4M3-code block multipliers once (`derive_nvfp4_block_multiplier_by_scale_code`);
- byte-wise E2M1 decode.

Effect on the 35B: 738 → 859 tok/s at 8 requests, 1,115 → 1,352 at 26.

**`f3c02c2`, `sm_120a` target:**
- The kernels compile for `sm_120a`, so `cuda_fp4.h`'s `__nv_cvt_fp4x2_to_halfraw2` emits the hardware `cvt.rn.f16x2.e2m1x2`.
- That instruction exists only on family- or architecture-specific targets (`cuda_fp8.h:73-91`).
- The pinned clang 22.1.8 rejects `sm_120f` and accepts `sm_120a`; the RTX 5090 is compute capability 12.0.

Effect on the 35B: 860 → 885 tok/s at 8 requests, 1,352 → 1,427 at 26.

**`d1ebf01`, three staged chunks per row tile:**
- 35B: 885 → 897 tok/s at 8 requests, 1,424 → 1,466 at 26;
- 0.8B: +2.2% at 32 requests, −0.6% at 64.

**Goal-4 fixes:**
- `736994f`: `exp(A_log)` was computed in every token's gate at every step; it is now derived once at upload (`WeightUploadSource::DeltaRuleDecayRates`).
- `445fd9a`: convolution weights were converted from F64 to F32 per channel, tap and token; they are now uploaded as exact F32 once. The smaller weights add KV pages: 0.8B 29,140 → 29,142; 35B 4,112 → 4,115; Clef-Flash 276 → 278.

**Blind naming rounds 38–50:** every necessary rename is applied; each round is recorded in its commit message.

**Goal-4 judgment to keep:** each NVFP4 tile derives the multiplier table of its own global scale, so tiles that share a global scale derive it again.
- This is per-tile operand decoding, as weights are dequantized per tile.
- It computes strictly less than before: one division per E4M3 code instead of one per lane per block.
- Deriving the tables once per global scale at load would take about 31 MB of device memory for the 35B.

## 6. Research findings (sources in the log)

**How vLLM v0.34.0 runs on SM120** (checked in its source):
- attention: FA2 or FlashInfer;
- block-FP8 GEMMs: CUTLASS;
- FP8 MoE: Triton;
- Gated DeltaNet: FlashInfer prefill and Triton decode.

It uses BF16 and FP4 tensor cores throughout, plus CUDA graphs.

**Default serving limits.** vLLM's `vllm serve` defaults on GPUs under 70 GiB are a step budget of 2,048 tokens and 256 batch rows (`vllm/engine/arg_utils.py:3034-3043`). mist uses the same.

**RTX 5090:**
- 28 GiB arena budget: the largest whole number of GiB that one allocation reached on both measured hosts.
- FP32 peak about 105 TFLOPS; BF16 tensor cores 209.5 TFLOPS dense and FP4 1,676 (NVIDIA RTX Blackwell whitepaper).
- Memory bandwidth about 1.79 TB/s; 96 MB L2.
- FP64 runs at 1/64 rate, so f64 math is a latency cost (the gate derivation).

**Checkpoint survey (Hugging Face API):**
- Official Qwen FP8 and GPTQ 27B releases do not fit the 30.07 GB budget.
- NVIDIA's ModelOpt NVFP4 releases are mixed precision (FP8 per tensor plus NVFP4).
- `RedHatAI/Qwen3.8-27B-NVFP4@5dd2bd1f` mixes FP8 per channel with NVFP4.
- `RedHatAI/Qwen3.6-35B-A3B-NVFP4@e94a930c` is NVFP4 W4A4 with BF16 linear attention, router, shared gate, embeddings and lm_head. It fits the spec and is the served 35B.

**35B architecture:**
- hidden 2048, 40 layers, full attention every 4th: 16 query and 2 KV heads × 256, output gate, partial rotary 0.25, θ 1e7;
- linear attention: 16 qk and 32 v heads × 128, convolution 4;
- 256 experts, top 8, MoE intermediate 512, shared expert 512;
- vocabulary 248,320, untied lm_head;
- text weights 22,443,567,616 B.

**MoE semantics** (transformers v5.5.4, `modeling_qwen3_5_moe.py:698-800`):
- routing: f32 softmax of the BF16 router logits, top-8 (ties to the lower expert index), renormalized;
- experts are SwiGLU; the token output sums the experts in ascending index;
- the shared expert is weighted by `sigmoid(shared_gate·x)`.

**NVFP4 semantics** (compressed-tensors 0.15.0):
- element 2i sits in the low nibble; bit 3 is the sign; magnitudes are {0, 0.5, 1, 1.5, 2, 3, 4, 6};
- each weight is `BF16(RN32(q × RN32(s_e4m3 / global_scale)))`;
- mist runs W4A16 and ignores `input_global_scale` (decision 4).

**Error model:**
- CUDA documents functions as within k ULP (CUDA Programming Guide 5.6.7); a k-ULP function counts as (2k+1) roundings in the bounds;
- `expf` is 2 ULP; double `exp` and `log1p` are 1 ULP; double `sin`/`cos` are 2 ULP;
- NVIDIA notes these are not guaranteed.

**Tensor cores (decision 1):** NVIDIA documents no accumulation error model.
- Khattak and Mikaitis, "Accurate Models of NVIDIA Tensor Cores" (arXiv 2512.07004; ACM DOI 10.1145/3830409), model V100 through B200 but not consumer Blackwell SM120, and give no forward error bound.
- Related work: arXiv 2502.15999 and 2206.02874.

**27B is excluded by the models spec on this device:**
- its KV cache needs 64 KiB per token, so one 262,144-token request takes 16 GiB;
- its weights are at least 19.7 GB;
- the budget is 28 GiB.

**CUDA graphs** (measured on an unmerged branch):
- 0.8B +3–9%, 35B +2–12%;
- driver-owned device memory outside the arena, about 3.6 KB per kernel node: 538 MiB for 256 decode sizes of the 0.8B, 122 MiB for 26 sizes of the 35B;
- the driver documents none of this memory, so there is no deterministic number to plan capacity with (decision 2);
- a backend dropped without `close` deadlocked in `cuGraphExecDestroy`; that was fixed on the branch.

## 7. Where the remaining gap is (profiles at `d1ebf01` / `9aefd3d`)

**35B at 8 requests:**
- The GPU is idle only about 2% of the run (CUPTI idle histogram), so host overhead is not the limit.
- Kernel time splits into:
  - decode projections, about 62%: expert gate|up 46 µs and down 22 µs per layer, about 80% of bandwidth for about 58 distinct experts per step; BF16 DeltaNet input 34 µs, about 82%; LM head 608 µs per step, at its floor;
  - prefill projections, about 11.5% (on CUDA cores);
  - small latency-bound kernels, about 27%: `group_expert_assignments` 7.4 µs, `add_rms_norm_rows` 3.6 µs × 80, route 4.2 µs, convolution 4.3 µs, gates 4.4 µs, combine 2.6 µs, all per layer and largely overlapped under PDL;
  - the delta rule at about 18.6 µs per layer, bandwidth-bound on its F32 state.
- vLLM's 7.7 ms per step versus mist's 9 ms is mostly prefill and small-kernel latency.

**0.8B at one request:**
- 1.71 ms of kernel time per token: LM head 311 µs (91% of bandwidth); projections at 72–78% of bandwidth on the one-row kernel, short kernels whose ramp and drain matter; tiny DeltaNet kernels at about 4 µs each.
- A probe without the gate launch reached 586 → 606 tok/s (section 9).

**0.8B at 32 and more requests:** compute-bound on CUDA cores (projections at about 27–30 TFLOPS) and on delta-rule state bandwidth. vLLM uses BF16 tensor cores here (decision 1).

## 8. Decisions only the user can make (blocking goal 1)

1. **Tensor cores:** accept an empirically measured error bound, or stay on CUDA cores. This is most of the gap at 32 or more requests and in prefill.
2. **CUDA graphs:** +5–12%, with driver memory outside the 28 GiB budget. Options: a stated deviation, a pool budgeted from a measured per-node constant, or no graphs. It would also remove most of the remaining launch latency.
3. **27B:** a shorter context, an FP8 KV cache, or leave it out.
4. **NVFP4 activations:** BF16 (W4A16, what mist runs) or 4-bit (W4A4, as the checkpoint declares and vLLM runs).
5. **35B capacity:** the full-context reservation caps the 35B at 26 concurrent sequences, so 64 concurrent requests get 429.
6. **Benchmark client:** token-id prompts, or let mist completions accept text so `vllm bench serve` can drive mist. The spec currently rejects text prompts, `completion_of_a_text_prompt_is_rejected`.
7. **macOS (goal 10):** testable only on a Mac, never by cross-compiling.

## 9. In-progress work: the fused convolution and gate-derivation launch (WIP commit on this branch)

**Why:**
- The gate derivation (f64, about 3 µs of mostly latency) is independent of the causal convolution, but each had its own launch.
- A wrong-output probe that skipped the gate launch measured the 0.8B at 586 → 606 tok/s at one request and 3,475 → 3,577 at 8.
- Overlapping the two through PDL alone is unsound: a kernel's grid-dependency wait covers only the kernel launched just before it.

**Done in the WIP commit:**
- `mist_cuda_kernels/kernels/convolve_channels_and_derive_token_gates.cu` replaces `causal_convolve_channels.cu` and `derive_delta_rule_token_gates.cu`:
  - blocks with `blockIdx.x < sequence_count` convolve, as before, one thread per channel over the y channel blocks;
  - the remaining blocks derive gates with their first warp: gate block = (`blockIdx.x − sequence_count`) × `gridDim.y` + `blockIdx.y`, 32 gates per block, which spreads the f64 work over SMs;
  - both bodies are unchanged, so the launch is meant to be bit-identical.
- `SequenceCount` role type in `kernel_arguments.cuh`.
- `mist_cuda_kernels/src/convolve_channels_and_derive_token_gates.rs`:
  - `ConvolveChannelsAndDeriveTokenGates { convolution: CausalConvolveChannels, token_gates: DeriveDeltaRuleTokenGates }` with `resolve`, `validate` (each part's own validation) and `saturating_block_count_x` = sequences + ceil(ceil(gates / 32) / channel blocks).
- `CudaKernel` catalogue (ordinals renumbered), `build/kernel_cubins.rs`, `KernelLaunch`, and `CudaKernels::convolve_channels_and_derive_token_gates` with the merged launch function. The kernel crate compiles.
- `mist_backend_cuda/src/cuda_forward_pass_builder.rs` pushes the fused launch (`convolve_delta_net_inputs_and_derive_token_gates`) and no longer pushes the separate gate launch.

**Remaining:**
1. Backend: `push_delta_rule` still destructures `decay_rates` and `dt_biases`, which are now unused (compile error); also drop the imports that are no longer needed.
2. `cuda_kernels_error.rs:163` and `:236` still name the old kernels in their messages; name the fused kernel.
3. Tests in `mist_cuda_kernels_tests` call the removed `causal_convolve_channels` and `derive_delta_rule_token_gates`:
   - `ConvolutionCase::kernel_outputs` (two convolution tests) and `GatedDeltaRuleCase::kernel_outputs` (two delta-rule tests).
   - Suggested shape: extract a `TokenGateCase` (decay and beta inputs, `a_logs`, `dt_biases`, token and head counts) used by `GatedDeltaRuleCase` and as a small companion job in `ConvolutionCase`; give `GatedDeltaRuleCase` a small companion convolution.
   - Add one test that gates derived beside a convolution of several channel blocks equal those derived beside a single block. It exercises the gate-block mapping over y.
4. Gate checks: clippy (both configurations), `make lint.cuda` (clang-tidy), Heisenberg (method order, coverage), and the whole CUDA suite.
5. Identity check (section 4) on both models, then benchmark on the host.
6. Blind naming review of `ConvolveChannelsAndDeriveTokenGates`, `saturating_block_count_x`, `ChannelConvolution`, `TokenGateDerivation`, `SequenceCount`, `convolve_delta_net_inputs_and_derive_token_gates`.
7. Keep the change only if the measured gain holds (expect about +3% for the 0.8B at 1–8 requests and about +1.5% for the 35B). Otherwise drop it with a revert commit.

If the user approves CUDA graphs first, measure again: graphs remove most of the same launch latency.

## 10. Levers, and experiments not to repeat

**Decision-free candidates still open (small):**
- normalize queries and keys in one launch (about 1.2% at one request; they use different scales and output regions);
- a one-row-kernel variant with fewer fixed costs for short projections;
- `group_expert_assignments` (7.4 µs, a single block; staging its assignments in shared memory gave only +0.3%).

**Tried and dropped** (measured; each reason is in the log):

| Experiment | Result |
|---|---|
| Deeper attention unroll | Slower |
| SwiGLU with one block per row | −1.5% |
| Early PDL release | −3.7% at 32 requests |
| Key/value prefetch in attention | 142 → 204–395 µs |
| Grouped-query attention blocks | −4–8% |
| Tile 8×16 or 16×16/16×32 | Worse at 8–16 requests |
| 8-row groups in the one-row kernels | 0.8B 581 → 548 at one request |
| The multiplier table in the one-row kernels (needs a block sync) | 205 → 202 at one request |
| Four staged chunks | Slower than three |
| `__launch_bounds__(128, 5 or 6)` on the NVFP4 expert tiles | Spills; 896 → 850 / 460 |
| Packed bf16x2 rounding | Same speed; the analyzer flags the header |
| `sm_120f` | Unsupported by the pinned clang 22.1.8 |
| Staging expert assignments in shared memory | +0.3% only |

**Verified non-issues:**
- llguidance allows every end token and never reaches its approximate tokenizer;
- the tokenizers crate's second normalization pass is private, vendored code.

## 11. Goal-by-goal evidence locations

All in `session_plan_log.md`:
- the closing verifications at `6cee79f`: items 4, 5, 7 and 8;
- the harness design: item 6;
- the process-spawn audit: item 9;
- the duplicate-computation audits: three rounds plus this session's kernel scan;
- the zero-heuristics sweep;
- every blind naming round (1–50) with its applied and rejected renames.
