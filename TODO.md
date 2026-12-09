# mist handoff, 2026-11-28

Everything a new session needs to continue the work.

The previous session ran on the desktop PC; this one continues on the benchmark host 192.168.2.70.

**How this file is organized:**
- **Section 0:** how to start on the host.
- **Project purpose:** why mist exists and what it must be.
- **Section 1:** every instruction the user typed, verbatim.
- **Sections 2–11:** goals, principles, workflow, results, research, the remaining gap, open decisions, the unfinished work, experiments not to repeat, and where the evidence for each goal is.
- **Appendix A:** the complete original plan and working log, verbatim. It holds the architecture, milestones and fixed decisions, every measurement, design, decision and naming round since the project began.
- **Weekend session (below, first):** the decisions and plan of the session that started 2026-11-28 on the benchmark host, and its progress log. It supersedes sections 0, 8 and 9 where they differ.
- **Handoff 2026-11-29 (first):** where the weekend session stopped. Read it before anything else; it supersedes sections 0, 5, 7 and 8 where they differ.

---

## Crate names checked both ways (2026-12-09)

- **Method:** agents that never see the code wrote each crate's purpose without its name; a names-only reader stated every crate's purpose; a judge compared the two. A failing crate was renamed from its purpose by a namer who saw no candidate, and the new name was adopted only after a fresh names-only reader recovered the purpose. Working files: `scratchpad/naming/`.
- **Result:** 97 of 174 names passed as they were. The rest were renamed (56 renames, `mist` to `mist_cli`) or restructured: `mist_decision` split along its error into `mist_decision_request` and `mist_decision_family_codec_trait`; the E2M1 format left NVFP4 activation quantization as `mist_dtype_f4_e2m1`; the two Decision-2.0 Eos entries got a crate each; the torch checkpoint tests moved into their crate over `mist_torch_checkpoint_fixtures`; the Qwen3.5 MoE tests joined the other Qwen3.5 tests; the compilation database printer got its own crate; the HTTP node now builds its status routes.
- **For the user to decide:** 17 `*_tests` crates hold both shared fixtures (their library) and the tests of the crate they name. Heisenberg forbids dev-dependency cycles, so tests that need fixtures built on the tested crate must live with those fixtures, and the pair cannot be split. Blind readers expect a `*_tests` crate to be a leaf; the alternatives tested (`_test_support`, `_fixtures`, `_testing`, `_fixtures_and_tests`) were each misread the other way. The names stay `*_tests`.
- **Settled at the kernel split:** `mist_attention_query_tile` and `mist_segment_chunk` stay crates of their own. Each holds the `#[repr(C)]` record one kernel family reads, and `mist_cuda_arena_layout`, a host crate without the `cuda` feature, sizes both, so moving them into the CUDA-gated families would tie host memory planning to two kernel crates. Loading the kernels moved to `mist_cuda_kernel_families`; `mist_cuda_opened_device_with_kernels` keeps opening the device and loading `KernelFamilies` on it, as its name says.

## Autonomous session, night of 2026-12-08

- **OpenJev-1.1-FP4 is served** (`openjev-1.1-fp4`, `openjev/OpenJev-1.1-FP4@ad43ef86`, CC-BY-NC-4.0, downloaded only):
  - Architecture: Qwen3.8-27B's, with F32 NVFP4 weight global scales and a BF16 KV cache (`config.json`: `kv_cache_scheme` null; the shards hold no `k_scale`/`v_scale`). 1,587 tensors validate against it.
  - Calibration from `helper/SERVE.md` (`READOUT_T` 0.85, `READOUT_NOUL_T` 1.829074, bias 0) and the clamp of `helper/shim.py`; context 16,384 tokens (the card's `--max-model-len`). The 1.1 helper renders prompts as the existing codec does.
  - `CudaDecisionServer::start_openjev` reads the last token's logits (`CodecDecisionReadout::LastTokenLogits`).
  - Trials: checkpoint validation, letters as vocabulary tokens, warm-up token, fetch, capacity plan (1,320 pages of 4 MiB, 38 per recurrent state) and the support-ticket decision. Served by hand on the RTX 5090: returns 0.99986, receipt-yes 0.9935, urgency Today 0.943.
- **Typed architecture errors** (below, "Architecture derivations return typed errors").
- **Step metadata** is encoded by the step plan; **hidden-state readout launches** have their own crate (below).
- Blind naming rounds 236–238 applied. Kept from round 238: `CudaHiddenStateReadoutLaunchesError::ProgramLaunchInvalid` carries no instruction index, since adding it needs a closure that no test can reach (the launches are built from validated regions).
- **Vectorized RMS norms.** `add_rms_norm_rows`, its fused FP8 and NVFP4 variants and `rms_norm_rows` read and write 16-byte vectors, one 8-column vector per thread (`RMS_NORM_MAX_VECTORS_PER_THREAD` = 1: the 27B's 5,120 columns are 640 vectors); the NVFP4 variant shares each block's maximum between lane pairs. Rows must be whole vectors and vector-aligned (`RmsNormVectorRows`). The sum of squares is taken per vector, so outputs change bitwise:
  - Per call at a 2,048-token prefill (`logs/timeline-prefill2048-*-norm-{base,vec}.txt`): 0.8B `add_rms_norm_rows` 15.79 → 4.75 µs, `rms_norm_rows` 14.06 → 2.88 µs, step 18.25 → 17.74 ms; 27B fused FP8 47.5 → 35.0 µs, fused NVFP4 48.7 → 31.0 µs, step 201.6 → 199.9 ms.
  - 0.8B 1,024 / 128, interleaved (`logs/ab-norm-vec-08b-1024x128/`): c = 32 6,654 / 6,629 → 6,753 / 6,709 tok/s, c = 64 8,021 / 7,961 → 8,108 / 8,079.
  - Batch invariance holds: 80 generations each of the 0.8B, 35B and 27B at c = 8 equal the same at c = 1 (`logs/identity-*-recompute-norm-vec-c{8,1}.json`, the new baseline). Against the previous baseline 70 / 16 / 14 of 80 are identical (random-token prompts).
  - Tests moved from 1,500 to 1,496 columns (rows must be whole vectors); new rejections for rows that are not whole vectors and for misaligned arguments.
  - The 27B low-effort reasoning trial pins the new greedy reasoning text ("The user is asking for the capital of France and wants a one-word answer. The capital of France is Paris."); the answer and finish reason are unchanged.
- **Independent audit of 790dcd6..98c5dc5**, each finding checked in the code. Fixed:
  - The fused NVFP4 norm validated its normalized rows twice; `Nvfp4RowQuantization::validate_quantized_rows` now checks only the quantized rows.
  - Zero head counts named a derived width; the declared head counts and dimensions are checked before the widths derived from them (`zero_query_heads_are_rejected_naming_the_query_heads`).
  - Tests: FP8 code rows that are not 8-byte aligned are rejected; the fused FP8 and NVFP4 equality cases use 1,040 columns, so the last warp holds lanes without a vector.
  - The 27B MLP width is one constant (`QWEN3_8_27B_MLP_INTERMEDIATE_SIZE`) read by the 27B, Kev-27B and OpenJev variants.
  - The recurrent state derives the linear-attention widths once (`recurrent_state_elements_per_sequence_per_layer`); the multi-token-prediction `fc` width comes from the validated hidden width, so its overflow variant is gone.
  - Kept: the readout program's plane-order check and `EncodedPrefixPastSpan` guard invariants the code establishes (typed failures rather than unreachable branches); one byte per FP8 E4M3 code is the format's definition, as in `quantize_fp8_e4m3_token_rows`; overflow variants name the quantity, which with the catalogued architecture is what corrects it.
- **1,024 prompt and 1,024 output tokens at c = 1 / 8 / 16 / 32 / 64** (`075ff81`'s code with the vectorized norms, mist and vLLM in one run, `logs/table-1024x1024-2026-12-09-075ff81/`). Output tok/s, mist / vLLM:
  - 0.8B 636 / 624, 4,404 / 3,808, 7,081 / 5,899, 10,498 / 11,041, 14,476 / 14,557: 1.02 / 1.16 / 1.20 / 0.95 / 0.99 (was 1.01 / 1.15 / 1.18 / 0.93 / 0.96).
  - 35B 240 / 207, 1,181 / 987, 1,770 / 1,515, 2,534 / 2,317, 3,226 / 2,385: 1.16 / 1.20 / 1.17 / 1.09 / 1.35.
  - 27B 68 / 63, 480 / 450, 789 / 640, 925 / 637, rejected / 639: 1.08 / 1.07 / 1.23 / 1.45 / — (the documented capacity bound).
  - **Open:** the 0.8B at c = 32 and 64. At c = 64 the steps are dominated by row-grid GEMMs (1.63 s of the run), the delta rule (prefill 434 ms, its coefficients 113 ms, decode 388 ms) and attention (470 ms) (`logs/timeline-c64-1024x128-08b-norm-vec.txt`). The vocabulary logits are not the cause: 65–128-row calls take 333 µs against 302–325 µs for fewer rows. Host-to-device copies per step are under 20 µs; the large ones are the weight uploads at load. The remaining gap is the delta rule's prefill, which FlashInfer computes chunk-parallel.
- **For the user to decide:**
  - OpenJev's calibration (0.85, 1.829074, 0, the 1e-4 clamp) is constant in `OpenJev1_1Fp4::calibration`, citing `helper/SERVE.md` and `helper/shim.py`. `mist_decision.md` says temperatures come from the checkpoint, but the repository publishes them only as prose and Python defaults (whose own defaults differ: 1.1 and 3.0), which mist cannot read without heuristics. Either the spec says the served values come from the catalogue entry, or the authors publish a structured file.
  - `rms_norm_rows` and the add-and-RMS-norm kernels now take only rows of whole 8-column vectors, at most 8,192 columns (every catalogued width qualifies).

## Kernel crates split by family, 2026-12-09 (goal 14)

- `mist_cuda_kernels` is gone. Each family holds its kernels, launches, buffer arguments and error: dense projection, routed experts, paged attention, gated delta rule, normalization, SwiGLU, activation quantization, embedding lookup, logit argmax and quantization calibration (`mist_cuda_<family>_kernels`).
- Shared, holding no kernels:
  - `mist_cuda_projection_tile_shapes`: the tensor-core tile shapes with their sources, and the checks a projection launch passes against them;
  - `mist_cuda_projection_tile_headers` (build time only): the tile's device headers and the macros they compile with;
  - `mist_cuda_quantized_activation_row_formats` and `mist_cuda_kernel_buffer_argument_checks`.
- Above the families:
  - `mist_cuda_kernel_families::KernelFamilies` loads every family on one device and waits for queued kernels;
  - `mist_cuda_launch_list`: `KernelLaunch`, the `LaunchListRecorder` that records a forward pass once and the `LaunchList` replayed every round;
  - `mist_cuda_whole_vocabulary_argmax_per_token_chunk`: the LM head projection and argmax over chunks of tokens.
- The device limits and the cubins' CUDA toolkit are declared once in `mist_cuda_cubin_kernel_launcher`; `mist_cuda_build` defines them as macros of every kernel package.
- Every new name went through blind rounds both ways; names-only readers misread four of them, which were renamed: `RouterLogitRows`, `DenseProjectionTensorMapsNotEncoded`, `load_kernel_families!` and `LayerNormInputFormat`.

## Crate splits along error boundaries, 2026-12-08 (goal 14)

- Done, each with its own error type:
  - `mist_cuda_driver_api` owns modules, functions, launches and tensor maps.
  - `mist_cuda_gptq_kernels` holds the GPTQ and Cholesky kernels, which `CudaGptqSolver` loads and unloads.
  - `mist_cuda_build::CudaKernelPackage` builds both kernel crates.
  - `mist_staged_directory`: `renameat2` with `RENAME_NOREPLACE`, so a target that appears meanwhile is refused, even an empty one.
  - `mist_checkpoint_location`: locating files. Role lookups in `mist_checkpoint_file_paths` no longer reach the Hugging Face client.
  - The model server is split into:
    - `mist_cuda_loaded_engine` (reserve and load),
    - `mist_cuda_ready_engine` (engine thread, warm-up, status API),
    - `mist_cuda_generation_server`,
    - `mist_cuda_decision_server`,
    - a dispatching `mist_cuda_model_server`.
  - `mist_weight_upload_encoder` is tested on the host for every upload source, format and failure.
- Driver failures of loading, launching and unloading kernels are tested:
  - in a context a kernel trapped or faulted in;
  - with modules that lack the function or symbol;
  - with a dynamic shared memory limit past the device;
  - with a tensor map at a misaligned address (`cuda.h` requires 16-byte alignment).
- Architecture derivations return typed errors instead of `Option`, each constructed only in its own crate (heisenberg `ErrorIssuedOutsideItsCrate`):
  - `mist_decoder_layout::DecoderLayoutError` names the layout dimension that is zero, past u32 or past u64 (`DecoderLayoutDimension`, checked by `DecoderLayoutDimensionValue` and `DecoderLayoutDimensionOperands`), heads that do not group evenly (`AttentionHeadsLayout::evenly_grouped`, `DeltaRuleHeadsLayout::evenly_grouped`) and an NVFP4 projection input that is not whole blocks; `DecoderLayoutAndTensorSchemas` moved here.
  - `Qwen3ArchitectureError` and `Qwen3_5ArchitectureError` (with `Qwen3_5Quantity` for cache, state, vision and multi-token-prediction sizes) wrap it and add their own failures; the derivations are inherent methods.
  - The mixture-of-experts MLP moved into `mist_model_architecture_qwen3_5`, and `Qwen3_5Mlp` became an enum (`Swiglu`, `MixtureOfExperts`) instead of a trait object, so its errors are the Qwen3.5 crate's own.
  - `mist_model_architecture` now sits above both families: the `ModelArchitecture` trait, its implementations and `ModelArchitectureError::{Qwen3, Qwen3_5}`.
  - `ClefHeadLayout::tensor_schemas` is infallible: its widths are `NonZeroU16`, so their products fit `u64`.
  - Tests assert the exact variant (zero intermediate size, query and value heads, query width, vision width, NVFP4 projection input, experts per token, expert intermediate width).
- Open from blind naming round 235:
  - Done: `RoundMetadata::written_step_metadata` in `mist_cuda_step_plan` encodes a round into the metadata span and returns the written prefix; its errors name the region (`StepMetadataRegion`), and the backend only uploads the prefix (`CudaBackendError::StepMetadataNotEncoded`).
  - Done: `mist_cuda_hidden_state_readout_launches` builds the readout program and hidden-state readout launches from their regions, with `CudaHiddenStateReadoutLaunchesError`; the backend wraps it as `HiddenStateReadoutLaunchesNotBuilt`.
- Next candidates:
  - `mist_backend_cuda` (the forward-pass builder and the step plan),
  - `mist_cuda_checkpoint_quantizer` (decision requests, fidelity): kept whole. Its evaluation requests ride the same layer-by-layer pass as the calibration requests (`QuantizationRequestsInActivationStore`), so measuring fidelity in a crate of its own would stream the model a second time.

## `mist quantize` session, 2026-12-03: start here

The approved plan is `~/.claude-1/plans/structured-swinging-shamir.md` (offline GPTQ quantization inside mist; first target `jaredpalmer/kev-27b@af0e6d55`, pipeline model `decision-2.0-eos-0.8b`; calibration `jaredpalmer/kev-suites@cc4bac8` `decision-v2/train.jsonl`). The session goal (stop hook) is that plan, every local and global rule, 100 % heisenberg coverage, nothing computed twice, no heuristics, every model tested with loading excluded, blind-reviewed names, no leaks, no spawned binaries outside `main`/signal tests, Linux and macOS, heisenberg clean.

Done in the working tree (uncommitted; the user commits):
- Step 0: model trials are the single integration test target of `mist` (`mist/tests/main.rs`, `harness = false`); the binary comes from `CARGO_BIN_EXE_mist`; `mist_model_trials` is the harness library only; the Makefile runs `heisenberg test` per configuration (it measures coverage) instead of nextest and llvm-cov.
- Milestone 1: `mist serve --checkpoint-directory <dir>` (`CheckpointLocation`, `CheckpointFilePaths::locate`); `CheckpointFile.path_in_checkpoint`; the spec edits of the plan (`mist_models.md`, `mist_decision.md`, new `mist_quantization.md`).
- Milestone 2: `mist_safetensors_shard_writer` (canonical header first, positional tensor writes, `encoded_safetensors_header` shared with the synthetic test shards); `mist_weight_quantization_grid` (`WeightQuantizationGrid`: element scales, scales per row, columns per scale and `WeightElementFormat`, one description read by the host reference and the GPU sweep), `mist_fp8_e4m3_channel_weight_scales`, `mist_nvfp4_block_weight_scales` (each gives its `grid()` and its checkpoint scale bytes); `Bf16Dtype::nearest_value`, `e2m1_value_of_code`, `packed_e2m1_codes`.
- Milestone 3: `mist_gptq` (`GptqProblem`: act order, damping, dead columns, the permuted Hessian and position-major weights); kernels `factor_cholesky_diagonal_block`, `solve_cholesky_panel`, `update_cholesky_trailing_rows` (64-column blocks), `sweep_gptq_fp8_e4m3_block`, `sweep_gptq_nvfp4_block`, `accumulate_gptq_corrections` (128-column lazy batches), plus `scatter_rows`, `accumulate_gram_rows`, `absolute_maximum_of_rows` for calibration; `mist_cuda_gptq` (`CudaGptqWorkspace` reserves one arena for the largest Hessian and tensor, `factored` runs the Cholesky once per Hessian, `CudaFactoredHessian::quantized_codes` sweeps each tensor that shares it); `mist_gptq_reference` (host reference with the same operation order and FMAs; `CorrelatedGptqCase` fixture). GPU codes equal the reference bit for bit for FP8 and NVFP4 (320 columns: five Cholesky blocks, three GPTQ blocks), and the Gram kernel equals its fused host sums bit for bit.
- Milestone 4: `CudaDecoderPass::{Serving, CalibrationStatistics, CalibrationPropagation}` carried from `ReservedCudaBackend::reserve` to the launch-list builder; `CudaLayoutScope::LayerWindow` (external embedding rows = the activation store; the whole model's KV page size, so linear-attention-only windows have pages); `DecoderLayout::layer_window`; statistic launches at the token-mixer, output-projection, MLP and down inputs (Gram + absolute maximum) and at the rotated keys and values (maxima); the propagation pass scatters `workspace.hidden` back into the store. Serving pushes no extra launch (all 182 GPU tests pass). Tests: windows propagated layer by layer reproduce serving's final hidden states bit for bit; statistics are nonzero and identical whether sequences share a step (hybrid and full-attention models); mixture-of-experts and NVFP4-down statistics are rejected; layout rejections.
- Milestone 6 (driver, in progress): `mist_kev_suite_records`, `mist_quantization_plan` (pairs source and target layouts layer by layer; every target tensor gets one job; 12 tests), `mist_cuda_model_quantization` (activation store gathered from the embedding, calibration passes through `InferenceEngine` over window backends, per-layer GPTQ and tensor writing), `CapacityPlan::new` takes a memory budget, `ReservedCudaBackend::whole_model_bytes_per_kv_page`, `CudaDeviceRegion::consecutive_sub_regions`, the shard writer sizes its file at creation, `GptqProblem::of_hessian_upper_triangle` reads only the upper triangle (the Gram kernel fills exactly that). End to end on a tiny hybrid model (BF16 to FP8 attention, NVFP4 MLPs, FP8 KV): two runs write identical shards, and the result serves finite logits. Next: coverage-driven cleanup of the driver, the catalogue (`ModelCheckpoint`, dataset pins), `mist quantize`, then the real models.
- Gram accumulation is two-level: `accumulate_gram_rows` sums each launch's (step's) tokens from zero in f32 registers and adds the partial into an f64 total; `round_doubles_to_floats` rounds the total into the GPTQ factor region for download. Why: with one f32 sum per element over the whole calibration set (about 500k tokens), the Eos-0.8B layer-0 down-input Gram came out indefinite (f64 Cholesky of the captured matrix failed even with 1 % damping), as reference GPTQ avoids by adding per-batch matmuls. Consequence: statistics depend on the step schedule (still deterministic for a given input); the packing-invariance tests became repeat-bit-for-bit tests. Both f64 kernels reject regions that are not 8-byte aligned (the statistics arena now lays the f64 Grams out first; interleaving them with 4-byte maxima was a misaligned-address fault).
- Catalogue: `HuggingFaceRepositoryKind::{Dataset, Model}` on pins (the hub client fetches either); `mist_model_checkpoint::ModelCheckpoint::{Published, Quantized}` replaces `checkpoint_pins()`; `CheckpointFilePaths::{locate, cached}` (a quantized checkpoint is located only in a directory); `CheckpointFileRole::CalibrationRecords`; `decision-2.0-eos-0.8b-nvfp4` (FP8 attention and linear-attention projections, NVFP4 MLPs with F32 global scales, FP8 KV with BF16 scales; calibration `jaredpalmer/kev-suites@cc4bac8` `decision-v2/train.jsonl`).
- 2026-12-03/04, continued:
  - Crates renamed after blind naming rounds (four rounds; flags fell 90 → 26 → 11 → 7, the last resolved with the reviewers' own suggestions): `mist_cuda_shard_quantization` (`CudaShardQuantization`, writes one shard) and `mist_cuda_checkpoint_quantizer` (`CudaCheckpointQuantizer`, writes the checkpoint directory); `mist_fp8_e4m3_channel_scales` (also gives the KV-cache scales); "layer window" became "single layer" (`CudaLayoutScope::SingleLayer(CudaActivationStoreAndKvPageSize)`, `DecoderLayout::single_layer`, `CudaSingleLayerCalibrationRunner`); `CudaForwardPassPurpose::{Serving, CalibrationStatistics, ActivationStoreAdvanceToNextLayer}`; GPTQ terms `hessian_upper_cholesky_factor`, `working_weights`, `pending_updates`, `group_scales`, `column_of_each_position`, `diagonal_is_zero_at_each_position`; kernels `accumulate_gram_of_rows`, `accumulate_running_absolute_maximum_of_rows`, `accumulate_gptq_block_errors_into_pending_updates`, `sweep_gptq_column_block_to_{fp8_e4m3,nvfp4}`, launch types `OfflineQuantizationKernel*`; `Qwen3_5LmHead::NotInModel`; plan types `ProjectionsReadingOneInput`, `KvCacheScales`, `ProjectionConversion`. Kept on purpose: `hessian_upper_cholesky_factor` (it is H's factor, the sweep runs in reverse instead of factoring H⁻¹), `group_scales` (GPTQ's group = `columns_per_scale`), Gram (the statistic) versus Hessian (its GPTQ role).
  - `CudaCheckpointQuantizer::quantize(dir)` opens the device, quantizes, unloads and closes it; `mist quantize` and the model trials call the same entry point. Only decision families (Decision-2.0, Kev) can be quantized; Clef and generation models are `ModelHasNoQuantizedCheckpoint`.
  - Model trials: a quantized model is provisioned in-process under CUDA (`QuantizedTrialCheckpoint`: a `TempDir`, `CudaCheckpointQuantizer`, then `CheckpointFilePaths::locate` in the directory), outside trial timing, and removed after its device trials (a failed removal is reported with the trial error). Without CUDA its downloaded sources and calibration records are the provisioned files. New trials: calibration records parse into 1,729 expressible requests; quantization plans of both catalogued quantized models (150 quantized / 170 copied for Eos, 400 / 450 for kev-27b); the Eos-NVFP4 codec from its published source; the kev-27b head temperature (1.3195) and full-weight backbone (850 tensors); fetch and the support-ticket decision for both quantized models; capacity plans (Eos-NVFP4 68,796 pages of 393,216 B; kev-27b 3,852 pages of 2 MiB, full 73,728-token context).
  - kev-27b: `Kev27bNvfp4` (`kev-27b-nvfp4`): source `jaredpalmer/kev-27b@af0e6d55` (11 BF16 shards, `head.pt`, `tokenizer.json`), TextModel layout, `Qwen3_5LmHead::NotInModel`; target FP8 attention, NVFP4 (F32 global scales) MLPs for layers 0–55 then FP8, FP8 KV with BF16 scales; 255 options and 73,728 tokens (card: 65,536-token states plus 8,192 per question). `KevBackbone::{FullWeights, LoraAdapted}` replaces `lora_layout()`. The pickle reader gained `None` and `APPEND` (the 27B head uses both). Release `mist quantize kev-27b-nvfp4`: 1,535 s, 2.9 GB peak host memory, 20.37 GB checkpoint; served on the RTX 5090, the support-ticket decision gives returns 0.998, receipt-yes 0.999, urgency-Today 0.725.
  - FP8 E4M3 encoding is computed directly from the f32 bits (round to nearest, ties to even, NaN past 464) instead of scanning 127 codes with `powi`; it equals the scan on all 1,140,850,688 positive f32 magnitudes below 512, both signs, and on NaN, infinity and 600/1e9. The dev profile compiles the host quantization crates (`mist_dtype_bf16`, `mist_dtype_f32`, `mist_dtype_f8_e4m3`, `mist_gptq`, `mist_nvfp4_block_weight_scales`) at opt-level 3: the debug Eos quantization fell from 230 s to 85 s (release: 50 s, about half of it waiting on the GPU). Remaining host hot spots of the 27B run (release perf): the position-major weight transpose (25 %), the FP8 encoder (17 %, now fixed) and the Hessian permutation (9 %); moving the transpose and the permutation to the GPU is the next speed-up.
- `mist quantize <id> --checkpoint-directory <dir>` (`mist_cuda_model_quantizer`): renders the expressible records with the model's own codec, quantizes into a sibling `.mist-quantize-*` directory, copies the non-weight files and renames it into place; a failed run removes it. Eos-0.8B: 50 s on the RTX 5090, 1.4 GB checkpoint. Served with `--checkpoint-directory`, a support-ticket decision gives billing 0.99990 and refund-yes 0.9654, against 0.99994 and 0.9662 from the BF16 model.
- 2026-12-04, fidelity, interruption and computed-once:
  - Fidelity (plan milestone 8): `mist_quantization_fidelity` (`QuantizationFidelity::of_compared_records`: paired bootstrap over whole records, 2,000 resamples as on the Kev card, interval ranks 50 and 1,949, Philox key [0, 0] with Lemire rejection; flipped answers; largest probability difference; a tied answer is `AnswerNotUnique`). `mist quantize` measures and prints it: after writing the checkpoint it streams the expressible `decision-v2/development.jsonl` records (564 records, 672 questions) through the published BF16 layers and through the written ones (`mist_cuda_single_layer_streaming::CudaStreamedDecisionRows`), on the same device session, before renaming the directory into place. One entry point serves `mist quantize` and the trials, so the trials cover the CLI's path and nothing is quantized twice.
  - Release results (RTX 5090, model trials): kev-27b-nvfp4 quantized and measured in 1,601 s, accuracy difference 95 % interval [−0.0120, 0.0030], 7 of 672 answers changed, largest probability difference 0.289; Eos-0.8B-NVFP4 in 76 s, [−0.0061, 0.0212], 38 of 672 flipped, 0.252. Both intervals hold 0, so no AWQ follow-up.
  - `mist_cuda_single_layer_streaming` holds the activation store, its requests and the single-layer runner that shard quantization and fidelity share (`CudaSingleLayerRunner::run` returns `CudaDecisionRowReadouts`; `CudaActivationStore::with_whole_model_kv_page_size`). `CudaShardQuantization` takes the plan instead of deriving it, and returns the readouts of the evaluation requests it advanced through the quantized layers (`CudaDecisionRowReadouts`), which the fidelity pass compares with the streamed reference.
  - One `kev-suites` pin (`mist_kev_suites_pin`) holds the calibration and evaluation files by role; `QuantizedModelCheckpoint.records_pin`, `pins_to_download`; `mist fetch` downloads both splits.
  - `QuantizableModel::of(supported_model)` is the only check that a model is quantizable (Decision-2.0 or Kev with a quantized checkpoint); `CudaCheckpointQuantizer` takes it with the source files, the tokenizer and an interruption flag.
  - Interruption: `mist quantize` announces `mist quantizes <id>`, then SIGINT sets a flag that shard quantization and both fidelity streams check before every layer; the error path drops the sibling directory. A spawned-binary trial interrupts Eos after the announcement and finds the parent directory empty; tiny tests stop the shard quantization and the stream before layer 0 (`mist_cuda_single_layer_streaming_tests`, on the tiny source now shared as `TinyQuantizationSource`). The trials quantize under `CARGO_TARGET_TMPDIR`, and nvcc writes its temporaries under `OUT_DIR` (removed after a successful compilation; an interrupted build leaves them there until the next one), so an interrupted build or test leaves nothing in `/tmp`.
  - Tokenizers are opened once: `mist_tokenizer::OpenedTokenizer` (JSON and model tokenizer); the server, `mist serve`, `mist quantize`, provisioning and the tiny fixtures take or open one; the trials move the provisioned tokenizer into the served model after the checkpoint trials.
  - `make test.cuda` runs one test process at a time (`--test-threads 1`, as the removed nextest profile did): every CUDA backend reserves the whole device budget, so concurrent GPU processes fail to allocate (34 of 1,159 did beside the model trials at the default of 4).
  - Coverage under `cuda` (first complete run: 1,159 processes, 29 functions with unexecuted regions, all in quantization code, all since resolved): `InferenceEngine::step` returns `EngineStepEvents { completed_decision_rows, generation_events }`, so decision-only consumers (the single-layer runner, the tiny decision fixture) handle no generation variant; GPTQ launches are `GptqKernelLaunch` on their own validated path and only the round-dependent calibration launches are `KernelLaunch::Calibration(CalibrationKernelLaunch)`, which `resolve` covers entirely; each `ProjectionsReadingOneInput` declares its `input_width` (the statistic widths come from the plan, not from walking the layout, and the shard no longer re-checks widths); `?` on errors tests cannot raise became combinator chains; errors that cannot arise by construction (a planned tensor missing from the validated checkpoint, a GPU failure) wrap their source with `map_err(Variant)` instead of a context closure; the quantizer copies the non-weight files before any device work, so a missing source file fails in milliseconds and leaves nothing behind; `expressible_records_in_file` (`mist_kev_suite_records`) reads a records file with its path in the error. New tests: a request the engine rejects fails the stream; quantizing with a source file missing from disk, and `mist quantize` into an existing directory (spawned, it also covers the interrupt watcher ending without a signal).
  - `make lint.cuda` (clang-tidy 22.1.8 from nixpkgs `llvmPackages_22.clang-tools`, the pinned `ClangVersion::Clang22_1_8`; the system has none) had 19 findings in the offline quantization kernels, all fixed without changing results (the GPTQ codes stay equal to the host reference bit for bit): the NVFP4 sweep decodes its code with `__nv_cvt_fp4_to_halfraw` instead of a magnitude table; the Gram and pending-update kernels split staging, accumulation and stores into device functions over small argument structs (cognitive complexity, swappable parameters) and widen tile offsets before multiplying; the Cholesky diagonal kernel names its row `diagonal`; atomics and rounding modes include their headers.
  - A failed load gives its device memory back: a tiny backend whose weights are rejected after it reserved the 28 GiB serving arena is followed, in the same process, by a second full reservation (`a_backend_that_fails_to_load_returns_its_device_memory`); dropping the last `CudaDevice` releases the primary context, which the driver resets with all its allocations (`cuda.h`, `cuDevicePrimaryCtxRelease`).
  - Blind naming rounds 131–136 (round 135, an adversarial pass over every name of the session, led to `candidate_minus_reference_accuracy`, `changed_answer_count`, `INTERVAL_{LOWER,UPPER}_SORTED_INDEX`, `expected_option_index_of_each_question`, `quantized_beside_interrupt_watcher` and `watch_for_interrupt`; round 136 read each as intended).
  - Serving after this session's engine changes (`EngineStepEvents`, opened tokenizers): 80 greedy generations of each of the 0.8B, 35B and 27B are byte-identical to `e275829`'s. Same-day table (`bench_table.sh` without the llama.cpp rows, `logs/table-2026-12-04/`, release build of the tree at `47d4152`, same client settings as 2026-12-01), output tok/s at c = 1 / 8 / 32 / 64:

    | Model | mist | vLLM (pinned image) | mist / vLLM |
    |---|---|---|---|
    | Qwen3.5-0.8B | 636 / 4,475 / 11,957 / 16,806 | 605 / 3,794 / 11,517 / 16,016 | 1.05 / 1.18 / 1.04 / 1.05 |
    | Qwen3.6-35B-A3B | 237 / 1,196 / 2,869 / 4,027 | 205 / 1,032 / 2,669 / 3,110 | 1.16 / 1.16 / 1.07 / 1.29 |
    | Qwen3.8-27B | 67 / 468 / 1,134 / 997 | 63 / 457 / 680 / 676 | 1.06 / 1.02 / 1.67 / 1.47 |

    Concurrency clause (per-request P1 decode against half the c = 1 speed): mist holds up to c = 32 / 8 / 32, vLLM up to 32 / 8 / 8. The 27B's c = 32 P1 is 33.8 tok/s against a threshold of 33.65.
  - Decisions were not deterministic (on `main` too): the same Eos-0.8B decision differed between requests and restarts in every question after the first, and `mist quantize` wrote a different checkpoint each run (199 of 626 tensors differed, from layer 0's `out_proj` on). Cause: a segment that starts inside a delta-rule chunk and ends inside a later one (the row after a decision's shared prefix, whose snapshot save splits the step there). `normalize_delta_rule_heads_and_derive_chunk_coefficients` runs one block per chunk, so the block of the first chunk read the open chunk's cached keys and log decays while the block of the last chunk overwrote them, and `gated_delta_rule_heads` then staged the first chunk's open keys from the overwritten cache. compute-sanitizer found nothing (initcheck, racecheck and synccheck see no uninitialized read and no shared-memory race; the hazard is between blocks in global memory). Fix: the backend ends such a segment at the start of its last chunk (`DeltaRuleChunking::segment_ends_split_at_last_chunk_starts`, only for hybrid stacks; a position fixed by the request), and `delta_rule_sequence` traps on a segment that would still violate this. Prefill splits are page-aligned and a page holds 64 tokens, so generation never starts a segment inside a chunk. Tests: a forked decision row reads out as the same row unforked (failed before the fix), the segment rule, and the trap. After the fix every probed decision is identical across requests and restarts, two identical questions score identically, and two `mist quantize` runs of Eos write byte-identical checkpoints (fidelity [−0.0146, 0.0189], 47 of 672 changed, largest probability difference 0.331). The earlier fidelity numbers were measured on the racing kernels. In the coverage-build model trials after the fix: kev-27b-nvfp4 [−0.0135, 0.0044], 10 of 672 changed, largest probability difference 0.136; Eos-0.8B-NVFP4 as in release.
  - Error context: quantization failures name their layer (`LayerNotQuantized`), the projections sharing the failed input (`ProjectionsReadingOneInputNotQuantized`) and the projection (`ProjectionNotQuantized`), proven by a tiny source with an infinite down-projection weight; the stream names its layer (`ActivationsNotStreamedThroughLayer`); the quantizer's directory errors carry their paths and are unit-tested; `ValidatedSafetensorsCheckpoint::tensor` replaces four by-name lookups. The NVFP4 input global scale is computed once per input, and the shard writer encodes scales in the planned dtype (`write_values_from_f32`). The bootstrap interval's lower end was the 51st of 2,000 sorted differences; it is the 50th, as its source states (a test failed first). `mist_command_announcement` owns the lines mist prints when it loads, serves and quantizes; the trials and tests compare and parse through it.
  - Blind naming rounds 137–139: round 137 flagged 8 names (renamed), round 138 flagged 2 and 4 borderline (renamed), round 139 flagged the announcement-parse error and a test name (renamed); its flags on `served_model_id` in `Quantizes` (the catalogue id every subcommand takes) and on `CudaFactoredHessian` (the factor of H, not of its inverse) were checked and kept.
  - Recomputation audit of the quantization path (an independent read of every crate it uses, each finding checked against the code):
    - Fixed: each quantized layer was uploaded twice (the advance pass and a separate stream of the written checkpoint); the evaluation rows now advance beside the calibration rows, and the last layer's readouts of the evaluation requests are the quantized readouts (a tiny test shows they equal streaming the written checkpoint). The embedding was uploaded three times; one store now holds the calibration, quantized-evaluation and reference-evaluation rows. Whole-model KV page sizes are computed once per run; the single-layer runner builds its token set once; NVFP4 scales take the global maximum from the block maxima. Eos-0.8B quantizes to the same bytes and fidelity report after each change.
    - Then fixed, the items first kept:
      - **Each source layer is uploaded once.**
        - `CudaBackend::repurposed` rebuilds only the launches of a loaded backend, for a purpose with the same memory layout (`ForwardPassPurposeNeedsOtherLayoutScope` otherwise).
        - The runner runs a first pass and later passes over one upload (`CudaSingleLayerRunner::run`, `CudaSingleLayerPass`). Shard quantization runs the calibration statistics pass and the reference rows' advancing pass on each source layer's single upload, and returns both readouts (`CudaEvaluationReadouts`).
        - The whole-checkpoint stream (`CudaStreamedDecisionRows`) had no production user left and became the streaming test crate's oracle. Tiny tests show both readouts equal streaming the source and the written checkpoint.
      - **The validated checkpoint keeps the name index validation builds** (`tensors: BTreeMap`).
        - The backend borrows it at load, instead of a per-layer clone of the checkpoint and a per-load index.
        - LoRA adapters, decision heads and the reference model's adapter are joined to their backbone once (`ValidatedSafetensorsCheckpoint::joined`), rejecting a tensor both declare (`TensorInBothCheckpoints`). The reference model's `extend` had overwritten such a tensor silently.
        - Decision-2.0's head reads its tensors by declared name (`Decision2HeadTensor`), not by checkpoint order.
      - **Tensor schemas are derived once per quantization.** The plan keeps the consumed and ignored schemas of source and target (`ConsumedAndIgnoredTensorSchemas::derived_from`), and both validations take them.
        - Validation itself still derives lazily in its declared order, so a checkpoint's own errors keep their precedence (`tensor_whose_byte_length_exceeds_u64_is_rejected`).
      - **Each distinct text is tokenized once per quantization.** Kev and Decision-2.0 render through `DecisionRenderingWithMemoizedTokenization`, and the quantizer renders every calibration and evaluation record with one memoizing tokenizer.
        - The 3,432 training records repeat their instructions and options; Banking77's choice alone has 77 options.
        - Serving keeps one memo per request, because a memo across requests would grow without bound.
      - `ModelMemoryFootprint`, a production crate read only by the capacity-plan test fixtures, moved into that test crate.
  - Blind naming rounds 140–143:
    - Round 141 found nothing misleading; its one ambiguity led to `quantize_and_read_out_evaluation_requests`.
    - Round 142 led to `quantized` readouts and scores (in a decision engine "candidate" names options), `FactoredHessianOfProblem`, `BLOCK_SCALE_REPLACING_ZERO`, `DeltaRuleChunking::NoDeltaRuleLayers` and `Source/TargetWholeModelKvPageNotSized`.
    - Round 143, on this batch's names, led to:
      - `derived_from`;
      - `ForwardPassPurposeNeedsOtherLayoutScope`;
      - the source-layer and quantized-layer advancing passes;
      - `DecisionRenderingWithMemoizedTokenization`;
      - `HeadTensorCountMismatch { declared_tensor_count }`;
      - `shard_path_in_first/second_checkpoint`;
      - four test names.
    - Kept after checking: `ScalarWeight` and `KeyWeight` name the checkpoint's `scalar.weight` and `key.weight`; `GLOBAL_SCALE_REPLACING_NON_FINITE` (a tiny or zero maximum overflows the scale; non-finite source weights fail earlier, `GptqError::NonFiniteWeight`); the "pending round" the `DecisionCodec` trait defines.
  - Blind naming rounds 144–148:
    - Round 144 again flagged `CudaEvaluationReadouts`, which carried the kernels. It now holds only the readouts, the kernels come back beside them (`CudaKernelsAndEvaluationReadouts`), and the quantizer reads that type instead of a copy of its own.
    - Round 145 flagged `WholeModelBytesPerKvPage { source, target }` as one quantity (now `…OfSourceAndTarget`).
    - Round 146 flagged `FactoredHessianOfProblem` as one matrix (now `GptqProblemAndFactoredHessian`).
    - Their ambiguities named:
      - the staging directory and the three nested steps (`written_into_staging`, `written_into_staging_and_measured`, `written_measured_and_moved_into_checkpoint_directory`);
      - `QuantizationInputs`;
      - the store's `*_requests`;
      - `needed_layout_scope`;
      - the runner's readouts in pass order;
      - `HeadTensorValuesNotOnePerDeclaredTensor { declared_tensor_count, value_count }`.
    - Rounds 147 and 148 found no misleading name; their last ambiguities led to `rendered_calibration_requests`, `new_memoizing_tokenizer` and `fidelity_written_to_standard_output`.
  - Verified at `dc97c2c`:
    - The default (946 processes) and CUDA suites pass with full coverage, and clippy and the static check are clean.
    - kev-27b quantizes to the same fidelity report ([−0.0135, 0.0044], 10 of 672, 0.1356) in 2,496 s instead of 2,572 s, its source layers now uploaded once.
    - Eos-0.8B quantizes to the same report ([−0.0146, 0.0189], 47 of 672, 0.3313).
    - 80 generations each of the 0.8B, 35B and 27B are byte-identical to `ed93fef`'s, which checks the backend's new weight lookup.
  - Second recomputation audit of the quantization path (independent, read-only; each finding checked against the code):
    - Fixed:
      - A repurposed backend rebuilds only its forward pass. The readout, logit and hidden-state launches do not depend on the purpose (`CudaRoundLaunches::with_forward_pass_of_purpose`).
      - Identical rendered evaluation requests are streamed once, and their records share the readouts (`DistinctRowsRequests`). The development split renders 6 records identically.
      - The bootstrap derives its rejection bound once per interval instead of once per draw.
    - Not recomputation, but work nobody read:
      - Every pass of every layer read out, downloaded and decoded the final hidden states of every request, about 120,000 readouts per layer, and every layer but the last discarded them.
      - Calibration requests now read out nothing, and evaluation requests read out only through the last layer (`DecisionRowsRequest::without_final_hidden_state_readouts`). The forward pass and the store advance do not depend on readouts.
      - The last layer's quantized pass advanced every calibration row, which no later layer reads. It now advances only the quantized evaluation rows.
    - Blind naming:
      - Round 149, on this batch, flagged two names: `WORDS_PER_PHILOX_STREAM` (the values one word takes, now `PHILOX_WORD_VALUE_COUNT`) and requests "without readouts" that keep their logit readouts (now "without hidden-state readouts").
      - Round 150 found no misleading name.
      - The last layer is now found by identity, not by a position saturated at zero.
    - Verified at `c40da75`:
      - The default (947 processes) and CUDA (1,184 processes) suites pass with full coverage, and clippy and the static check are clean.
      - kev-27b quantizes to the same fidelity report in 2,275 s, down from 2,496 s at `dc97c2c`; most of the saving is the readouts.
      - Eos-0.8B quantizes to the same report in 104 s, down from 127 s.
    - Fixed after the audit (the four literal recomputations it left open):
      - **Layer-independent work of every single-layer backend.** The step capacity is derived once per run (`CudaBackendStepCapacity`, `5fa47dc`). The rotary inverse frequencies and the scaled final norm are encoded once per run (`WeightUploadEncoder`, `cabb7b1`). The cache capacity is derived once per capacity plan, and the runner keeps it with the plan of each backend profile (`CudaBackend::cache_capacity_of_plan`, `6444a09`).
      - **The engine validated the same requests at every pass of every layer.** A pass now validates each request once per validation context (`validated_decision_rows`, `submit_validated_decision_rows`, `DecisionRowsValidationContext`, `d54349a`). An engine whose vocabulary, embedding row count, KV page size or fork page count differs rejects a request validated for another one (`decision_rows_validated_for_another_vocabulary_are_rejected`).
      - **Copied layer-local tensors were encoded for upload twice per layer.** Uploads that read only tensors identical in every loaded checkpoint (the plan's copied tensors) are encoded once per run (`cabb7b1`).
      - **Tensor names were formatted from the same layout structs** by the plan, the writer, the upload encoder and the layout builder. `Fp8E4m3ProjectionWeights` and `Nvfp4ProjectionWeights` now carry their tensor names, formatted once when the layout is derived (`d566c5a`).
      - **Per-layer schema entries derived per kind** (kept in the first audit). No language-model layer had ignored entries, so `Qwen3_5SchemaEntries` is gone, and the ignored schema no longer re-derives every layer (`d566c5a`).
      - **One device arena per single-layer backend.** I first kept this as resource acquisition rather than computation. It is now allocated once: the runner keeps it between layers (`CudaBackend::into_kernels_and_arena`, `ReservedCudaBackend::in_arena`) and frees it once at the end (`CudaSingleLayerRunner::released`).
      - **One engine derivation per pass.** I first kept this as per-pass state. An `InferenceEnginePlan` now holds what an engine derives from its capacity plan and backend profile: the converted page and snapshot sizes, the validated page reservations and the step scheduler. It is derived once per plan. The runner keeps it per backend profile beside the cache capacity, and the server derives it once. Each engine starts from a copy of the plan's unreserved pages and checks that its backend reports the planned profile (`BackendProfileDiffersFromPlan`, `backend_of_another_profile_than_its_plan_is_rejected`).
    - Kept, with the reason:
      - **Repeated reads, not repeated derivations.** These raw bytes are read twice:
        - each quantized projection, for the source upload and for GPTQ's f32 decode;
        - the embedding, for the store gather and the verbatim copy;
        - the small copied files (head, score bias, tokenizer).
        - Each derived value is computed once, and the second read is a page-cache hit at worst.
      - **Copies, not computations.**
        - The tokenizer clone: the trials reuse the provisioned tokenizer after quantizing.
        - The request vectors concatenated for the store.
        - The schema clones validation takes.
        - Tensor names cloned into schema entries and upload sources.
      - **A check, not a second derivation.** The written shard's header is validated against the target schemas after writing. It checks the file serving will read.
      - **Normalization twice.** The vendored tokenizer normalizes inside `encode`, and the round-trip check normalizes once more. Avoiding it would reimplement the tokenizer's pipeline.
      - **The consumed schema and the decoder layout each format their tensor names.** They are different data derived from one architecture: the schema holds the checkpoint's u64 shapes, and the layout holds the device's u32 widths. Deriving the schema from the layout would reject an architecture whose shapes do not fit u32 before the checkpoint's own errors. `tensor_whose_byte_length_exceeds_u64_is_rejected` pins that precedence, so changing it is a spec decision for the user.
    - Blind naming round 151, on this batch (`d5c23a9`):
      - It found a defect I introduced in `cabb7b1`. An upload encoding was reused by its source alone, but the zero upload is encoded at its region's size, so two zero regions of different sizes would have shared one encoding. A failing test came first (`a_reusable_encoding_is_reused_only_for_a_region_of_its_size`); the key now includes the region size. Production has one zero upload (Clef's memory projection bias), and serving starts each load with an empty cache, so nothing served was affected.
      - Renamed:
        - `admitted_decision_rows` submits to admission control, so it is now `admit_validated_decision_rows`.
        - `DecisionRowsAdmissionContext` holds validation's inputs, not admission state, so it is now `DecisionRowsValidationContext`. It is compared by value, not by allocation, and its error is `DecisionRowsValidationContextDiffers`.
        - The NVFP4 tensor-name field `global_scale` is now `weight_global_scale`.
        - `CapacityPlanOfProfile` is now `CapacityPlanAndCacheCapacityOfProfile`.
        - `CalibrationResources` is now `CalibrationStatisticsAndGptqWorkspace`.
        - `SingleLayerPasses` is now `RunnerAndSingleLayerPasses`, with the output checkpoint passed beside it.
      - Its test for "another engine" had passed only because two identical engines held separate allocations of one vocabulary. It now submits to an engine of another vocabulary.
      - Two error messages were wrong. The step capacity comes from the declared context, not the served one. The cache-capacity check counts pages; it lays nothing out.
    - Blind naming round 152, on round 151's renames:
      - Renamed:
        - `admit` and `admit_validated_decision_rows` only submit to admission control, which may queue the request. They are now `submit_for_admission` and `submit_validated_decision_rows_for_admission`.
        - The engine's and the context's `fork_kv_page_count` is a per-fork constant, while `PlannedDecisionFork::fork_kv_page_count()` is one request's count and is 0 when the request is not forked. The constant is now `kv_pages_per_fork`.
        - A planned fork is `planned_fork`, as in `AdmittedDecision`.
        - `gptq` is now `gptq_workspace`.
        - The function that allocates the calibration workspace is now `reserved_calibration_statistics_and_gptq_workspace`.
        - `NVFP4_GLOBAL_SCALE_PARAMETER_NAME` is now `NVFP4_WEIGHT_GLOBAL_SCALE_PARAMETER_NAME`.
        - The test `a_reused_…` is now `a_reusable_encoding_is_reused_only_for_a_region_of_its_size`.
      - Fixed:
        - `DecisionRowsValidationContextDiffers` carries both contexts, the request's and the engine's.
        - The runner reports a request it cannot validate as `RequestNotValidated { request_index }`, apart from `RequestNotSubmitted { request_index }`.
        - The runner kept each validation context twice, once per group and once per request. A pass now keeps one list of validated requests and submits those validated in the engine's context.
        - Validating up front left admission control's own rejection in the runner without a test. `a_request_longer_than_one_sequence_can_hold_fails_its_single_layer_run_naming_the_request` covers it: a prefix of the tiny model's whole declared context plus one row token can never start.
      - Kept: `CalibrationStatisticsAndGptqWorkspace::released` stops at the first free that fails, and a failed quantization drops its workspace unreleased. Both allocations go back to the driver when the last `CudaDevice` drops and releases the primary context, as `a_backend_that_fails_to_load_returns_its_device_memory` shows for the serving arena. A failed `cuMemFree` leaves a context that crash-fast does not try to keep using.
    - Blind naming round 153 found no misleading name. Two ambiguous names were renamed:
      - A pass's `validated_requests` holds one set per validation context it has met, so it is now `validated_requests_of_each_validation_context`.
      - The runner's `completed_decision_rows` returns readout vectors in request order, so it is now `readout_vectors_of_each_request`.
      - It also noted that the rejection test matched any submission error at request 1. The test now pins `RequestCanNeverStart(WorstCaseExceedsMaxKvPagesPerSequence)`.
    - Round 153 found a defect that predates this session: a forked decision of the served context could never start.
      - A fork snapshot is a second recurrent state. Its pages were added to the worst-case token count and carved out of the sequence's KV pages, so they counted against the per-sequence page-table limit, although they never enter the page table.
      - On the tiny long-context plan (32 pages per sequence), a forked request of exactly the served context was rejected with `WorstCaseExceedsMaxKvPagesPerSequence { worst_case_kv_pages: 33, max_kv_pages_per_sequence: 32 }`. A failing test came first: `forked_decision_rows_of_the_served_context_read_what_they_read_alone`.
      - Now the demand counts the snapshot pages apart from the KV cache (`kv_page_demand(worst_case_sequence_tokens, private_snapshot_kv_page_count)`, `AdmissionController::submit`). The reservation holds them as `private_snapshot_kv_pages`, which the fork takes whole and gives back at its end. The worst case is the request's tokens alone. The validation context no longer holds the KV page size, which validation stopped reading.
      - The total demand of a forked decision is unchanged. Only which pages the per-sequence limit counts changed.
      - The served context still reserves one recurrent state per request. A forked decision needs two, so a page-limited plan would hold one fewer page's worth of context for it. No catalogued decision model is page-limited: kev-27b holds 3,852 pages for its 1,152-page context, Clef Flash 6,503 for 256, Eos 68,796 for 256 and Kai 3,874 for 128. Only Qwen3.8-27B is page-limited, and it is a generation model, which does not fork.
    - Blind naming round 154 found no misleading name. It led to these changes:
      - **Renames.** The snapshot count is `private_snapshot_kv_page_count`, which separates it from the prefix cache's snapshots and from page lists. Its error is `PrivateSnapshotKvPageCountExceedsU64`. The fork's pages are `snapshot_kv_pages`, as `RecurrentStateSource::Snapshot` names them, and the planned count is `snapshot_kv_page_count`.
      - **A defect my fork change introduced.** Once snapshot pages left the per-sequence check, a forked decision on a page-limited plan could demand more pages than the device holds. The queue then rejected it as over capacity, which callers retry. The single-layer runner would have stepped an idle engine forever. `kv_page_demand` now rejects a demand above every page of the device as `RequestCanNeverStart(DemandExceedsEveryKvPage)`, with a failing test first (`demand_beyond_every_kv_page_is_rejected`).
      - **A defensive carve.** The fork was carved from the recurrent-state pages with `saturating_sub`, which would have handed a short reservation's every page to the fork. The reservation now holds the snapshot pages in their own vector (`SequenceReservation::private_snapshot_kv_pages`), and the fork takes it whole (`DecisionFork::taking_private_snapshot_kv_pages`). Nothing is split by arithmetic, and an unforked sequence's empty vector returns through its memory.
    - Blind naming round 155, on round 154's names:
      - It found one misleading name. `AdmittedSequenceMemory.private_snapshot_kv_pages` is always empty: the fork takes the pages before the memory is built. It is now `untaken_private_snapshot_kv_pages`. It stays a container, so pages the fork does not take still return at the sequence's end.
      - The `KvPageDemand` getters return counts, so they are now `kv_cache_page_count`, `recurrent_state_page_count` and `private_snapshot_kv_page_count`. Round 156 read them, the untaken vector and the fork's taking as intended. Its one note made the demand's field `private_snapshot` singular, like its sibling page counts.
      - It found no correctness defect.
      - Kept: `without_shared_kv_pages` subtracts saturating. The shared prefix is never longer than the worst case it is part of, so the bound holds by construction, as for the crate's other page arithmetic.
    - Blind naming round 157, a closing pass over every name from `36b46f3` to `4d6fac2`:
      - It judged 57 of 60 listed names accurate, plus 6 unlisted names from the range, and found no misleading name and no defect. With round 156 that makes two rounds in a row without a misleading name, which ends the naming loop for this batch.
      - Its three ambiguities were applied:
        - The engine's check-free path is `submit_decision_rows_validated_for_engine`; `…_for_admission` did not tell it apart from the public `submit_validated_decision_rows`.
        - The per-fork constant is `snapshot_kv_pages_per_fork`, the only name for the snapshot's size that lacked "snapshot".
        - The runner test is `a_request_longer_than_one_sequence_can_hold_fails_its_single_layer_run_naming_the_request`, as the engine's own test words it.
      - The `# Errors` docs of `validated_decision_rows`, `submit_decision_rows` and `submit_generation` now name the token the vocabulary assigns nothing to.
    - Verified at `4d6fac2` (release build; `a819689` after it changes only names and docs):
      - **Serving identity.** 80 generations each of the 0.8B, 35B and 27B are byte-identical to `ed93fef`'s.
      - **Throughput against vLLM.** Same day, same client settings as 2026-12-04 (`bench_table.sh` without the llama.cpp rows; `logs/table-2026-12-05-4d6fac2/`). Output tok/s at c = 1 / 8 / 32 / 64:

        | Model | mist | vLLM (pinned image) | mist / vLLM |
        |---|---|---|---|
        | Qwen3.5-0.8B | 635 / 4,452 / 11,912 / 16,653 | 604 / 3,802 / 11,385 / 15,918 | 1.05 / 1.17 / 1.05 / 1.05 |
        | Qwen3.6-35B-A3B | 237 / 1,193 / 2,847 / 4,016 | 205 / 1,037 / 2,677 / 3,071 | 1.16 / 1.15 / 1.06 / 1.31 |
        | Qwen3.8-27B | 67 / 467 / 1,129 / 995 | 62 / 456 / 678 / 677 | 1.08 / 1.02 / 1.67 / 1.47 |

      - **Concurrency clause** (per-request P1 decode against half the c = 1 speed): mist holds up to c = 32 / 8 / 32, vLLM up to 32 / 8 / 8.
      - The table script exits 1 after its last row: its exit trap's `kill -INT` of the already-stopped mist server fails under `set -e`. Every file holds its four rows.
      - **Suites at `28a9e7d`.**
        - Default: 949 processes, no finding.
        - CUDA: 1,186 processes, with one finding. The runner's non-over-capacity submission arm had no test once validation moved ahead of submission (`d54349a`). `a_request_longer_than_one_sequence_can_hold_fails_its_single_layer_run_naming_the_request` (`fe86aa5`) covers it.
        - Model trials: kev-27b quantized to the same fidelity report in 2,299 s, Eos in 105 s.
    - Verified at `d813ca1`: fmt, clang-tidy, clippy in both configurations and the static check are clean. The default (951 processes) and CUDA (1,190 processes) suites pass with full coverage. The model trials give the same fidelity reports: kev-27b [−0.0135, 0.0044], 10 of 672, 0.1356, in 2,262 s; Eos [−0.0146, 0.0189], 47 of 672, 0.3313, in 101 s.
  - Whole-project audits after `2bb6fff` (five read-only passes: blind naming over every name the branch added, in three crate groups; the project's rules; resources and spawned processes). Each finding was checked against the code before acting.
    - **Resources (goal 8).**
      - Fixed:
        - An `EngineThread` dropped without `shutdown()` left its thread running with the backend and the device. This happened on start-up failures after the engine was ready, and in fixtures that kept only a client. Dropping one now requests shutdown and joins, re-raising a panic. A failing test came first (`dropped_engine_thread_stops_its_engine`), and the HTTP fixtures return their router together with its engine thread.
        - Synchronous trials join their thread and judge the time limit afterwards, so a slow trial no longer detaches with its directories and children.
        - The interrupt trial kills and reaps `mist quantize` when it cannot signal it.
        - `mist quantize` notifies its interrupt watcher from a drop guard, so a panic unwinds instead of hanging.
        - The kernel build removes nvcc's temporary directory on failure too.
      - Kept: the quantizer's GPTQ and statistics workspaces are released explicitly on success. On a failure they go back to the driver with the primary context when the last `CudaDevice` drops (`a_backend_that_fails_to_load_returns_its_device_memory`).
    - **Spawned binaries (goal 9).**
      - Refusing an existing directory now runs `MistQuantize` in process.
      - The unreachable-hub case is tested on the hub client, which now takes a declared hub; production keeps hf-hub's environment.
      - The spawned failure tests are the tests of `main`'s exit code, one per configuration: `main_exits_with_failure_when_fetching_from_a_hub_nothing_listens_on` (default, where `fetch` is the only subcommand) and `main_exits_with_failure_when_serving_an_uncached_model` (CUDA). The signal tests stay spawned. Removing the fetch test in `29930c3` was a mistake: it was the only test of `main` without CUDA, and `make test` at `107a3e9` reported `main`, `MistCommand::run` and the fetch download error uncovered. It was restored with the same bound-then-released address as the hub client's test, instead of port 1.
    - **Defects found by the naming passes**, each with a failing test first where one could be written:
      - bfloat16 rounding turned NaNs with a payload into −0 or infinity;
      - `consecutive_sub_regions` did not check its region;
      - `every_token_id` marked whole 32-bit words;
      - the shard writer marked a tensor written before its write succeeded;
      - the Kev adapter trial skipped validation when its layout failed;
      - the GPTQ sweep reported two different mistakes as one;
      - the projection weights could be built with names that disagree with their module (now `#[non_exhaustive]`);
      - an FP8 fallback that could never fire;
      - two misattributed errors.
      - No failing test is possible for the shard writer's ordering or for the quantize watcher's panic path: neither a write failure nor a panic can be provoked without fault injection.
    - **Renames:** about 30 from the whole-branch naming passes, listed in `f6b2804`.
    - **Rules.**
      - The bench's fake writer became a real pipe without a reader.
      - The tool-name limit cites `OpenAI`'s published schema.
      - `make` depends on a fetched copy of `Cargo.lock` instead of a phony `fetch`.
      - Kept:
        - The engine's dropped channel sends (`.ok()`): their only failure is a receiver that stopped listening, and the spec's "an admitted request always completes" means the engine carries on.
        - The admission tests' `&str` payload: real empty prompt tokens, not a simulated dependency.
        - `ArenaCursor` keeping its first error, which the layout reports.
        - `mist_command_announcement` parsing mist's own declared announcement format.
    - **Constants state their sources** (the rules audit counted 98 undocumented production constants, about 20 kernel `constexpr` values and 56 in test code). Three source passes added only `///` lines. I checked a sample of each pass against the evidence it cited:
      - the CUDA driver attribute ids and limits against `cuda.h` and CCCL's `sm_120` traits in the pinned toolkit 13.2;
      - the tuning constants against their TODO.md sweeps;
      - the model strings and tensor names against the cached pinned snapshots;
      - vLLM's defaults against its `v0.34.0` sources;
      - the zip signatures against PKWARE's APPNOTE;
      - the E2M1 values against OCP MX 1.0.
      - One value has no recorded reason: the fixture's 0x57 seeded block-scale codes. Its doc states what it spans and that stopping below 16 is the fixture's own choice.
      - Weaker sources, named in their docs:
        - three attention tile sizes recorded as design choices without a sweep;
        - the 256-byte allocation alignment, which is stated in the CUDA 12.9 guide;
        - the four warp schedulers, from the Profiling Guide's general description.
    - **Naming rounds 158–172** (each recorded in its commit; a batch closed after two clean rounds: 159–160, 165–166, 171–172). The decisions they produced:
      - **Engine threads.** Every holder of an engine thread shuts it down and returns its outcome; `MistServer::serve` announces that it serves and always shuts its engine down, returning the serving failure, the engine thread's, or `ServingAndEngineThreadFailed` with both. Drop only joins, so no thread is orphaned; it is reached with a live engine only while a panic unwinds, which the lints confine to vendored code (C-DTOR-FAIL). `ThreadAlreadyJoined` stays: Drop needs the handle in an `Option`.
      - **Startup order.** `mist serve` and the served-model fixture bind their listener before loading, so an unbindable port fails before an engine exists. The JSON-object output format compiles before the engine starts, in `TokenConstraintCompilerWithJsonObjectFormat`, which keeps the compiler and the format it built together.
      - **Warm-up token.** Every model declares it (`<|endoftext|>`); a trial checks the declaration against all 9 published tokenizers.
      - **Device release.** Every production use of the device ends with `CudaDevice::verify_only_visible_released`, which reads the primary context's state (`cuDevicePrimaryCtxGetState`): `mist serve`, the quantizer, `CudaServingDevice::open` after a failure, and the served-model fixture. `mist_cuda_device_release_check` provides the always and failure-only checks. Opening no longer makes the context current, so nothing can fail after the retain. No error owns a device.
      - **Defects fixed, each with a failing test first:** an empty GPTQ sweep block was reported as outside its columns (`SweepGptqColumnBlockEmpty`); the decision HTTP fixture discarded its engine thread.
      - **Kept:** a failure path may drop a `CudaBackend` without `close`; its memory returns when the last `CudaDevice` drops (`a_backend_that_fails_to_load_returns_its_device_memory`). The combined serving variant keeps two `Box<Self>` fields, the serving failure named in its message as the error-chain rule asks.
    - **Whole-project audits at `a0c63a2`** (read-only: a rules audit over all 2,129 Rust and CUDA files, and a whole-lifecycle recomputation audit of `mist serve`, `mist quantize`, `mist fetch` and the trials). Each finding is checked in the code before it is acted on. Backlog, worked in this order:
      - Fixed in the first batch:
        - a test helper that returned `String` errors now returns the constraint's typed error and pins the rejected token;
        - the KV page lookup returned `None` for five causes and dropped a typed region error; it is now `kv_page_region`, returning `KvPageOutsidePool`, `KvPageExceedsUsize`, `KvPageByteOffsetOverflow` or `KvPageOutsidePoolRegion`;
        - the unpickler merged five tensor-rebuild failures into `PickleStackValueUnexpected`; each now has its own variant.
      - Fixed in the second batch:
        - **The prefix cache fails instead of ignoring.**
          - Unknown node ids, releases of unretained nodes, and counters that would overflow or underflow each return a `PrefixCacheError` variant naming the node or counter.
          - `KvMemory` wraps each one by where it happened (`KvMemoryError`), and the admission controller by what it was doing.
          - The engine treats these as engine failures, not request rejections. `submit_*` return `Result<Result<id, rejection>, engine failure>`; the engine loop replies with the inner result and stops on the outer one.
          - A backend that returns fewer outputs than the step scheduled used to drop the sequence silently. Outputs are now paired with the scheduled sequences in one place, and any count mismatch is `BackendOutputCountMismatch`.
        - **`openai_sampling` names every conflicting or missing sampling parameter.** `SamplingParametersWithGreedyDecoding` and `SamplingParametersMissing` carry the full list. The API's error codes are unchanged.
        - **llguidance gets the end-of-generation token the model declares.**
          - The three generation models' `tokenizer_config.json` at their pins declare `eos_token` `<|im_end|>` (248046). The factory gave llguidance the lowest id, `<|endoftext|>` (248044), as its primary end token.
          - llguidance allows only its primary end token while a lexeme can end at end of generation but the grammar is not yet complete. A Lark `stop=""` lexeme followed by more grammar shows it: with the lowest id only `<|endoftext|>` was allowed.
          - Each variant now declares `eos_token` and `further_eos_tokens` with their published sources. `EndOfGenerationTokenIds` carries the declared one first, and an empty set can no longer be built, so `NoEndOfGenerationTokenId` is gone.
        - Gates after the batch: clippy in both configurations and the static check are clean; the default suite (965 processes) and the CUDA suite (1,215) pass with full coverage.
      - Fixed in the third batch, each with bit-for-bit the same output:
        - **R2, Clef lexical options.** The codec computes the lexical options of the two fixed yes-or-no option spans once, when it is built. Within a request, an option span repeated across questions is computed once. The prior test now also asks a question that repeats another's options.
        - **R3, step metadata offsets.** The layout records each metadata region's offset in its span once; the backend no longer re-derives 11 offsets every round.
        - **R4, recurrent-state page count.** The fragment map stores it as `usize`, so the per-step conversion is gone. The page-ordinal check keeps its `TryFromIntError` source.
        - **R6, vocabulary check.** The backend already restricts the highest logit to the vocabulary, so the engine re-checks only full logit rows (`ModelLogits`).
        - **R7, sampler.** Each logit is scaled by the temperature once, and the nucleus mass is computed once per sample.
        - **R10, `/v1/capacity`.** The plan's JSON is encoded once, before the engine starts, and served as is.
        - The extra layout fields pushed `mist serve`'s future past clippy's 16 KiB `large_futures` limit. The model server's start future is boxed, as clippy suggests.
        - `ArenaCursor`'s `u32` and `usize` checks are one generic `checked_value`, covered by the existing width test.
      - Fixed in the fourth batch, each with bit-for-bit the same output:
        - **S4, Clef head shapes.** The tensor widths are derived once per schema, not per tensor. The attention in-projection blocks, question types and residual feature blocks are constants sourced from Clef's published `joint_schema_model.py`. The type embedding's three-block split has its own error variant.
        - **S5, startup token lookups.** `MemoizingTokenizer` memoizes token-id lookups too, and the chat markers, end-of-generation tokens and warm-up token resolve through one memo.
        - **R1, fixed chat-template text.** `ChatPrompt` keeps template text as `FixedText(&'static str)` and merges it with neighbouring text exactly as before, so token ids do not change. `FixedTextTokenIds` encodes every `QwenFixedText` once at startup, and a prompt reads its fixed segments from that table. A text the vocabulary cannot encode fails only the prompts that use it, as before.
        - **Constants with stated sources.** Every model variant names the published files its dimensions come from, each value checked against them. So do the format constants (pickle, zip, bfloat16, `CUlaunchAttribute`, CUDA versions), SplitMix64, Philox, the Clef and Decision-2.0 heads and limits, and the benchmark percentiles. Bitset words use `u32::BITS`.
      - Fixed in the fifth batch:
        - **S6, Hugging Face clients.** `HuggingFaceHubClient` builds its client once. `mist fetch`, `CheckpointFilePaths::cached` and the trial provisioning each build one downloader or cache lookup for all their pins.
        - **S7, fragment byte counts.** The delta-net state fragment byte counts are converted to `u64` once per model, not per layer.
        - **Q4, evaluation records.** Identical evaluation records are deduplicated before rendering (`DistinctRequests`, now generic). Each distinct request is rendered and scored once, and every record compares its own labels with those scores.
      - **Blind naming round 173**, over the names of batches 2–5. Applied, each checked in the code:
        - The prefix cache: `cache_and_retain_kv_page` (it finds or inserts the page, then retains it), `increment_child_count` / `decrement_child_count`, `next_use_tick` and `UseTickOverflow`, `NodeOfKeyNotCached`, `ParentNodeNotCached { parent_node_id }`, and `PrefixNodeAfterRelease { retain_count_is_zero, childless, held_page_count }`. A node holds its KV page plus its snapshot pages, so the count is `held_page_count`.
        - The failures an engine cannot recover from read as failures, not rejections: `AdmissionFailedOnSubmission`, `FinishedSequenceReleaseFailed`, `QueuedRequestReservationFailed`, `SubmittedRequestReservationFailed` and `FilledKvPageCachingFailed`. `ResumablePrefixNotLookedUp` read as a cache miss and is `ResumablePrefixLookupFailed`. The other KV-memory variants keep the project's `…Not…` form, since clippy rejects an enum whose variants all end in `Failed`.
        - `RequestRejectedOnSubmission` beside `EngineFailedOnSubmission`; `enqueue`, `submit_with_demand` and `try_admit_queued_request`; `worst_case_token_count`.
        - `ModelLogits::{HighestVocabularyLogit, FullLogitRow}`; `advance_with_readout_vectors` / `advance_with_readout_output`; `EndOfGenerationTokenTexts::further_tokens`, matching the ids.
        - Clef: `ClefOptionLexicalVectors { projected_mean, normalized_mean }`, `option_lexical_vectors` and `memoized_option_lexical_vectors`, `ClefRequestLexicalVectors { fixed, of_request, .. }`, `ClefHeadTensorWidths { backbone_hidden, head_width, .. }`, and the `…_COUNT` constants.
        - `CudaStepMetadataRegionByteOffsets` and `region_byte_offset`; `QwenFixedText::{AssistantRoleAndLineEnd, SystemRoleAndLineEnd}`; `HubClientNotCreated`; two test names.
      - Kept: `ArenaCursor::checked_value`, like its `checked_*` siblings, records the failure and the layout fails at its end. `private_snapshot_kv_page_count` matches the reservation field it fills. The nested `Result` uses one error type because each crate has one.
      - **Blind naming round 174**, on round 173's names. Applied, each checked in the code: `AdmissionControllerFailedOnSubmission` ("admission failed" read as a rejection); `SubmittedRequestKvMemoryFailed` / `QueuedRequestKvMemoryFailed` ("reservation failed" read as a capacity outcome); `checked_held_page_count` (its `None` is an overflow); `record_eviction`, `record_release`, `record_retain`; `KeyIndexedNodeNotCached`; `admit_or_requeue_queued_request` returning `QueuedRequestAdmission::{Admitted, RequeuedAtFront}` instead of a `bool`, with the queue drained without a seed value; `EndOfGenerationTokenIds::all_token_ids`; `joint_head_width`; `QwenFixedText::{FunctionClosingTagLine, ParameterClosingTagLine}`. Not applied: names from before this batch (`evictable_page_count`, `attach_snapshot`, `completed_decision_rows`, `decoded_output_embedding_rows`), and readings the code contradicts (`HighestVocabularyLogit` keeps its token id; tests name any typed error "rejected").
      - **Blind naming round 175**, on round 174's names. Applied, each checked in the code:
        - `checked_owned_page_count`: "held" read as retained.
        - `evict_node`, `release_node`, `retain_node`: "record" read as logging. They pair with the public `release` and `retain`.
        - `last_use_tick`, matching `next_use_tick`.
        - Clef's `joint_head_hidden`, `attention_in_projection_output` and `residual_scorer_input`.
        - `QwenFixedText::LineEndAndParameterClosingTagLine`: the text starts with `\n`.
      - Kept: the admission-controller variants, `KeyIndexedNodeNotCached` (like its `…NotCached` siblings), `QueuedRequestAdmission`, and `EndOfGenerationTokenIds`. Each was read as the code means it.
      - Fixed in the sixth batch:
        - **S2, layout and schemas derived once.** `ModelArchitecture::checked_decoder_layout_and_tensor_schemas` derives both in one pass. Each tensor name is formatted once and fed to both, and callers keep the pair: the servers, the quantization plan, the Kev backbone and the reference models. Checkpoint validation and synthetic shards take the derived `ConsumedAndIgnoredTensorSchemas`. The `CheckpointTensorSchemas` trait is gone: the Clef head, the Decision-2.0 head and the LoRA adapter each return their schemas directly.
        - **S3, model-wide values once per model.** Attention and delta-net widths come from the decoder shapes. MLP dimensions, expert in-layer paths and the expert NVFP4 row bytes are computed once per derivation, not per layer or expert.
        - **Q5, whole rows once per tensor.** `WeightRows` checks a decoded source tensor once. GPTQ, the FP8 and NVFP4 scales and the device sweep read its counts instead of re-checking them. GPTQ's `PositionMajorWeights` carries the counts to the sweep, which still checks that the weights and the Hessian have one column count.
        - **Q2, calibration requests validated once.** Request sets (`CudaSingleLayerRequests`) are shared by the passes that advance them. `InferenceEngine::replanned_decision_rows` re-plans a request validated by one engine for another engine with the same vocabulary and embedding, without repeating the row and token checks. Any other vocabulary or embedding is rejected.
      - **Blind naming round 176**, over the sixth batch's names. Applied, each checked in the code:
        - `Qwen3_5Mlp::checked_mlp_of_each_layer`: `checked_layers` read as whole decoder layers.
        - The mixture of experts: `ExpertsCommonToEveryLayer` ("of every layer" read as indexed by layer), `projection_paths_of_each_expert`, `shared_expert_gate_or_up_shape` / `shared_expert_down_shape`, and `SwigluProjectionPaths { gate, up, down }` in place of a `[String; 3]`.
        - `LoraAdaptedDecoder::adapter_tensor_schemas`: the struct holds layouts, and its schemas cover only the adapter.
        - `PositionMajorWeights::{weight_column_count, weight_row_count}`: after the transpose, the bare counts read either way.
        - `ValidatedRequestsOfValidationContext` and `validations_of_each_validation_context`: a bare "context" read as a context window.
        - The quantizer: `RunnerPurposesAndRequests`, `evaluation_requests_before_the_last_layer` / `evaluation_requests_at_the_last_layer`, `run_through_quantized_layer` and `calibration_pass_unless_last_layer`.
        - `checked_consumed_schema_entries_of_projections`, `unquantized_weight_dtype`, `edit`, and the two overflow tests named for products that overflow.
      - Kept: the `…LayoutAndSchemasNotDerivable` variants, since zero dimensions and uneven heads also fail. `RequestNotRevalidated` stays, matching `RequestNotValidated`. Names from before this batch were not changed: `whole_model_bytes_per_kv_page`, `adapted_decoder_layout`, `ProjectionAdaptation`, `reference_evaluation_requests`, and the `…read_what_they_read_alone` tests.
      - **Blind naming round 177**, on round 176's names. Applied, each checked in the code:
        - `ActOrderColumnMajorWeights` and `GptqProblem::act_order_column_major_weights`, with `input_column_count` and `output_row_count`. "Position" read as a token position. The quantizer already called these weights act-order column-major.
        - `LayerInvariantExpertLayout`: "experts common to every layer" read as the shared expert.
        - `advance_passes_through_quantized_layer`.
        - `evaluation_requests_without_hidden_state_readouts` / `…_with_hidden_state_readouts`: named for what the sets hold, not for the layer that picks them.
      - Kept: `checked_` for overflow-checked results, the codebase-wide convention. `checked_mlp_of_each_layer`, since layout functions are named for their layout. `ValidatedRequestsOfValidationContext`, which names the engine's `DecisionRowsValidationContext`.
      - **Blind naming round 178**, on round 177's names. Clean: each item read as the code means it. The remaining suggestions were for names from before this batch (`expert_gate_or_up_shape`, `experts_per_token`) or swaps between equally clear names.
      - **Blind naming round 179**, over the final names of the sixth batch. Applied, each checked in the code:
        - `InferenceEngine::validated_decision_rows_from_another_engine` and `RequestNotValidatedFromAnotherEngine`: "revalidated" read as repeating every check, but the method re-plans when the vocabulary and embedding match.
        - `KevBackboneLayoutAndSchemas`: it now carries the backbone's schemas.
        - `DecoderLayoutAndTensorSchemasNotDerivable`, matching the method it reports on.
      - Kept: `validations_of_each_validation_context`, whose key is the whole validation context. `WeightRows::of_whole_rows`, like `Nvfp4RowBytes::of_input_columns`. `adapted_decoder_layout` and `modules_of_each_layer`, from before this batch.
      - **Blind naming round 180**, on round 179's names. `validated_decision_rows_from_another_engine` still read as full validation, and both rounds proposed "replanned". It also exposed a fallback: for another vocabulary the method validated the request in full. It is now `InferenceEngine::replanned_decision_rows`. It re-plans for the same vocabulary and embedding and otherwise returns `DecisionRowsValidationContextDiffers`. Its streaming error is `RequestNotReplanned`. Kept: `KevBackboneLayoutAndSchemas` and `DecoderLayoutAndTensorSchemasNotDerivable`, read as meant.
      - **Blind naming round 181**, on round 180's names. Clean: `replanned_decision_rows` was read as meant. The other suggestions were for `DecisionRowsValidationContextDiffers`, which predates this batch, and for `RequestNotReplanned`, which matches its sibling `RequestNotValidated`.
      - **Blind naming round 182**, over the final names of the sixth batch. One misreading: `TinyModelAfterServing` read as a live model, so it is now `TinyModelServedThenUnloaded`. Everything else was read as meant or repeated earlier rounds.
      - **Gates at `b99a19d`.** The CUDA suite (1,219 processes) passed. The default suite found `ActOrderColumnMajorWeights::input_column_count` unexecuted, because only the device sweep checks it. The host GPTQ reference now makes the same check, so the weights and the Hessian must share one column count there too, and a test covers it.
      - **Blind naming rounds 183 and 184**, both clean: every item was read as the code means it. Round 183 covered `TinyModelServedThenUnloaded` and the reference's `WeightColumnsDifferFromHessian`. Round 184 covered all the sixth batch's names. Its suggestions reversed earlier rounds' choices (`LayerInvariantExpertLayout` back to "common to every layer"), or replaced names that match their types or predate the batch.
      - **Gates at `15a90ce`.** fmt, clang-tidy, clippy in both configurations and the static check are clean. The default suite (970 processes) and the CUDA suite (1,220 processes) pass with full coverage and no finding.
      - Q3, R5 and NVFP4 row bytes are fixed in the seventh batch below: the goal requires nothing computed twice.
      - Kept, with reasons:
        - Clef's empty device-row lookup: a tensor the readout program does not read on the device has no device rows.
        - The UTF-8 prefix validated twice (R8): `unsafe` is denied.
        - Normalization done twice per encode (R9): the vendored tokenizer's stages are private.
        - The written shard re-validated against its schemas (Q1): that is the check of the file on disk.
        - The trials re-deriving what they test (T1–T3).
        - The FFI crates' own lint lists: they must allow `unsafe`.
        - `clippy.toml`'s unwrap in tests: it dates from the first commit.
        - clang-tidy's disabled C-array checks: device code needs them.
      - Decisions for the user, not code defects:
        - Temperatures from the checkpoint versus OpenJev's README calibration, and Decision-2.0's `"calibration": null` read as 1.0.
        - Which device to serve on when exactly one is visible: the spec's "nothing picks the only one found".
        - The OpenAI optional-field defaults, and empty strings treated as absent where the model authors' code does so.
        - llguidance parsing the tokenizer again (S1), which only reimplementing its byte-level table would avoid.
      - Fixed in the seventh batch (`ee5cbc2`–`85f7cc8`), each with bit-for-bit the same serving output:
        - A round's forward pass queues behind its readouts and the round synchronizes once at its end (`ee5cbc2`), removing a host round trip between the forward pass and the logits.
        - When every sequence brings one new token, one launch convolves the delta net's inputs, derives its token gates and its chunk coefficients (`efdacd8`); other rounds keep the two launches, and both share their device code.
        - **NVFP4 row bytes** (`60e9590`, `75bec01`, `389c3fb`, `83b15f0`): a projection's input is a `ProjectionInputWidth`, built only from its columns, which derives its `Nvfp4RowBytes` once. The memory layout, shard quantization and forward pass read them from the shape; the device weight regions and the MoE workspace widths carry them into every NVFP4 launch's validation and grid (the kernels derive their strides from the column count). The MoE layout holds one `ExpertProjectionWidths` and derives both expert shapes from it.
        - **R5, launch geometry** (`3e3b4e0`): a launch list keeps one `LaunchGeometry` per distinct launch without its buffers (`WithoutBuffers` zeroes every device region), so equal launches share one fixed shape, computed when the list is built, and each launch is planned once per round (`RoundPlannedLaunches`). `ForwardPassRoundCounts` memoizes each token product once per round. The plain step capacity stays in the list, so the backend stays `Sync`.
        - **Q3, one backend per canonical layer layout** (`1dd9ded`, `062f728`, `a014d4e`, `fa01a57`): `MapTensorNames` maps every tensor name of a decoder layout, a CUDA memory layout and its weight uploads. `LayoutCanonicalization` names each tensor by its first-use ordinal. The single-layer runner caches each layer backend's state canonically named, keyed by the canonical layout and the first pass's purpose; a later layer of the same key renames the state to its own tensors and reloads it into the same arena (`CudaBackend::reloaded`), reusing the launches of every purpose already built. A test lays out single layers of full-attention, hybrid, FP8 and NVFP4, mixture-of-experts and LoRA-adapted models and checks that one layer's memory layout, renamed through the canonical names, equals every same-layout layer's.
        - Gates at `54d3cad` found `WeightUploadSource::Zeros` unrenamed under the default suite: single-layer layouts never hold a readout program's zero bias. It now shares one arm with `RotaryInverseFrequencies`, the two sources that hold no tensor name.
      - **Blind naming rounds 185–204**, by blind reviewers. Their decisions: Rounds 203 and 204 found every name clear, which closes the batch. The rule they settled: kernels whose rows are always the round's tokens (the norms, SwiGLUs and token quantizations) count `token_count`; projections keep `row_count`, since they also run over chunk and batch rows. The decisions:
        - 185: `DeriveDeltaRuleInputs`, `DeltaRuleInputLaunches`, `KernelLaunchListEntry::{DeltaRuleInputs, Single}`, `RoundWorkNotCompleted`.
        - 186–187: the delta-rule input errors named for what they compare, `Nvfp4RowBytes.columns`, `ProjectionInputQuantization::Nvfp4.input_row_bytes`.
        - 188–189: `RoundPlannedLaunches`, `DeltaRuleInputPlannedLaunches`, `geometry_index`, `ArenaBoundCudaBackendState` (it holds absolute device addresses), `CudaBackendParts` and `into_parts` (nothing is freed).
        - 190: `RoundPlannedLaunches::single_launches`, `ArenaNotWhereBackendStateWasLaidOut`, `round_launches_of_purposes_other_than_backend_state`, match bindings named after their variants.
        - 191: `LayoutCanonicalization { canonically_named_layout, canonical_name_of_each_tensor }`, so one identifier no longer names two types in the runner.
        - 192: the renaming test's `canonicalization`, `whole_model_memory_layout`, `same_canonical_layout_pairs` and whole-model bindings; `LayoutCanonicalization::tensor_name_of_each_canonical_name` replaces the inversions the runner and the test each built; `CudaSingleLayerRunner::run` documents an engine it cannot create. Kept: `size_of::<u16>()` for a BF16 element, the codebase-wide spelling.
        - 193: `CudaBackend::repurposed` lost its same-purpose shortcut, which the seeded runner never reached; the renaming test builds each layer's memory layout and inverse name map once.
        - 194: `CudaBackend::repurposed_with_rebuilt_forward_pass_launches` beside `repurposed_with_round_launches`, `CachedBackendStateCanonicalNameNotInLayoutCanonicalization`, the test's `later_layer` / `earlier_layers`.
        - 195: names clean; the `# Errors` docs of `CudaBackend::load`, `repurposed_with_rebuilt_forward_pass_launches` and `CudaForwardPassBuilder::into_launch_list` now list every failure of building a forward pass.
        - 196: per-warp short-tile staging and the staging warp count read as meant; the BF16 staging function takes `chunk_in_segment` like its NVFP4 sibling; `MMA_ROW_GRID_TILE_STAGING_WARPS` states why two warps.
        - 197: the BF16 short tile's multiply-accumulate takes `chunk_k_groups_in_segment` like its NVFP4 sibling; `CudaBackend::load`'s doc lists its readout-program failures; the fragment errors say a count is zero or past 32 bits.
        - 198: the short tiles' multiply-accumulate takes `segment_k_groups_from_chunk_start` (the k groups from the chunk's start to the segment's end, uncapped).
        - 199–200: `DependentLaunch::of_round_tokens` and `EARLY_DEPENDENT_LAUNCH_MAX_ROUND_TOKENS` count tokens, not launch rows; the gated RMS norm carries `token_count` and `heads_per_token`, since its rows are one per value head (it never launched early before); `allow_dependent_launch_if_after_dependency_sync`.
        - 201–204: a doubled `cfg` attribute removed; the norm, SwiGLU and FP8 token quantization structs count `token_count`, like the gated norm; `DeltaNetDecoderWithoutRecurrentStateFragments` names the whole decoder's fragment map; `QuantizeNvfp4TokenRows` counts `token_count` like its FP8 sibling.
      - **Short tiles staged per warp** (2026-12-06): each chain-segment warp of the BF16, FP8 and NVFP4 short tiles copies only its own segment's chunk, so the chunk loop synchronizes with `__syncwarp` instead of two block barriers per chunk. The arithmetic is untouched: 80 generations each of the 0.8B, 35B and 27B are byte-identical (`logs/identity-*-recompute-warp-staging.json`). Per call at 27B c = 8 (`logs/timeline-c8-recompute{,-r5}.txt`): NVFP4 gate/up 67.98 → 67.56 µs, down 37.05 → 36.77 µs, paired FP8 q|k|v|z 54.42 → 54.21 µs; decode kernel time −0.36%. End to end within noise: 465.1 / 466.1 → 465.9 / 466.0 tok/s (`logs/ab-warp-staging/`).
      - **Row-grid tiles staged by two warps** (2026-12-06): the single staging warp spends about 11 instructions per 16-byte copy, about 1,000 per chunk of the NVFP4 128 × 128 tile, while eight MMA warps need a chunk every 2,048 cycles at the tensor rate. The staging warp count became a parameter: `row_grid_tile_staging_threads` threads copy each chunk and arrive on its barrier. A single 768-token request on the 27B (one prefill step) with 1 / 2 / 3 / 4 staging warps: 105.1 / 99.8 / 99.5 / 100.3 ms (`logs/timeline-prefill768-staging*.txt`); per call NVFP4 gate/up 385 → 338 µs, down 230 → 200 µs, FP8 out 213 → 205 µs. Two, three and four warps are within 0.8% while the five steps of the two-warp run spread about 5% (97.0–101.4 ms), so the fewest, two, are kept (`MMA_ROW_GRID_TILE_STAGING_WARPS`, which also sizes the NVFP4 expert tile); every row-grid block is now 320 threads.
      - **Both staging changes together** against `54d3cad` (`logs/compare-staging/`): 80 generations each of the 0.8B, 35B and 27B byte-identical; output tok/s at c = 1 / 8 / 32 / 64: 27B 68 / 465 / 1,119 / 992 → 68 / 466 / 1,125 / 994, 35B 241 / 1,205 / 2,879 / 4,041 → 242 / 1,219 / 2,890 / 4,050, 0.8B 650 / 4,545 / 12,046 / 16,816 → 665 / 4,645 / 12,096 / 16,838.
      - **Where the 27B c = 8 time goes** (timelines above against vLLM's trace `logs/vllm-trace-27b/`):
        - The closed loop keeps two of the eight requests one step ahead of the other six, in both engines, so each wave of 1,024 output tokens is 128 decode rounds plus a 256-token step (two prompts) and a 770-token step (six prompts and two decodes).
        - Decode rounds: mist 16.0 ms of kernels; vLLM 16.0–16.3 ms (its throughput less its prefill). mist's decode kernels lead except NVFP4 gate/up (67.6 against 65.8 µs) and the delta-rule input derivation (7.1 µs against a 2.1 µs convolution update).
        - Prefill steps, before the two staging warps: mist 44.7 + 106.1 ms, vLLM 26.6 + 77.1 ms of kernels. Per call at 770 tokens, mist against vLLM: NVFP4 gate/up 421 / 322 µs, down 215 / 115 µs, FP8 q|k|v|z 454 / 376 µs, FP8 out 206 / 171 µs, FP8 MLP gate/up 892 / 721 µs, full-attention q|k|v 380 / 306 µs, delta rule 200 / 61 µs, convolution 64 / 20 µs. mist's 47 ms prefill excess is 2% of the wave.
        - vLLM's NVFP4 GEMM is CUTLASS's 128 × 128 × 256 two-stage block-scaled kernel with TMA loads, a persistent grid and a stream-K scheduler. Stream-K splits K across blocks, which batch invariance rules out.
        - Head-to-head with both staging changes (`logs/table-2026-12-06-018f209-27b/`): mist 67.6 / 466.7 / 1,128.8 / 993.7 against vLLM 65.6 / 470.2 / 733.2 / 746.1 tok/s at c = 1 / 8 / 32 / 64. The 27B at c = 8 is still 0.99 of vLLM; mist's decode rounds are about 1.4% faster than vLLM's, so the deficit is its prefill (about 44 ms per wave).
      - **Dependents launched early in small rounds** (2026-12-06): every decode projection reached only 76–87% of DRAM peak while the long logits launch reached 94% (per-call times in `logs/timeline-c8-recompute-r5.txt` against their weight bytes: NVFP4 down 50.1 MB in 36.8 µs, gate/up 100.3 MB in 67.6 µs, FP8 q|k|v|z 84.9 MB in 54.2 µs, logits 2.54 GB in 1,508 µs, of 1,792 GB/s), because each launch pays its own ramp-up. The norm, SwiGLU and FP8 token quantization kernels that precede projections (the add-and-RMS-norms, RMS norm, gated RMS norm, the two dense SwiGLUs and FP8 token quantization) now call `cudaTriggerProgrammaticLaunchCompletion` right after their dependency sync when their round has at most 8 tokens (`DependentLaunch`, `EARLY_DEPENDENT_LAUNCH_MAX_ROUND_TOKENS`), so the projection launches and stages its first weights while they run; it still reads their output only after its own dependency sync. `GatedRmsNormRows` carries its round's tokens and heads per token, since its rows are one per value head.
        - Unconditional triggers at c = 1 / 8 / 32 / 64 against the staging build (`logs/compare-trigger/`): 27B 67.7 / 466.5 / 1,129 / 997 → 68.8 / 475.8 / 1,121 / 994, 0.8B 665 / 4,653 / 12,024 / 16,768 → 683 / 4,708 / 11,801 / 15,990, 35B 241.5 / 1,219 / 2,884 / 4,055 → 245.1 / 1,227 / 2,850 / 4,055. Triggering in every kernel instead lost 4% at c = 32 and 64 on the 27B (1,129 / 997 → 1,083 / 956, `logs/compare-trigger/runs.log`).
        - At c = 16 / 24 (`logs/compare-trigger-c16/runs.log`, two alternating runs each): 0.8B +0.3–1.2%, 27B −0.1–0.3%. At one and eight requests every decode round holds at most 8 tokens, hence the limit; the unconditional runs also triggered in prefill rounds.
        - Gated by tokens, measured at c = 1 / 8 / 32 / 64 (`logs/compare-trigger-gated-tokens/`): 27B 68.9 / 476.5 / 1,125.7 / 997.0, 0.8B 682 / 4,732 / 12,052 / 16,751, 35B 245.1 / 1,230.6 / 2,884.5 / 4,043.2. 80 generations each of the 0.8B, 35B and 27B are byte-identical.
    - **Independent audit of the seventh batch** (`bfbeda6..dc6a9ee`, a fresh reviewer against every rule). Fixed, each verified in the code:
      - The single-layer runner held its arena and the layer backends cached in it as separate fields, so a failed run could leave cached launches addressing an arena it no longer held. `ArenaAndCachedLayerBackends` now owns both.
      - `SequenceSegment::token_count` is a `NonZeroU32` (segment ends strictly increase from zero), so a round whose token count equals its sequence count has exactly one new token per sequence, which the fused delta-rule input launch relies on.
      - A readout download's wait reports `WorkQueuedBeforeReadoutDownloadNotCompleted`, apart from the round's closing `RoundWorkNotCompleted`. A round without hidden-state readouts no longer downloads zero bytes, which had waited for the round's work a second time.
      - `Nvfp4RowBytes` is built only from its input columns (private fields), so its byte counts always match the columns the kernels derive their strides from; the layout builder's placeholders are `Nvfp4RowBytes::of_one_block`.
      - The early dependent launch is decided once per round in `ForwardPassRoundCounts`, not per launch.
      - Rejection tests for the fused delta-rule input launch's seven remaining checks, for a backend state reloaded into another arena, and for a trap in a round without readouts.
      - Wording: the staging doc's 5% spread, and the every-kernel trigger figures cite their log.
    - Kept, with reasons:
      - An arena dropped by a failed reload is not a leak: device memory belongs to the primary context, which the last handle's drop releases, and `device_release_verified_after` checks that after every use, failed or not.
      - `LaunchGeometryNotInRoundPlannedLaunches`, `DeltaRuleInputGeometryNotInRoundPlannedLaunches` and the runner's two tensor-name errors guard invariants the code establishes itself (an index into the list it was built with, a canonicalization of the same layout); they stay typed failures rather than unreachable branches.
      - Each public function's `# Errors` lists its own failures, so `CudaBackend::load`, its repurposing and the forward-pass builder repeat the build failures.
    - **Blind naming round 205** (`073faa3..a9ff47d`):
      - `ArenaAndCachedLayerBackends` (was `ArenaBetweenRuns`, which named one of its two fields) and `WorkQueuedBeforeReadoutDownloadNotCompleted` (was `QueuedWorkNotCompletedBeforeReadoutDownload`, which read as a statement about the download).
      - The trap tests are named for what tells them apart: `token_id_outside_the_embedding_traps_a_round_with_readouts` and `..._without_readouts`; `delta_rule_input_derivation_blocks_past_the_grid_limit_are_rejected` follows its siblings' "past the grid limit".
      - Messages: both await failures name all the work queued before them, including a step's state preparation (its device-to-device copies and zeroing return before they complete); an empty sequence segment says its end is not after its first new token.
      - Fixed, with a failing test first: the layout builder seeded its widest NVFP4 input with one block, so a model without NVFP4 projections reserved 9 bytes of NVFP4 input per token for nothing. The widest NVFP4 input and expert down input now start absent and reserve no bytes until a projection declares one (`model_without_nvfp4_projections_reserves_no_nvfp4_input_rows`).
    - **Where a 2,048-token prefill goes** (one request of 2,048 prompt tokens, kernel time of the whole prefill; mist per call averaged over the middle 3 of 5 profiled steps by `tools/timeline_marginals.py` from `logs/timeline-prefill2048-*-ea1c498.txt`, vLLM's prefill steps in `logs/vllm-trace-prefill2048-*/`):
      - 27B: mist 263 ms, vLLM 174 ms. Mist against vLLM: NVFP4 gate/up 53.8 against 30.0 ms (961 against 536 µs per call); the delta rule with its coefficient kernel 36.1 against 13.6 ms (vLLM's four FlashInfer chunked kernels); FP8 q|k|v|z 49.8 against 39.3 ms; NVFP4 down 24.5 against 15.2 ms; FP8 MLP gate/up 16.0 against 13.3 ms; FP8 attention q|k|v 14.1 against 11.1 ms; attention 12.4 against 6.8 ms; the FP8 output and FP8 MLP down projections (72 calls) 30.3 against 25.5 ms; the norms, token quantizations and attention head norms 11.8 against 6.3 ms; the convolution 7.4 against 3.5 ms.
      - 0.8B: mist 30.0 ms over two steps (1,856 + 192 tokens), vLLM 16.3 ms. The delta rule with its coefficient kernel is 10.3 against 2.7 ms, the convolution 2.5 against 0.5 ms, attention 2.8 against 1.0 ms. The BF16 GEMMs take 12.5 against 11.0 ms.
    - **Convolution gate blocks use every thread** (2026-12-06): a gate block derived only 32 token gates, one warp's, while the rest of its block idled; it now derives one per thread of the block. On the 27B at 2,048 tokens its gate blocks drop from 3,080 to 100 (grid 340 × 10 → 42 × 10) and the launch from 153.8 to 119.9 µs per call; the 0.8B's launch is unchanged, 93.9 → 94.6 µs at 1,856 tokens (`logs/timeline-prefill2048-*-{ea1c498,full-gate-blocks}.txt`). 80 generations each of the 0.8B, 35B and 27B are byte-identical to `40e5200`'s (`logs/identity-*-recompute-full-gate-blocks.json`).
    - **Interleaved delta-rule projections** (2026-12-06): each thread projected its state part onto one chunk row after another, so every row's 16 FMAs ran as one dependent chain behind its shared-memory load (Nsight on the 27B's kernel: 5.5 cycles per issued instruction, mostly short-scoreboard and wait stalls, `logs/ncu-delta-rule-prefill-27b.ncu-rep`). It now loads all 8 rows' parts first and advances the 8 chains element by element, and the parts' shuffle tree runs level by level over all rows. The FMA order of every projection is unchanged, and one implementation (`project_delta_rule_part_state`, `sum_delta_rule_column_parts_of_projections`) serves the prefill kernel and the decode kernel, which now projects its key and query in one call. The key and query rows no staging writes are zeroed, so projecting all 8 rows reads no unstaged shared memory.
      - Per call at 2,048 tokens (`logs/timeline-prefill2048-*-{ea1c498,lint-clean}.txt`): 27B 717 → 619 µs; 0.8B 485 → 312 µs on its 1,856-token step and 52.4 → 35.0 µs on its 192-token step. On the 0.8B the interleaved kernel spends 2.76 warp cycles per issued instruction at one warp per scheduler (`logs/ncu-delta-rule-final-08b.ncu-rep`, the build before the clang-tidy rewrite below; no 0.8B baseline was profiled, and the 27B's 5.5 ran 2.3 warps per scheduler). The decode kernel at 8 requests: 27B 19.58 → 18.98 µs, 0.8B 8.48 → 8.10 µs (`logs/timeline-c8-decode-*-{ea1c498,lint-clean}.txt`). 80 generations each of the 0.8B, 35B and 27B are byte-identical to `40e5200`'s (`logs/identity-*-recompute-lint-clean.json`).
      - The clang-tidy rewrite (one projection call for decode's key and query, pairs returned by value, partial chunks' zeroing in its own pass) cost 608 → 619 µs on the 27B, 299 → 312 µs and 33.3 → 35.0 µs on the 0.8B's two steps (`logs/timeline-prefill2048-*-final-interleave.txt`).
      - **A 64-token tensor-core delta rule, researched 2026-12-07** (sources opened and read):
        - The chunkwise form is the UT transform of Yang et al., "Parallelizing Linear Transformers with the Delta Rule over Sequence Length" (NeurIPS 2024, arXiv 2406.06484, Eqs. 8–11), gated in Yang, Kautz and Hatamizadeh, "Gated Delta Networks" (ICLR 2025, arXiv 2412.06464, §3.3): T = (I + strictLower(diag(β)(Γ ⊙ KKᵀ)))⁻¹ diag(β), W = TK, U = TV, then per chunk V_new = U − WSᵀ, O = QSᵀ + (QKᵀ ⊙ M)V_new, S ← γ_C S + Kᵀ V_new. The inverse is a forward substitution; the rest are matrix products for tensor cores.
        - vLLM on SM120 with 128-dimension heads and CUDA 13 runs FlashInfer's 64-token prefill kernel (`_resolve_gdn_prefill_backend`, `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` at v0.34.0), and decodes with FLA's per-token FP32 recurrence, which does not reproduce the prefill's bits.
        - FlashInfer's batch-invariant class `gdn.bf16.c64` (`flashinfer/batch_invariant/README.md` at `371cd5c4`) keeps every guarantee mist needs: 64-token chunks at absolute multiples of 64, moves and saves only at those multiples, and decode reproducing prefill row p from the open chunk's cached rows (normalized keys, log2 gates and betas, rows of the blocked inverse, a BF16 copy of the boundary state) with the same `mma.sync.m16n8k16` BF16 folds, operands, k-order and starting accumulator, built with `-fmad=false`. Its prefill kernel is tcgen05 (SM100), not SM120.
        - Du Croz and Higham, "Stability of Methods for Matrix Inversion" (IMA J. Numer. Anal. 1992, LAWN 27): forward substitution has a componentwise backward-error bound; a blocked inverse that forms off-diagonal blocks as −X22·L21·X11 (FLA's merge) has no guaranteed small residual, while solving with X_jj keeps the bound. A derived rounding bound for mist's verification follows the forward-substitution form.
        - vLLM's SM120 delta rule per layer at one 2,048-token prefill is four FlashInfer kernels (prefill, MN precompute, T precompute, fixup): 147.5 µs on the 0.8B and 282 µs on the 27B, plus 27 / 72 µs of convolution (`logs/vllm-trace-prefill2048-*/`). mist's: 349 (+ 35 coefficients) / 605 µs.
      - **Tensor-core delta rule at 16-token chunks, probed 2026-12-07** (standalone CUDA probes in the session scratchpad, synthetic inputs, RTX 5090 at 2.55 GHz):
        - A BF16 `mma.sync` m16n8k16 or m16n8k8 with F32 accumulation holds a sub-partition's tensor pipe 32 cycles (128 FLOP per cycle, so m16n8k8 wastes half), and a dependent one waits 34.5 cycles.
        - Two hardware properties that let decode reproduce prefill rows bit for bit: an output element does not depend on the B column it sits in (1.6 M elements moved between columns, none differ), and zero products do not change a sum whatever their sign, an exactly zero sum being +0 even from a −0 accumulator (1.6 M elements with operands past a row zeroed, none differ).
        - Operands split into two BF16 parts (hi = bf16(x), lo = bf16(x − hi), about 2⁻¹⁷ relative) keep the state's arithmetic near F32: projections of the state onto keys and queries take a hi and a lo MMA chain; the hi and lo parts of V_new and of the residuals ride in one m16n8k16's k dimension. Splitting cost 237 against 215 µs over BF16 query projections, so everything is split.
        - One warp per 16 value columns of a head is latency-bound at 8-token chunks (3.8 cycles per issued instruction, 737 instructions per chunk for 52 MMAs). Per 2,048-token call, single sequence, 0.8B / 35B / 27B: 8-token chunks 188 / 211 / 237 µs at best (keys split over 4, 4, 1 warps); 16-token chunks 131 / 164 / 237 µs (keys over 4, 4, 2 warps). Eight 256-token sequences: 70 / 125 / 177 µs. Bulk-copy staging on an mbarrier was slower than `cp.async` (339 against 278 µs).
        - Decode replaying the open chunk with the same folds: 0.8B / 35B / 27B at c = 8 5.7 / 8.3 / 12.6 µs (today's 27B kernel 16.1 µs), at c = 64 25 / 101 / 147 µs (memory-bound: 27B reads 201 MB of state).
        - Design: 16-token chunks at absolute positions; T = (I + strictLower(β Γ ⊙ KKᵀ))⁻¹ per chunk and value head by forward substitution in the coefficient kernel; per chunk R = β(V − Γ·SK), V_new = T·R, O = Γ·SQ + (QKᵀΓ ⊙ M)·V_new, S ← γS + (Γ_end V_new)ᵀK, all on `mma.sync` with split operands. The projections sum fixed 32-key slices in a fixed order, so the warps a launch splits keys over do not change any bit. The open chunk caches its residual rows R, keys, log decays and betas; decode computes its row with the prefill's MMAs, later rows zero.
        - Trades: the open chunk holds 16 rows instead of 8 (the 27B's recurrent state per layer about 3.44 → 3.67 MB), and the numerics change, so the identity baselines and the kernel's rounding bound are redone.
        - **Implemented** (2026-12-07; naming rounds 217–220): 16-token chunks at absolute positions.
          - Prefill (`gated_delta_rule_heads`, two chunks staged): each warp of a 16-column tile chains the low, then the high BF16 parts of its 64 keys, and the two warps' chains add. T comes from the coefficient kernels by forward substitution, one column per lane and one warp per value head of a group (`DELTA_RULE_VALUE_HEADS_PER_QUERY_KEY_HEAD_CAPACITY` = 3, the catalogue's largest group). The open chunk caches residuals, T rows, log decays and keys; a whole tile stores its state in the order its warps hold it.
          - Decode (`derive_one_new_row`): row p alone. Its key and query project in B columns p mod 8 and its neighbour of one chain, since an output column depends on its own B column alone and a zero product leaves a sum unchanged. Every operand loads straight into the lanes' fragments; only the warps' projections and, at a chunk's last row, its keys and decays are staged.
          - The first decode kernel took 3.84 µs per call at one 0.8B request (Nsight): its loads formed a four-deep chain (sequence, token position, fragment pointers, state), the key and query loads sat in separate branches, and a snapshot check added a load at the end. Reading a one-token sequence with one check (`delta_rule_sequence_of_one_new_token`), deriving the tile before the sequence's loads, one predicated operand load, and no snapshot argument: 2.78 µs, against 2.74 µs for `d6019d4`'s kernel in its step timeline. The decode input derivation had one warp derive every value head of a group: 35B 6.24 → 5.62 µs per call, against `d6019d4`'s 5.70.
          - Tests: the kernel and reference-bound tests pass with the bound re-derived (`SplitBf16MmaDotRounding`: a split operand misses at most bf16's unit roundoff squared, an instruction 17 + 2 F32 unit roundoffs of what it sums).
          - Prefill per call at one 2,048-token sequence against `d6019d4` (`logs/timeline-prefill2048-*-{r6-e2,r6-tc16n-lint,r6-tc16m-lint}*`): delta rule 0.8B 349 → 153 µs, 27B 605 → 248 µs; coefficient kernel 0.8B 35.6 → 40.4 µs; steps 0.8B 22.86 → 19.50 ms, 27B 229.8 → 219.3 ms.
          - Decode at 128 / 128 against `d6019d4`, interleaved, output tok/s (`logs/ab-tc16k-decode-{08b,27b,35b}/`): 0.8B c = 1 / 8 / 32 670 / 4,640 / 12,229 against 661–674 / 4,546–4,605 / 11,865–12,188; 27B c = 1 / 8 / 32 / 64 69 / 482 / 1,131 / 1,135 against 69 / 480 / 1,128 / 1,008; 35B 242 / 1,236 / 2,893 / 4,098 against 243 / 1,230 / 2,897 / 4,079. The 35B at c = 1 stays 0.14% behind (2,078.0 against 2,075.0 µs per step, `logs/timeline-c1-decode-qwen3.6-35b-a3b-{r6-e2,r6-tc16n}.txt`): its delta rule reads the same 2 MB of state per token in 3.54 against 3.49 µs.
          - Capacity: recurrent state 0.8B 29 → 31 pages, 35B 55 → 59 (89 → 83 concurrent 256-token sequences), Clef Flash 28 → 30.
          - Serving identity, a new baseline since the arithmetic changed: 80 generations each of the 0.8B, 35B and 27B at 8 concurrent requests are byte-identical to the same at 1 (`logs/identity-*-recompute-r6-tc16-c{8,1}.json`). Against `40e5200`'s outputs on the same random-token prompts, 70 / 15 / 15 of 80 are identical, with a mean 57 / 16 / 16 tokens in common before the first difference.
          - Blind naming rounds 217–228 over every name and doc the work added: flags fell 20 → 15 → 10 → 10 → 7 → 6 → 4 → 4 → 3 docs → 7 → 2. The renames made MMA extents `mma_m` / `mma_n` / `mma_k`, accumulator elements' `accumulator_chunk_row` / `accumulator_state_column`, the split types `SplitBf16Pairs` / `SplitAFragment`, chunk coefficients one term (`LaneRowCoefficients`, `query_coefficients`), a head's `HeadRecurrentState` and `SequenceValueTile`; docs now define KC and the decay ratios the query coefficients carry. Round 225 found value rows staged by 8-byte copies with no host check of their alignment: `GatedDeltaRuleHeadsArgumentNotOnStagedCopyBoundary` and `GatedDeltaRuleHeadsValueRowsNotOnStagedCopyBoundaries` now reject them, and tests cover those and the tile-grid and head-grouping rejections that had none.
          - CUDA lint: clang-tidy's analyzer bounds `(threadIdx.x / 4) % 8` but not a quotient, so a lane group is derived that way; `delta_rule_chunk` traps on rows outside its chunk and the coefficient kernels on a group past their staging, which bound every staged row and value-head index. A `__nv_bfloat162` is not trivially copyable, so a pair's bits come through `__nv_bfloat162_raw` (`bf16_pairs.cuh`), which keeps one `cvt.rn.bf16x2.f32`; two single conversions cost 10% of the decode kernel. Loops over the group capacity around the forward substitution took the coefficient kernel from 40 to 64 registers and 45 to 55 µs, so each warp makes one guarded call.
      - **Delta-rule block width per head shape, measured and dropped** (2026-12-07): the multi-token kernel compiled at 8 and at 16 state columns per block, the device profile choosing the width per head shape. Per call at one 2,048-token prefill, 8 columns against 16: 307 / 349 µs on the 0.8B, 442 / 465 µs on the 35B, 623 / 605 µs on the 27B; 8-column blocks launched from the 16-column build: 364 µs; decode unchanged (`logs/ab-delta-cols8-08b/`). With several sequences per round the 0.8B's 2,048 + 16 prefill went the other way: 8 columns 338.1 / 612.5 / 741.4 tok/s against 16 columns' 330.3 / 624.6 / 751.3 at c = 1 / 8 / 32 (interleaved A/B, `logs/ab-columns-per-block-prefill-08b/`), since every block stages its chunk's keys and queries and more sequences mean more blocks. The best width depends on the round's composition, so no rule fits without a fitted threshold; 16 stays (`DELTA_RULE_BLOCK_COLUMNS`).
      - Blocks of 8 state columns on the 27B, whose 384 blocks of 16 columns leave 170 SMs with two or three each: 645 against 609 µs per call (`logs/timeline-prefill2048-qwen3.8-27b-{attn-pairs3,delta-cols8}.txt`), so 16 stays (`DELTA_RULE_BLOCK_COLUMNS`).
      - Measured and dropped, per call on the 27B / the 0.8B's 1,856-token step against 608 / 299 µs before that rewrite (each variant's log named after it): widening the staged keys and queries to F32 once per chunk, an extra phase on every chunk's critical path (`f32-staging` 827 / 460 µs before interleaving, `interleave8-f32` 772 / 340 after); one output row per column part (`interleave8-part-rows` 612 / 352 µs); 8-row column parts (`part8` 1,019 µs on the 27B, and they change the sums); zeroing every staged row at the kernel's start (`unified3` 632 / 356 µs) or loading partial chunks' rows conditionally (`unified` 650 / 388 µs), both of which compiled to fewer registers (89 and 85 against 96, `cuobjdump --dump-resource-usage`) and ran slower.
    - **Convolution as a register window** (2026-12-06): each channel thread read every input once per tap, its kernel taps once per token, and chose between input and state per tap. It now holds its taps and a window of the last inputs in registers, sized by `CONVOLUTION_MAX_KERNEL_SIZE` (4, the catalogue's longest; a longer kernel is rejected), and reads each input once; the FMA order per output is unchanged. Per call at 2,048 tokens, 27B / the 0.8B's 1,856-token step: 119.9 / 94.3 → 88.8 / 40.5 µs (`logs/timeline-prefill2048-*-{full-gate-blocks,conv-window}.txt`). An 8-way unrolled token loop and restrict-qualified pointers measured the same (`conv-unroll8`, `conv-restrict`).
      - **Convolution channel blocks of 128 threads**: one block of up to 1,024 channel threads left the 0.8B's 192 blocks at 1.1 waves of 170 SMs. Per call, 27B / 0.8B, at 1,024 / 512 / 256 / 128 / 64 / 32 threads: 88.8 / 40.5, 74.4 / 34.7, 73.8 / 29.3, 73.8 / 26.8, 74.1 / 28.7, 94.8 / 32.1 µs (`logs/timeline-prefill2048-*-{conv-window,conv-512,conv-256,conv-128,conv-t64,conv-t32}.txt`), so 128 (`CONVOLUTION_CHANNEL_BLOCK_THREADS`). vLLM's convolution with its post-convolution kernel takes 72 / 27 µs.
      - Both together (`conv-final`): 74.0 / 26.9 µs; 80 generations each of the 0.8B, 35B and 27B byte-identical to `40e5200`'s (`logs/identity-*-recompute-conv-final.json`). The fused decode input kernel, which shares the convolution, at 8 requests: 27B 7.10 → 7.05 µs, 0.8B 5.85 → 5.75 µs (`logs/timeline-c8-decode-*-{ea1c498,conv-final}.txt`).
    - **NVFP4 block scales staged a row at a time** (2026-12-06): Nsight on the 27B's NVFP4 gate/up row-grid tile at 2,048 tokens (`logs/ncu-nvfp4-row-grid-27b.ncu-rep`): the tensor pipe busy 50% of its active cycles, the MMA warps' top stall waiting for a filled buffer (13% of samples), and the staging warps' copies a third of them 4-byte block-scale words, each warp instruction touching 32 rows' cache lines. A block-scale row whose bytes are whole chunk vectors (every catalogued shape) is now staged with one 16-byte copy per row; other rows keep the word copies (`nvfp4_linear_rows_whose_block_scale_rows_are_not_whole_chunks_equal_their_tensor_core_emulation`). Per call at 2,048 tokens, 27B gate/up 954 → 894 µs, down 433 → 422 µs; 35B step 75.0 → 74.8 ms (`logs/timeline-prefill2048-*-{conv-final,scale-rows,scale-rows-2}.txt`). 80 generations each of the 0.8B, 35B and 27B byte-identical to `40e5200`'s (`logs/identity-*-recompute-scale-rows.json`).
      - Measured and dropped or pending: four staging warps instead of two (957 µs, `staging4`); 64-byte chunks in four buffers (1,217 µs, `nvfp4-64b`); one bulk copy per staged row (correct but 5,922 µs: the uniform-datapath `UBLKCP` serializes the lanes' rows; the `shared::cluster` form compiles to a driver syscall whose launch fails once the arena holds the device). Pending: TMA tile loads (`cp.async.bulk.tensor`, the 128-byte swizzle equal to `RowXorSwizzledVectorPlacement`) with tensor maps encoded once per launch list measured 827 / 377 µs (`nvfp4-tma`), 830 / 380 with TMA codes and 16-byte scale copies (`nvfp4-tma-scales16`); vLLM's CUTLASS kernel takes 536 / 272 µs.
    - **Gated RMS norm a warp per row** (2026-12-06): each 128-column value-head row ran as its own 128-thread block with three block barriers and read its input twice. One warp now norms a row, eight rows to a block (`GATED_RMS_NORM_ROWS_PER_THREAD_BLOCK`), each lane holding the columns the block's threads held and reducing them in the block reduction's exact order: the per-warp butterflies, then the butterfly over the warp sums. Per call at 2,048 tokens: 27B 60.8 → 49.7 µs, the 0.8B's 1,856-token step 16.4 → 13.8 µs (`logs/timeline-prefill2048-*-{gated-norm,gated-norm-4,gated-norm-16,gated-norm-32}.txt`); 80 generations each of the 0.8B, 35B and 27B byte-identical to `40e5200`'s (`logs/identity-*-recompute-gated-norm.json`). The 27B's call reads and writes 75 MB, so it is near DRAM bandwidth; vLLM's fused norm takes 18.3 µs by reading the delta rule's output from L2.
    - **Attention row-block pairs** (2026-12-06): a prefill attention block of 4 warps attended one 16-row block, staging every key and value tile for those 16 rows alone. With a BF16 cache, a block of 8 warps now attends two row blocks over each staged tile (`ATTENTION_ROW_BLOCKS_PER_PAIRED_THREAD_BLOCK`), so each tile is loaded once for 32 rows. Per call on the 0.8B's 1,856-token step: 355 → 272 µs (`logs/timeline-prefill2048-qwen3.5-0.8b-{gated-norm-attn,attn-pairs3}.txt`). An FP8 cache keeps one row block: two measured 823 against 772 µs on the 27B (`logs/timeline-prefill2048-qwen3.8-27b-{gated-norm-attn,attn-groups2-attn}.txt`), and the single-row-block kernel keeps its compile-time thread stride, since a stride read from `blockDim.x` measured 799 against 767 µs. Held to two blocks per SM (`__launch_bounds__` minimum 2), an FP8 pair measured 844 µs (`logs/timeline-prefill2048-qwen3.8-27b-fp8-pairs-occ2.txt`). Decode keeps one row block: at 8 requests 27B 17.2 → 17.3 µs, 0.8B 15.8 → 15.5 µs (`logs/timeline-c8-decode-*-{conv-final,attn-pairs3}.txt`). 80 generations each of the 0.8B, 35B and 27B byte-identical to `40e5200`'s (`logs/identity-*-recompute-attn-pairs3.json`).
    - **NVFP4 row-grid tiles staged by TMA** (2026-12-07): the 128 × 128 NVFP4 row-grid tile ran 8 MMA warps and 2 staging warps. With 10 warps, three share a scheduler sub-partition, so ptxas held each thread to 168 registers and the tile spilled inside its MMA loop (`ptxas -v`: 616 bytes of spill stores, 572 of loads). The tile's codes and block scales are now staged by tensor-map copies (CUTLASS's `SM90_TMA_LOAD_2D`, the `shared::cta` form on SM120) that one thread of the first MMA warp issues. The block is 8 warps, uses 217 registers and spills nothing.
      - The launch-list builder encodes each distinct region and tile layout once. Scale rows whose bytes are not a multiple of 16, which a tensor map cannot stride, keep the warp-staged kernel (`nvfp4_linear_rows_whose_block_scale_rows_are_not_whole_chunks_equal_their_tensor_core_emulation`).
      - Per call at 2,048 tokens on the 27B: gate/up 883 → 777 µs, down 417 → 368 µs, the step 247.4 → 239.3 ms (`logs/timeline-prefill2048-qwen3.8-27b-{attn-pairs3,nvfp4-tma-prod}.txt`). 80 generations each of the 0.8B, 35B and 27B byte-identical to `40e5200`'s (`logs/identity-*-recompute-nvfp4-tma-prod.json`).
      - 256-byte L2 promotion measured 774–776 against 776 µs (`…-nvfp4-tma-{l2-256,prod}-r{1,2}.txt`), within the runs' spread, so CUTLASS's 128 bytes.
      - Nsight on the 27B's gate/up shape (`logs/ncu-nvfp4-tma-staged-probe.ncu-rep`, a synthetic 2,048 × 5,120 × 34,816 launch): tensor pipe active 61%, 2 warps per scheduler, 9.9 cycles per issued instruction; 13% of warp samples wait on a chunk buffer's filled barrier, so two 36 KB buffers do not hide the copies. A third does not fit the 99 KB per block; 96 × 128 tiles with three 32 KB buffers measured 835 / 418 µs (`…-nvfp4-tma-96x3.txt`), so 128 × 128 with two stays.
      - The copying thread blocks after each chunk until every warp has released its buffer, so warp 0 waits for the slowest warp every chunk. Polling the release with `mbarrier.test_wait` between k groups instead, and blocking only if the copy is still pending a chunk later, measured slower on the 27B: gate/up 736 → 813 µs, down 349 → 394 µs per call (`logs/timeline-prefill2048-qwen3.8-27b-{r6-e2,r6-poll-release}_mist.txt`). The polls sit in warp 0's MMA loop.
      - The FP8 row-grid tiles (linear, split-output and the paired FP8 and BF16 projections) are staged the same way: 8 warps, the two operands' codes copied by tensor maps that the launch list encodes once. FP8 and BF16 row strides are always multiples of 16 bytes, so no warp-staged kernel remains for them. Per call at 2,048 tokens on the 27B: paired 1,029 → 986 µs, linear 419 → 406 and 994 → 965 µs, split-output 873 → 845 µs; the step 237.9 → 233.0 ms (`logs/timeline-prefill2048-qwen3.8-27b-{nvfp4-tma-final,fp8-tma-prod}.txt`). 80 generations each of the 0.8B, 35B and 27B byte-identical to `40e5200`'s (`logs/identity-*-recompute-fp8-tma-prod.json`).
    - **Prefill-heavy comparison after the TMA staging** (2,048 prompt tokens, 16 output; `logs/prefill-2048-2026-12-07-fp8-tma/`, mist and vLLM in one run). Output tok/s at c = 1 / 8:

      | Model | mist | vLLM | mist / vLLM |
      |---|---|---|---|
      | Qwen3.5-0.8B | 327 / 603 | 334 / 574 | 0.98 / 1.05 |
      | Qwen3.6-35B-A3B | 119 / 180 | 117 / 160 | 1.01 / 1.13 |
      | Qwen3.8-27B | 35.4 / 59.2 | 39.7 / 78.8 | 0.89 / 0.75 |

      **Open:** the 27B and the 0.8B at one request stay below vLLM. The 0.8B's 2,048-token prompt runs as two rounds, 1,856 + 192 tokens, because a recurrent-state snapshot falls at 29 pages; the 192-token round costs 4.2 ms, its GEMMs and attention filling 48 of 170 SMs. Tall tiles for calls up to 256 rows made that round 4.70 against 4.17 ms (`logs/timeline-prefill2048-qwen3.5-0.8b-{fp8-tma-prod,tall256}.txt`), so 64 stays (`MMA_TALL_TILES_MAX_CALL_ROWS`).
    - **Mid-segment snapshots** (2026-12-07): a recurrent-state snapshot that falls on a delta-rule chunk boundary strictly inside a segment is now written by the kernels during the round. The backend used to end the segment there and copy the state pages afterwards, so the 0.8B's 2,048-token prompt ran as 1,856 + 192 tokens; it is now one round.
      - Kernels: `gated_delta_rule_heads` runs its chunk loop in passes, one per snapshot of the segment and one for the rest, and stores each head's state between passes. `delta_rule_chunks_completed_by` traps on a token count that is not a chunk boundary inside the segment or that goes back. The convolution writes each snapshot's history rows with the function that writes its end state (`store_convolution_history_before`). The decode kernels take no snapshot argument.
      - Storing inside the chunk loop instead measured 419 against 348 µs per call on the 0.8B (92 registers against 106; ptxas scheduled the loop differently), so the loop body is unchanged and the store sits between passes (349 µs, 106 registers).
      - Host: saves on a chunk boundary inside a segment become `mid_segment_saves`, sorted by token count as the passes require (a test requesting them in reverse order trapped before the sort). Other saves still end their segment (`DeltaRuleChunking::allows_mid_segment_snapshot_at`), so mid-chunk snapshots keep working unchanged. A round holds at most 288 mid-segment snapshots, `MAX_BATCH_ROWS + STEP_TOKEN_BUDGET / TOKENS_PER_KV_PAGE`: the engine saves at multiples of the snapshot interval, which is at least one KV page. More is `RoundMidSegmentSnapshotsPastCapacity`.
      - Memory: per-sequence snapshot starts and counts, token counts, and a fragment-address table (288 × the state's fragments × 8 bytes: 2.03 MB for the 0.8B's 882 fragments) in the step metadata span. The KV pools lose 2–4 pages: 0.8B 35,704 → 35,702, 35B 5,292 → 5,288, Clef Flash 6,503 → 6,500.
      - Each round uploaded the whole metadata span, so with the table in it the 0.8B lost 18% at c = 1 (675 → 555 tok/s, `logs/ab-regression-08b/`). The table now sits last and a round uploads only up to the furthest byte it wrote.
      - Tests: each snapshot equals the state of a launch that ends at it (delta rule from a mid-chunk start; convolution at an offset shorter than its history and in a later token chunk). A chunk-boundary snapshot resumes another sequence slot with identical logits, as do two requested out of token order. A round over the capacity is rejected.
      - 80 generations each of the 0.8B, 35B and 27B are byte-identical to `40e5200`'s (`logs/identity-*-recompute-r6-e2.json`). The 0.8B's 2,048-token prefill takes 22.9 ms of kernel time in one round, against 20.4 + 4.2 ms in the 1,856- and 192-token rounds, the same as the unsplit experiment that saved no snapshot (22.9 ms) (`logs/timeline-prefill2048-qwen3.5-0.8b-{mist-fp8-tma-prod,r6-final_mist,r6-e2,mist-unsplit-rounds}.txt`).
      - **Open: decode depends on where the workspace lies.** Shifting the unchanged `0dfa852` workspace by 4 KB costs 1.2% at c = 8 (4,680 → 4,622 tok/s, `logs/ab-pad4k-08b/`). The snapshot regions shift it by about 2 MB: −0.4% / −1.6% / −1.2% at c = 1 / 8 / 32 against `0dfa852` (`logs/ab-metadata-prefix-08b/`). The kernels that slow down are the decode GEMMs, whose SASS is identical (`linear_mma_short_tiles` +2%, `split_output_linear_mma_short_tiles` +3%, `logs/timeline-c8-08b-*.txt`). Aligning the workspace to 2 MiB does not remove it (`logs/ab-align2m-08b/`). Next: Nsight's L2 and DRAM counters of a decode GEMM in both layouts.
    - **1,024 prompt and 1,024 output tokens at c = 1 / 8 / 16 / 32 / 64** (`084937b` and vLLM in one run, 2026-12-08, `logs/table-1024x1024-2026-12-08/`; vLLM's 27B at c = 64 ran separately against the same container). Output tok/s:

      | Model | mist | vLLM | mist / vLLM |
      |---|---|---|---|
      | Qwen3.5-0.8B | 633 / 4,370 / 6,954 / 10,290 / 14,048 | 625 / 3,807 / 5,889 / 11,033 / 14,569 | 1.01 / 1.15 / 1.18 / 0.93 / 0.96 |
      | Qwen3.6-35B-A3B | 235 / 1,165 / 1,752 / 2,519 / 3,180 | 201 / 980 / 1,516 / 2,307 / 2,371 | 1.17 / 1.19 / 1.16 / 1.09 / 1.34 |
      | Qwen3.8-27B | 67 / 473 / 768 / 900 / rejected | 63 / 450 / 661 / 657 / 659 | 1.07 / 1.05 / 1.16 / 1.37 / — |

      - Slowest 1% per request: the 35B is ahead to c = 32 and at c = 64 decodes 29 against 31 tok/s; both hold the concurrency clause to c = 8. The 27B at c = 64 rejects with 429 (each request needs 119 pages, the queue held 58).
      - **Open:** the 0.8B at c = 32 and 64 (0.93, 0.96).
      - Split (`logs/08b-split-2026-12-08/`, `29c43bb`): 128 prompt / 1,024 output 12,851 / 18,814 tok/s at c = 32 / 64 against vLLM's 12,786 / 17,868; 1,024 / 128 6,636 / 7,963 against 5,645 / 8,396 (0.95 at c = 64). Long-context decode is not behind; prefill mixed with 64 decode rows is.
      - GPU time per processed row at c = 64, 1,024 / 128 (mist `logs/timeline-c64-1024x128-08b-29c43bb.txt`, vLLM torch trace `logs/vllm-trace-08b-c64-1024x128/`): 13.7 against 13.0 µs. Projections with logits 7.38 against about 7.25; delta rule 3.72 against about 3.19 (prefill: `gated_delta_rule_heads` 1.48, coefficients 0.38, convolution 0.26, against FlashInfer's chunk-parallel kernels at about 1.27; decode: mist 1.29 against 1.92); attention 1.51 against about 1.56; norms 0.73 against 0.38 (`add_rms_norm_rows` 0.48 against FlashInfer's fused add-RMS-norm 0.22).
      - Next: the delta rule's prefill runs a sequence's chunks in order inside each of 128 tiles (fewer than the 170 SMs); computing chunk outputs from saved chunk-boundary states in parallel, as FLA and FlashInfer do, shortens that path. The vocabulary logits of mixed steps (65–128 rows) read the 508 MB weight once per 64-row tile.
    - **Comparison at c = 1 / 8 / 16 / 32 / 64 after the tensor-core delta rule** (mist and vLLM in one run, 2026-12-07). Output tok/s:
      - 128 prompt and 128 output tokens (`logs/table-2026-12-07-tc16/`):

        | Model | mist | vLLM | mist / vLLM |
        |---|---|---|---|
        | Qwen3.5-0.8B | 674 / 4,671 / 7,619 / 12,219 / 17,377 | 606 / 3,784 / 5,856 / 11,379 / 16,003 | 1.11 / 1.23 / 1.30 / 1.07 / 1.09 |
        | Qwen3.6-35B-A3B | 244 / 1,243 / 1,926 / 2,904 / 4,110 | 203 / 1,027 / 1,678 / 2,664 / 3,210 | 1.20 / 1.21 / 1.15 / 1.09 / 1.28 |
        | Qwen3.8-27B | 69 / 485 / 794 / 1,136 / 1,138 | 63 / 456 / 735 / 746 / 766 | 1.10 / 1.06 / 1.08 / 1.52 / 1.49 |

      - 2,048 prompt tokens, 16 output (`logs/prefill-2048-2026-12-07-tc16/`; the 27B at c = 64 is rejected with 429, as the queue bound below explains):

        | Model | mist | vLLM | mist / vLLM |
        |---|---|---|---|
        | Qwen3.5-0.8B | 343 / 736 / 1,243 / 1,284 / 1,301 | 347 / 584 / 968 / 1,056 / 1,071 | 0.99 / 1.26 / 1.28 / 1.22 / 1.21 |
        | Qwen3.6-35B-A3B | 126 / 202 / 217 / 220 / 219 | 123 / 164 / 229 / 156 / 155 | 1.02 / 1.23 / 0.95 / 1.41 / 1.41 |
        | Qwen3.8-27B | 36 / 63 / 67 / 68 / rejected | 39 / 79 / 74 / 74 / 74 | 0.92 / 0.80 / 0.91 / 0.92 / — |

      - **Open:** prefill on the 27B (0.80–0.92), the 0.8B at c = 1 (0.99) and the 35B at c = 16 (0.95).
      - The 27B's 2,048-token prefill step takes 216.8 ms of kernel time against vLLM's 174 ms (`logs/timeline-prefill2048-qwen3.8-27b-r6-tc16n.txt`); the delta rule with its coefficient kernel is at parity (13.8 against 13.6 ms), and the GEMMs hold most of the rest: NVFP4 gate/up 43.0 against 30.0 ms, paired FP8 q|k|v|z 47.5 against 39.3 ms, NVFP4 down 20.5 against 15.2 ms, the other FP8 projections about 8 ms more; then attention 12.3 against 6.8 ms and the norms and quantizations about 5 ms more.
      - CUTLASS's own SM120 NVFP4 GEMM (vendored example `79a_blackwell_geforce_nvfp4_bf16_gemm.cu`, built standalone with `--gpu-architecture=sm_120a`) runs the 27B's gate/up shape (2,048 × 34,816 × 5,120) in 544.6 µs and its down shape in 267.1 µs, against mist's 767 and 366 µs. With mist's staging, K = 256 per stage in two stages, it still runs 542.9 µs; K = 128 runs 610.9 µs in two stages and 546.6 µs in four. So the gap lies in the MMA warps, not in the staging.
      - Nsight on the gate/up shape (`logs/ncu-nvfp4-gate-up-27b-{mist,cutlass}.ncu-rep`): both kernels execute the same instructions (190 against 193 M, 16.7 M `LDSM` each) and are near the L2's bandwidth: mist moves 3.57 GB through L2 at 71% of its peak in 789 µs, CUTLASS 3.26 GB at 84.7% in 586 µs. mist's MMA warps sleep at the chunk-filled barrier (21.5% of samples against 10.8%). Its extra 10 M L2 sectors match its block-scale copies: a scale row's 16 bytes per chunk sit apart in row-major memory, so each costs a 32-byte sector, where CUTLASS's interleaved scale layout keeps a tile's scales contiguous.
      - Measured in `worktrees/gemm-producer` (27B prefill, gate/up / down per call): a fourth of the block's warps as a copying warpgroup that hands its registers to the MMA warps (`setmaxnreg`, CUTLASS's 40 / 232; ptxas drops `setmaxnreg` without a minimum-blocks launch bound) 767 / 366 → 748 / 360 µs; one copying warp instead made ptxas cap the block at 168 registers and spill (820 / 377 µs); loading each K step's operands while the previous step's MMAs run, releasing a buffer once its last step is loaded, added nothing (754 / 367 µs).
      - **Staging warpgroup in every TMA tile** (2026-12-08): the NVFP4, FP8, FP8 split-output and paired FP8 + BF16 tiles run 8 MMA warps and a fourth warpgroup whose first thread issues every tensor-map copy (`MMA_ROW_GRID_TILE_TMA_STAGING_WARPS`, `stage_row_grid_chunks_by_tma`); `setmaxnreg` gives it 40 registers and the MMA warps 232. The staging warpgroup returns before the store: when its path rejoined the MMA warps' store, ptxas had to fit the live accumulators into 40 registers and spilled 200–296 bytes. 27B 2,048-token prefill per call: NVFP4 gate/up 771.8 → 754.0 µs, FP8 o/out 408.2 → 401.0, FP8 MLP 976.5 → 964.2; repeated runs of one binary spread about 2% (`logs/timeline-prefill2048-qwen3.8-27b-{r6-084937b,gemm2-wg}.txt`).
      - **Block scales staged chunk-major, measured and dropped** (2026-12-08): reading each tile's scales as one contiguous 2 KiB box per chunk (values wrong, traffic as chunk-major) ran gate/up in 762 against 754 µs (`…-scales-exp.txt`). The extra scale sectors are not what holds the tile back, so the global layout stays row-major.
      - **Two-phase epilogue** (2026-12-08): Nsight put 11.9% of the NVFP4 tile's stall samples in its store, each element loading its scale behind the previous element's store (the scale and output pointers may alias), and the FP8 stores divided a 64-bit offset per element to recover the row the store loop already had. A `ProjectionOutputElement` now carries its row; a `ProjectionOutputStore` gives every tile the scaling (`output_value_of_sum`) and the write (`write_output_value`) apart, and the row-grid tiles scale all their elements before writing any. 27B 2,048-token prefill per call: paired FP8 q|k|v|z 997.6 → 906.8 µs, FP8 MLP 972.8 → 869.5, FP8 o/out 404.2 → 370.8, FP8 split output 850.6 → 770.0, NVFP4 gate/up 769.3 → 748.1; step 218.0 → 206.4 ms. 35B: step 63.9 → 62.3 ms, BF16 split output 586 → 559 µs (`…-gemm2-epilogue.txt`). 80 generations each of the 0.8B, 35B and 27B are byte-identical to the tensor-core delta rule's (`logs/identity-*-recompute-gemm2-epilogue.json`).
      - **Occupancy launch bound**: with only a thread bound, ptxas held the 64 × 64 BF16 row-grid tiles at 64 registers and, with the new store, spilled 8 bytes. Their bound now states the blocks an SM's shared memory holds (`multiprocessor_blocks_by_shared_memory`: 2 for the 64 × 64 tiles, 1 for every TMA tile), and they use 79 registers with no spill.
      - Tensor-core peak measured on the RTX 5090 (independent `mma.sync` chains, 32 warps per SM): BF16 m16n8k16 256 TFLOPS, FP8 m16n8k32 512 TFLOPS. The 35B's BF16 split output runs at 185 TFLOPS (72%) against vLLM's about 221 (86%); the 27B's paired FP8 at 379 (74%).
      - Local memory before and after these changes, open: `nvfp4_linear_mma_row_grid_tiles` (the cp.async NVFP4 row grid of 10 warps, which ptxas caps at 168 registers: 297 spill instructions; it serves input widths whose scale rows are not whole 16-byte vectors, which no catalogued model has), `solve_cholesky_panel` (10), `derive_rotary_cosines_and_sines` (5), `normalize_delta_rule_heads_and_derive_chunk_coefficients` (2).
      - **BF16 row grids staged by tensor maps** (2026-12-08): BF16 linear and split-output calls of at least 1,024 rows, 2,048 input columns and 128 tiles run on the 128 × 128 tile staged by tensor maps with its staging warpgroup (`linear_mma_large_row_grid_tiles_staged_by_tma`, `split_output_linear_mma_large_row_grid_tiles_staged_by_tma`, `MmaLargeCallRowGridTiles`); others keep the 64 × 64 tiles. A launch list encodes the tensor maps of a projection that can take them once.
        - Per call on 64 × 64 against 128 × 128 tiles, by prompt length (`logs/timeline-prefill{128,256,512,1024,2048}-*-{gemm2-3961795,gemm2-epilogue,bf16-tma-exp}.txt`), in µs:

          | Projection (input columns) | 128 | 256 | 512 | 1,024 | 2,048 |
          |---|---|---|---|---|---|
          | 35B q\|k\|v\|z (2,048) | 46 / 54 | 74 / 106 | 140 / 158 | 271 / 265 | 555 / 521 |
          | 35B output (4,096) | 31 / 93 | 31 / 94 | 58 / 94 | 112 / 95 | 199 / 190 |
          | 0.8B down (3,584) | 21 / 65 | 22 / 65 | 22 / 65 | 42 / 66 | 80 / 67 |
          | 0.8B split output (1,024) | 18 / 30 | 31 / 31 | 51 / 60 | 95 / 116 | 182 / 203 |
          | 0.8B gate/up (1,024) | 17 / 27 | 24 / 28 | 44 / 54 | 79 / 82 | 156 / 159 |

        - Below 1,024 rows or 128 tiles the 128 × 128 grid leaves most of the 170 SMs idle (the 35B's output projection at 512 rows and the 0.8B's down projection at 1,024 are 64 tiles); at 1,024 input columns each tile's start and store outweigh its 16 chunks. Blind naming round 230 named the kernels by their large tile and the tensor maps by the width that decides them. With 128 × 128 tiles at every row-grid call, the 35B's 128 / 128 decode lost 3.3% at c = 48 and 64 (`logs/decode-35b-bf16-tma-2026-12-08/`).
        - End to end, 35B (`logs/prefill-2048-35b-2026-12-08/`, `logs/decode-35b-bf16-tma-2026-12-08/`): 2,048 prompt and 16 output tokens at c = 1 / 8 / 16 / 32 / 64, 128 / 211 / 227 / 230 / 230 → 129 / 218 / 236 / 240 / 240 tok/s against vLLM's 121 / 162 / 232 / 158 / 158 the same day (0.98 → 1.02 at c = 16); 128 / 128 at c = 32 / 48 / 64 unchanged (2,925 / 3,585 / 4,177 → 2,929 / 3,603 / 4,190). 80 generations each of the 0.8B, 35B and 27B are byte-identical (`logs/identity-*-recompute-bf16-tma-final.json`).
        - Open: calls of few row and column tiles leave SMs idle at every tile size. Splitting K across blocks along the canonical chain segments, each block one segment and a second pass summing them in order, would keep outputs bit for bit.
    - **Comparison at c = 1 / 8 / 16 / 32 / 64** (mist and vLLM in one run, after the mid-segment snapshots). Output tok/s:
      - 2,048 prompt tokens, 16 output (`logs/prefill-2048-2026-12-07-mid-segment-e2/`):

        | Model | mist | vLLM | mist / vLLM |
        |---|---|---|---|
        | Qwen3.5-0.8B | 338 / 634 / 1,041 / 1,055 / 1,066 | 346 / 618 / 1,000 / 1,078 / 1,107 | 0.98 / 1.03 / 1.04 / 0.98 / 0.96 |
        | Qwen3.6-35B-A3B | 118 / 179 / 194 / 197 / 196 | 121 / 165 / 231 / 157 / 156 | 0.97 / 1.08 / 0.84 / 1.25 / 1.25 |
        | Qwen3.8-27B | 35.1 / 58.5 / 62.0 / 62.4 / rejected | 38.8 / 77.2 / 74.4 / 74.5 / 74.3 | 0.90 / 0.76 / 0.83 / 0.84 / — |

        At c = 64 the 27B rejects requests with 429. Each 2,064-token request reserves 33 KV pages plus 81 recurrent-state pages, and the running requests plus the queue (one device's worth, `mist_capacity.md`) hold fewer than 64 of them. vLLM queues them instead. The bound stays (2026-12-07): it is the backpressure the horizontal scaling of `mist_stability.md` and `mist_capacity.md` relies on, and an unbounded queue would trade the node's predictable latency for this benchmark's throughput.
      - 128 prompt and 128 output tokens (`logs/table-2026-12-07-mid-segment-e2/`):

        | Model | mist | vLLM | mist / vLLM |
        |---|---|---|---|
        | Qwen3.5-0.8B | 672 / 4,593 / 7,513 / 12,062 / 16,931 | 605 / 3,783 / 5,730 / 11,492 / 16,037 | 1.11 / 1.21 / 1.31 / 1.05 / 1.06 |
        | Qwen3.6-35B-A3B | 243 / 1,230 / 1,920 / 2,884 / 4,070 | 201 / 1,035 / 1,649 / 2,628 / 3,251 | 1.21 / 1.19 / 1.16 / 1.10 / 1.25 |
        | Qwen3.8-27B | 68.6 / 479 / 782 / 1,123 / 1,003 | 65.5 / 455 / 737 / 750 / 764 | 1.05 / 1.05 / 1.06 / 1.50 / 1.31 |

        Concurrency clause (per-request P1 decode against half the c = 1 speed): mist holds up to c = 32 / 8 / 32 (0.8B / 35B / 27B), vLLM up to 32 / 8 / 8. At c = 16 the 35B's P1 is 116.6 against mist's threshold of 121.4 tok/s, and vLLM's is 98.7 against 100.4. In the previous run vLLM's was 100.4 against 100.2, so the 35B at c = 16 is the clause's closest point (`logs/table-2026-12-07-mid-segment-final/`).
      - **Open:** the 27B's prefill stays at 0.76–0.90 of vLLM's at every concurrency, the 35B's at c = 16 is 0.84, and the 0.8B's at c = 1, 32 and 64 is 0.96–0.98.
    - **Prefill-heavy comparison** (2,048 prompt tokens, 16 output; `logs/prefill-2048-2026-12-06-ea1c498/`). Output tok/s at c = 1 / 8:

      | Model | mist | vLLM | mist / vLLM |
      |---|---|---|---|
      | Qwen3.5-0.8B | 294 / 524 | 335 / 519 | 0.88 / 1.01 |
      | Qwen3.6-35B-A3B | 111 / 166 | 94 / 98 | 1.17 / 1.70 |
      | Qwen3.8-27B | 33.5 / 53.9 | 39.4 / 77.5 | 0.85 / 0.70 |

      **Open:** mist's prefill is slower than vLLM's on the 27B and on the 0.8B alone, so criterion 13 holds for the standard 128 / 128 table but not for prefill-dominated workloads. The gaps per 770-token step are listed above ("Where the 27B c = 8 time goes"): the delta rule and convolution (chunk-of-8 recurrence against vLLM's 64-token tensor-core chunks), the NVFP4 down projection's 1.4 waves of 128 × 128 tiles, and the FP8 and NVFP4 GEMMs' efficiency against CUTLASS's TMA kernels.
    - **Verified at `ea1c498`**, after the seventh batch and naming rounds 185–201; the later renames (`dc6a9ee`, `26b5999`) passed the same gates, with every log in `logs/gates-dc6a9ee/` and `logs/gates-26b5999/`:
      - **Gates.** fmt, clang-tidy, clippy in both configurations and the static check are clean. The default suite (972 processes) and the CUDA suite (1,229 processes) pass with full coverage and no finding; the archived CUDA log carries no commit id, so the per-commit logs start at `dc6a9ee`.
      - **Serving identity.** 80 generations each of the 0.8B, 35B and 27B are byte-identical to `40e5200`'s (`logs/identity-*-recompute-ea1c498.json`).
      - **Throughput** (`logs/table-2026-12-06-ea1c498/`, mist and vLLM in one run). Output tok/s at c = 1 / 8 / 32 / 64:

        | Model | mist | vLLM | mist / vLLM |
        |---|---|---|---|
        | Qwen3.5-0.8B | 683 / 4,715 / 12,090 / 16,990 | 606 / 3,794 / 11,473 / 15,999 | 1.13 / 1.24 / 1.05 / 1.06 |
        | Qwen3.6-35B-A3B | 245 / 1,233 / 2,900 / 4,072 | 204 / 1,035 / 2,698 / 3,252 | 1.21 / 1.19 / 1.07 / 1.25 |
        | Qwen3.8-27B | 68.9 / 476.2 / 1,124 / 996 | 62.8 / 455.3 / 748 / 766 | 1.10 / 1.05 / 1.50 / 1.30 |

      - **The 27B, repeated** (`-27b-run2/`, `-27b-run3/`): mist 68.9 / 475.7 / 1,123 / 995 and 68.9 / 475.8 / 1,119 / 995; vLLM 65.7 / 456.7 / 745 / 758 and 63.0 / 456.5 / 740 / 760. mist's lowest c = 8 run (475.7) is above every vLLM measurement on any day (448–474.0), so the cell left open at `40e5200` is closed.
    - **Verified at `40e5200`**, after the sixth batch and naming rounds 176–184:
      - **Gates** (at `15a90ce`; only TODO.md changed since): fmt, clang-tidy, clippy in both configurations and the static check are clean. The default suite (970 processes) and the CUDA suite (1,220 processes) pass with full coverage and no finding.
      - **Model trials** (release, `logs/trials-40e5200.log`): all 91 trials pass. Every model is served, loading timed apart: Qwen3.5-0.8B 1.84 s, 35B 26.91 s, 27B 22.15 s, kev-0.8b 1.19 s, kev-27b 16.82 s, Eos 1.77 s, Eos NVFP4 1.01 s, Kai 1.23 s, clef-flash 17.20 s. The fidelity reports are unchanged: kev-27b [−0.0135, 0.0044], 10 of 672 changed, 0.1356, quantized in 1,451 s (2,256 s at `a0c63a2`); Eos [−0.0146, 0.0189], 47 of 672 changed, 0.3313, quantized in 64 s.
      - **Serving identity.** 80 generations each of the 0.8B, 35B and 27B are byte-identical to `ed93fef`'s (`logs/identity-*-recompute-40e5200.json`).
      - **Throughput** (`logs/table-2026-12-06-40e5200/`, mist and vLLM in one run). Output tok/s at c = 1 / 8 / 32 / 64:

        | Model | mist | vLLM | mist / vLLM |
        |---|---|---|---|
        | Qwen3.5-0.8B | 636 / 4,459 / 11,890 / 16,788 | 588 / 3,193 / 8,173 / 13,909 | 1.08 / 1.40 / 1.45 / 1.21 |
        | Qwen3.6-35B-A3B | 237 / 1,198 / 2,862 / 4,037 | 203 / 1,043 / 2,682 / 3,246 | 1.17 / 1.15 / 1.07 / 1.24 |
        | Qwen3.8-27B | 67 / 462 / 1,120 / 994 | 65 / 455 / 766 / 790 | 1.03 / 1.02 / 1.46 / 1.26 |

      - **The 27B, repeated** (`-27b-run2/`, `-27b-run3/`): mist 67 / 463 / 1,114 / 992 and 67 / 462 / 1,116 / 991. vLLM 63 / 473 / 763 / 787 and 66 / 472 / 750 / 766. At c = 8 mist is 0.98 of vLLM in both repeats. Every other cell of all three runs is at or above vLLM.
      - **Not a regression.** An alternating A/B of the `a0c63a2` and `40e5200` binaries on the 27B gave 458.7–463.4 and 461.1–463.3 tok/s at c = 8 (`logs/ab-27b-a0c63a2-40e5200/`). mist measures about 1% lower than on 2026-12-05 with either binary. vLLM's 27B c = 8 has now measured 455–457 and 472–474 on different days, while other sessions' builds shared the host.
      - **Open at the time, closed at `ea1c498` (above): the 27B at c = 8.** mist's 461–467 tok/s sat inside vLLM's 455–474 spread, so this cell is not reliably at least vLLM's. The step is bandwidth-bound. Its largest kernel is the NVFP4 gate/up projection at 68.3 µs per call against vLLM's 65.8 µs, at 86% of DRAM peak. CUDA graphs measured slower (2026-11-29).
    - **Verified at `a0c63a2`**, the final build, after naming rounds 171 and 172 found no misleading name:
      - **Gates.** fmt, clang-tidy, clippy in both configurations and the static check are clean. The default suite (960 processes) and the CUDA suite (1,210 processes) pass with full coverage and no finding.
      - **Model trials, with the device-release check active.** All 9 models are served and pass their trials, loading timed apart:

        | Model | Loading |
        |---|---|
        | clef-flash | 18.88 s |
        | Eos | 2.93 s |
        | Eos NVFP4 | 1.91 s |
        | Kai | 1.67 s |
        | kev-0.8b | 2.29 s |
        | kev-27b | 13.52 s |
        | 0.8B | 3.61 s |
        | 35B | 32.77 s |
        | 27B | 23.34 s |

        Every served model and both quantizations end with the device verified released. The fidelity reports are unchanged: kev-27b quantized in 2,256 s, Eos in 99 s.
      - **Serving identity.** 80 generations each of the 0.8B, 35B and 27B are byte-identical to `ed93fef`'s (`logs/identity-*-recompute-a0c63a2.json`).
      - **Throughput.** mist and vLLM measured in the same run on this build (`logs/table-2026-12-05-a0c63a2/`). Output tok/s at c = 1 / 8 / 32 / 64:

        | Model | mist | vLLM | mist / vLLM |
        |---|---|---|---|
        | Qwen3.5-0.8B | 635 / 4,454 / 11,833 / 16,672 | 599 / 3,781 / 11,271 / 15,993 | 1.06 / 1.18 / 1.05 / 1.04 |
        | Qwen3.6-35B-A3B | 237 / 1,196 / 2,859 / 4,003 | 199 / 1,032 / 2,683 / 3,087 | 1.19 / 1.16 / 1.07 / 1.30 |
        | Qwen3.8-27B | 67 / 466 / 1,130 / 993 | 66 / 457 / 672 / 676 | 1.01 / 1.02 / 1.68 / 1.47 |

      - **The narrow 27B margins, repeated** (`logs/table-2026-12-05-a0c63a2-27b-run2/` and `-run3/`, mist and vLLM in each run):
        - At c = 1, mist ran 67.16 / 67.28 / 67.30 tok/s and vLLM 66.28 / 66.18 / 65.67.
        - At c = 8, mist ran 466.52 / 466.15 / 466.26 and vLLM 457.04 / 457.10 / 454.79.
        - mist's slowest run beats vLLM's fastest at both points. The runs vary by 0.14 and 0.37 tok/s for mist and by 0.61 and 2.31 for vLLM.
        - c = 32 and 64 repeat at 1.67–1.68 and 1.46–1.47.
      - **Concurrency clause** (per-request P1 decode against half the c = 1 speed): mist holds up to c = 32 / 8 / 32, vLLM up to 32 / 8 / 8.
    - **Earlier verifications** (`48a35ea`, `2593571`, `c913cec`), superseded by the one at `a0c63a2` above: the same gates passed with full coverage, all 9 models were served with loading timed apart, the fidelity reports and the serving identity were unchanged, and mist led vLLM at every measured concurrency (`logs/table-2026-12-05-*`).
    - **Naming rounds 159–160**, applied: `QuantizedCheckpointGivenHuggingFaceCacheLocation`, `tiny_kev_native_api_router`, the `repository_pin` parameters, and `CheckpointNotReadFromHuggingFaceCache` (the `mist fetch` hint stays on the hub client's `FileNotCached`). Every GPTQ launch documents all its errors. A defect, fixed with a failing test first: the pending-updates kernel reported an empty block as outside its columns (`AccumulateGptqBlockErrorsIntoPendingUpdatesBlockEmpty`).

Findings that bind the remaining work:
- Grid semantics verified bit for bit against `openjev/OpenJev-1.1-FP4@ad43ef8` (a compressed-tensors round-to-nearest build) and its BF16 source `openjev/OpenJev-1.1@1fd2467` on `layers.0.linear_attn.in_proj_qkv` (FP8: scale = bf16(row amax / 448), code = e4m3_satfinite(w / scale): 0 of 10,240 codes differ) and `layers.0.mlp.gate_proj` (NVFP4 with the stored global scale: block scale = e4m3(bf16(block amax / 6) x global), code = e2m1(w / (block scale / global)): 0 of 640 block scales and 0 of 10,240 codes differ). The stored global scale (6,400 for gate and up) is not 448 x 6 / amax of either tensor; ours follows NVIDIA's definition. OpenJev weights are CC-BY-NC, so no excerpt is committed; tests use synthetic values.
- Coverage: every `?` on an error that tests cannot trigger is an uncovered region (`^0` in llvm-cov); impossible errors go through `map_err(Variant)`/`and_then` chains, as the rest of the code base does.
- clippy `suboptimal_flops` (nursery, denied) requires `mul_add`; heisenberg forbids rustflags, so FMA is not enabled at compile time and `f32::mul_add` is a libm call: 1.77 ns against 0.075 ns per multiply-add on the AMD Ryzen 5 8500G (measured). Host GPTQ for the 27B would take about 6.5 hours; the Cholesky and the sweep therefore run as CUDA kernels (`fmaf` is native there), and the host `mist_gptq` becomes their bit-exact reference (same operation order and FMAs).
- Calibration records: `decision-v2/train.jsonl` (3,432 records) holds 1,386 structured (JSON object or array) states, 280 structured instructions and 240 structured option descriptions, which Kev renders as labelled text by its own Python code. mist's decision request carries strings only, and the strictness spec forbids reproducing another language's rendering, so the calibration set is the 1,729 records (2,117 questions) whose every text field is a string, in file order (`mist_kev_suite_records::expressible_records`; checked against an independent `jq` count).
- Windows run through `InferenceEngine` over the window backend, as decision-row requests whose token ids are activation-store row indices: the engine computes each record's shared state prefix once and forks its question rows from it, exactly as served, and each store row is computed once per pass, so the in-place scatter is safe.
- Calibration architecture: each one-layer window runs through the serving `CudaBackend` itself: the activation store is the window's embedding table and the tokens of a step are row indices into it; window 0 reads the real embedding; a scatter launch writes the residual stream back into the store; statistic launches (Gram accumulation, absolute maxima) sit at the projection inputs of the forward pass.

---

## Status 2026-12-01: start here

- `main` is `e275829` on origin (gate 177). Since the 2026-11-30 handoff below, these landed, each gated and bit-identical (80 generations of each of the 0.8B, 35B and 27B byte-identical to `logs/identity-*-base.json`):
  - `cc03f4b` / `192d4ea`: the chunked delta rule (8-token chunks), first-fit state fragments;
  - `fe41a37`: the decode delta-rule kernel issues its loads together;
  - `7a6e21c`: residual sums in F32 instead of double precision (the RTX 5090 runs F64 at 1/64 rate; exact for every finite result, checked over all 2³² BF16 pairs);
  - `a7a5dbe`: a gated attention layer's q, gate, k and v projections in one split-output launch when all are BF16;
  - `0457873`: attention head norm and rotation in one launch;
  - `afe46f8` / `206ce23`: rotary cosines and sines once per step (goal 4: they were computed in every head of every layer);
  - the row-grid (prefill) tiles load MMA operands with `ldmatrix`, drop row predicates on full tiles and check segment boundaries per chunk (weekend log, "Prefill tiles"): 27B prefill p50 581 → 554 ms at c = 1, the c = 8 prefill run 12.5 → 11.5 s; decode 62 / 431 / 1,032 / 933 on the 27B, 15,358 at c = 64 on the 0.8B;
  - FP8 split-output projections (weekend log, "FP8 split-output projections"): the 27B's q|k|v and z, and its attention queries, gates, keys and values, each run as one launch; 27B decode 64 / 442 / 1,047 / 947 (0.93 of vLLM at c = 8);
  - the delta-rule coefficient and convolution kernels launch one block per chunk that exists in the step (weekend log, "Chunk lists"): 0.8B c = 64 15,358 → 15,719 (vLLM measured 15,505 the same day), 35B c = 64 3,506 → 3,550.
  - the row-grid (prefill) tiles give one warp the staging of every chunk, signalled through per-buffer barriers, so the eight MMA warps never meet at a block barrier (weekend log, "Warp-specialized prefill tiles"): 27B prefill p50 553 → 520 ms and c = 8 prefill run 11.46 → 10.51 s, 0.8B c = 64 15,719 → 16,562, 35B c = 64 3,550 → 3,599.
  - SwiGLU loads and stores 16-byte vectors in 128-thread blocks, and `sigmoid` divides once by a selected numerator (weekend log, "Vector SwiGLU"): 27B c = 8 prefill run 10.51 → 10.23 s, 0.8B c = 64 16,562 → 16,680.
  - the add-and-RMS-norm kernels (plain, FP8, NVFP4) issue a thread's loads before its stores, keep the row in registers and quantize NVFP4 blocks across half-warps (weekend log, "Register-resident norms"): per call on the 27B at c = 8, FP8 6.05 → 3.76 µs and NVFP4 5.35 → 3.96 µs; 27B decode 442 → 447 at c = 8.
  - the 27B's BF16 beta/decay projection runs as extra thread blocks of its FP8 q|k|v|z launch (weekend log, "Paired beta/decay projection"): 27B decode 65 / 447 / 1,083 → 67 / 458 / 1,100 at c = 1 / 8 / 32, prefill p50 506 → 497 ms.
  - the NVFP4 expert tiles are row-grid tiles fed through shared memory by a staging warp (weekend log, "Row-grid expert tiles"): 35B decode 231 / 1,123 / 2,540 / 3,605 → 235 / 1,190 / 2,855 / 4,023, prefill p50 164 → 148 ms, c = 8 prefill run 3.69 → 3.16 s. Every 35B cell is now above vLLM's (200.5 / 1,041 / 2,672 / 3,065 on 2026-11-28).
  - the chunk coefficient kernel loads every value head's decays and gates up front, and FP8 token quantization moves 16-byte vectors held in registers (weekend log, "Coefficient prefetch and vector FP8 quantization"): per call on the 27B at c = 8, coefficients 6.42 → 5.41 µs and FP8 quantization 3.17 → 2.06 µs; 27B decode 458 → 461 at c = 8.
  - SwiGLU and the NVFP4 quantization of the down projection's input run as one launch (weekend log, "SwiGLU and NVFP4 quantization in one launch"): per call on the 27B at c = 8, 1.73 + 1.94 → 2.28 µs, 78 µs less per decode step; 27B decode 461 / 1,104 / 981 → 463 / 1,112 / 985 at c = 8 / 32 / 64, c = 8 prefill run 10.05 → 9.92 s.
  - The 35B's expert SwiGLU and grouped NVFP4 quantization run as one launch, each expert tile split across 128-thread blocks (weekend log, "Grouped SwiGLU and NVFP4 quantization"): per half-step at c = 32 65.4 → 49.4 µs and at c = 1 50.7 → 41.4 µs, 709 against 983 µs per 2,048-token prefill step; 35B decode 234 / 1,190 / 2,848 / 4,001 → 236 / 1,192 / 2,849 / 4,018, prefill p50 148.3 → 147.3 ms; the freed expert SwiGLU workspace gives 14 more KV pages (5,278 → 5,292).
  - A step's metadata arrays are laid out in one device block and uploaded with one copy instead of eleven blocking ones (weekend log, "One metadata copy per round"): the 0.8B c = 8 step loses 52 µs of copy gaps; 0.8B decode 624 / 4,406 / 11,761 / 16,643 → 636 / 4,477 / 11,937 / 16,714, prefill p50 56.5 → 55.9 ms.
- Same-day comparison, 2026-12-01 (`tools/bench_table.sh`, `logs/table-2026-12-01/`; `mist_bench` closed loop, 128 input and 128 output token ids per request, 8 measured requests per unit of concurrency). Output tok/s at c = 1 / 8 / 32 / 64:

  | Model | mist `d75986a` | vLLM (pinned image) | mist / vLLM | llama.cpp `b1b770d` |
  |---|---|---|---|---|
  | Qwen3.5-0.8B | 624 / 4,393 / 11,767 / 16,539 | 600 / 3,764 / 11,338 / 15,890 | 1.04 / 1.17 / 1.04 / 1.04 | 485 / 1,097 / 1,274 / 1,739 |
  | Qwen3.6-35B-A3B | 235 / 1,189 / 2,836 / 3,992 | 202 / 1,032 / 2,667 / 3,244 | 1.16 / 1.15 / 1.06 / 1.23 | 215 / 479 / 516 / 729 |
  | Qwen3.8-27B | 67 / 461 / 1,105 / 981 | 62 / 457 / 747 / 765 | 1.08 / 1.01 / 1.48 / 1.28 | 73 / 60 / 36 / 220 |

  Later the same day, mist `e275829` (`logs/bench-final-e275829.log`, same client settings): 0.8B 637 / 4,478 / 11,879 / 16,790, 35B 237 / 1,201 / 2,856 / 4,017, 27B 67 / 463 / 1,112 / 985, which is 1.06 / 1.19 / 1.05 / 1.06, 1.17 / 1.16 / 1.07 / 1.24 and 1.08 / 1.01 / 1.49 / 1.29 of the vLLM run above.

  mist and vLLM run the same checkpoints (0.8B BF16; 35B `RedHatAI/Qwen3.6-35B-A3B-NVFP4`; 27B `RedHatAI/Qwen3.8-27B-NVFP4`, NVFP4 and FP8). vLLM uses defaults, except `--max-model-len 32768` for the 35B and 27B, and `--max-num-seqs 135` for the 27B, which it requires. llama.cpp runs GGUFs (0.8B BF16, 35B and 27B UD-Q4_K_M, so 4-bit everywhere) with `-ngl 99 -np 64 -c 32768`.
  - Every cell of the throughput clause is at or above vLLM. The smallest margin is the 27B at c = 8 (461 against 457), inside vLLM's own run-to-run spread (its 27B c = 8 measured 456.5 and 474 on two other days).
  - The concurrency clause: the slowest 1% of requests stay above half their single-request speed up to c = 32 / 8 / 32 for mist and 32 / 8 / 8 for vLLM (0.8B / 35B / 27B; per-request P1 decode tok/s in the same JSON files). That is at least vLLM's at every measured concurrency.
- Where the margins can grow (kernel timelines of 2026-12-01; the weekend-log entries give the per-kernel numbers):
  - 27B decode at c = 8, per step against vLLM's trace:
    - NVFP4 gate/up short tiles: 68.3 against 65.8 µs per call, at 86% of DRAM peak (Nsight, 2026-12-01). Section 10 lists what did not move it: persistent tiles, deeper pipelines, 64-byte chunks, narrow tiles and a tile-contiguous read order. The 27B c = 8 step is 16.2 ms of kernels, of which 13.5 ms are projections that stream their weights once.
    - The delta-rule chain: coefficients 5.4, convolution 3.9, delta rule 19 and gated norm 2.0 µs, against vLLM's 22 + 2.1 + 1.2.
    - Its down, out and q|k|v|z projections are already faster than vLLM's.
  - Host time per step (timelines and a `perf` profile, 2026-12-01): after the one-copy metadata upload, each step still waits about 8 µs between the forward pass and the readout (the backend awaits the forward pass to attribute kernel failures to it), about 9 µs before the readout copy, 26 µs of host work before the next upload, and 14 µs for the metadata copy itself. The engine thread's own Rust code is under 2% of its samples; the rest is the CUDA driver's launch and synchronization paths. This is about 3% of a 0.8B c = 8 step and 0.4% of a 27B one. Removing it needs host work overlapped with the GPU (planning step N + 1 while step N runs) or a pinned upload buffer (14 → about 4 µs).
  - Prefill per token on the 27B is still behind vLLM's (NVFP4 and FP8 GEMMs at about 1.3× and 1.25×, the delta rule at 2.8×, the convolution at 4×). The throughput table is decode-dominated, so this costs about 1–2% per round.
  - 0.8B at c = 1 / 32 / 64 leads by 4%: the tall tiles and the short-tile chains (section 10 lists what did not help).
  - The convolution kernel's gate derivation still uses double-precision `exp`/`log1p`. An F32 stand-in measured 0.4–0.7% faster but is not exact; an exact form would use per-input tables computed at load.

## Handoff 2026-11-30: start here

**State**
- `main` on origin holds milestones A–F of the weekend plan and this file, gated with `tools/gate.sh` and pushed. E (CUDA graphs) was closed by measurement: graphs are slower on this host (below).
- The host checkout is `~/workspace/intentee/mist` (the gate runs there, on `main`). Parallel work happens in the worktree `~/workspace/intentee/bench/claude-session/worktrees/tensor-cores` (branch `tensor-cores`), fast-forwarded into `main` only between gates.
- Session tools are in `~/workspace/intentee/bench/claude-session/tools/`:
  - `gate.sh N`: the full gate in the main checkout, logged to `logs/gateN.log`; pushes `main` only on exit 0 with three "No errors found".
  - `bench_table.sh` (mist and vLLM rows) and `bench_table_llama.sh` (llama.cpp rows): drive each server with `mist_bench`.
  - `profile_mist.sh`: CUPTI per-kernel totals of a mist run.
  - `sweep_constant.sh`: sweeps one kernel constant over benchmark runs.
  - `move_fn.sh` / `move_fn_after.sh`: move a function, for Heisenberg's method order.
- Logs, including every benchmark report and profile cited below, are in `logs/` beside the tools.
- The host has a 540 W GPU board power cap and OOM guards, both persisted in `/etc/nixos/configuration.nix` (weekend log, 2026-11-28 entries). ComfyUI is stopped while the session works and is restarted when it ends (`sudo systemctl start comfyui`).

**Comparison table** (2026-11-29, `mist_bench` from `7348a8a`):
- Workload: closed loop, 128 distinct seeded token-id prompt tokens and 128 output tokens per request (EOS ignored), 8 measured requests per unit of concurrency after one warm-up, seed 1, 540 W cap, one engine at a time on the RTX 5090.
- Cells are output tok/s at c = 1 / 8 / 32 / 64; the slowest-1% per-request output rate at c = 64 is in parentheses.

| Model | mist `3aef011` | vLLM 0.34.0 | llama.cpp `b1b770d` |
|---|---|---|---|
| Qwen3.5-0.8B | 593 / 3,957 / 7,385 / 9,090 (128) | 605 / 3,784 / 11,442 / 15,880 (221) | 482 / 1,082 / 1,265 / 1,765 (25) |
| Qwen3.6-35B-A3B | 224 / 986 / 1,759 / 2,195 (30) | 200 / 1,030 / 2,624 / 3,254 (34) | 222 / 485 / 541 / 730 (9) |
| Qwen3.8-27B | 58 / 333 / 458 / 482 (6.1) | 63 / 474 / 744 / 766 (10.4) | 73 / 60 / 36 / 219 (0.8) |

- mist / vLLM: 0.8B 0.98 / 1.05 / 0.65 / 0.57; 35B 1.12 / 0.96 / 0.67 / 0.67; 27B 0.92 / 0.70 / 0.62 / 0.63.
- Weights:
  - mist and vLLM run the same checkpoints: Qwen3.5-0.8B BF16, `RedHatAI/Qwen3.6-35B-A3B-NVFP4@e94a930c` and `RedHatAI/Qwen3.8-27B-NVFP4@5dd2bd1f`.
  - llama.cpp runs unsloth GGUFs with verified hashes: 0.8B BF16, and UD-Q4_K_M for the 35B and 27B. Those are different weights, so its numbers are not a like-for-like comparison.
- Non-default flags:
  - vLLM image `vllm/vllm-openai@sha256:20fdb089…`; `--max-model-len 32768` for the 35B and 27B (it refuses their declared contexts on this GPU); `--max-num-seqs 135` for the 27B (it requires it).
  - llama.cpp `-ngl 99 -np 64 -c 32768`.
  - mist has no flags.
- llama.cpp's 27B rows at c = 8 and 32 are anomalous (slowest-1% rates 3.3 and 0.6 tok/s) and were not investigated.
- Reports: `logs/table/{mist,vllm,llama}-<model>.jsonl`, with each server's log beside them. They predate the renaming of the report keys: `requests`, `input_tokens`, `output_tokens`, `duration_s`, `request_rate_p50_tok_s` and `request_rate_p01_tok_s` are now `measured_request_count`, `input_tokens_per_request`, `output_tokens_per_request`, `measured_duration_s`, `per_request_output_tokens_per_s_p50` and `per_request_output_tokens_per_s_p1`. The OpenAI subcommand is now `openai-completions --model <name>`, and `mist-generate` takes no model.

**Goal 1 is still open: the performance spec fails.**
- At the table above, mist matches or beats vLLM at c = 1 on the 0.8B and the 35B, and at c = 8 on the 0.8B. It reaches 0.57–0.70 of vLLM from c = 32 up on all three models, and 0.70 at c = 8 on the 27B.
- Since the table, kernel changes landed (weekend log, G):
  - 2026-11-29: the counting-sort `group_expert_assignments`, 32-row tall tiles that cover calls of up to 64 rows, logit and split-output projections on row-grid tiles above 32 rows, and 64 × 64 row-grid tiles with two stage buffers.
  - 2026-11-30: the prefetching delta rule under its real launch bound, attention over query tiles, and split-output kernels without spills.
- mist `8d53dc1` now runs the following (`logs/bw-router-tall-<model>.decode.jsonl`; same workload; output tok/s at c = 1 / 8 / 32 / 64, slowest-1% at c = 64 in parentheses). The coalesced tall tiles and the router on tall tiles are new since `e4723ab`:

  | Model | mist now | mist / vLLM |
  |---|---|---|
  | Qwen3.5-0.8B | 594 / 3,993 / 9,742 / 12,804 (180) | 0.98 / 1.06 / 0.85 / 0.81 |
  | Qwen3.6-35B-A3B | 224 / 1,038 / 2,224 / 2,917 (42) | 1.12 / 1.01 / 0.85 / 0.90 |
  | Qwen3.8-27B | 59 / 383 / 863 / 856 (11.1) | 0.94 / 0.81 / 1.16 / 1.12 |

  Since then (beta and decay in one launch, argmax blocks sized from the device, NVFP4 gate and up in one launch, input quantization inside the norm, grouped decode attention): 0.8B 594 / 3,983 / 9,859 / 12,991 (0.98 / 1.05 / 0.86 / 0.82 of vLLM); 35B 224 / 1,038 / 2,249 / 2,960 (1.12 / 1.01 / 0.86 / 0.91); 27B 62 / 397 / 891 / 882 (0.98 / 0.84 / 1.20 / 1.15).

  With attention on tensor cores (weekend log, "Attention on tensor cores"): 0.8B 597 / 4,070 / 10,085 / 13,307 (0.99 / 1.08 / 0.88 / 0.84 of vLLM); 35B 225 / 1,063 / 2,283 / 3,041 (1.12 / 1.03 / 0.87 / 0.93); 27B 62 / 402 / 910 / 899 (0.98 / 0.85 / 1.22 / 1.17). Prefill (2,048 + 16 tokens), p50 at c = 1 and the c = 8 run: 0.8B 77 ms and 1.50 s (vLLM 46 ms, 0.86 s); 35B 197 ms and 4.53 s (131 ms, 3.07 s); 27B 710 ms and 15.9 s (410 ms, 6.31 s).

- The 27B flattens from c = 32 to 64 because of capacity. Its recurrent state takes 75 pages per sequence (about 144 MiB of F32 delta-rule state over its linear-attention layers), so its 2,948 pages hold about 38 concurrent 256-token requests. vLLM flattens there too (744 → 766).
- The concurrency at which the slowest 1% decode at half their single-request speed was not measured as a sweep.
- c = 64 per-kernel profiles of `3aef011` (`logs/prof-c64-<model>.txt`; times per step over about 650 rounds, prefills included), against the bytes each kernel must move at 1.79 TB/s:

  | Kernel | 0.8B | 35B | Floor and efficiency |
  |---|---|---|---|
  | `gated_delta_rule_heads` | 1.67 ms | 5.43 ms | F32 state read and written: 1.35 ms and 4.5 ms floors, so 80–83% |
  | Expert gate/up + down | none | 7.3 ms | about 221 experts touched per layer, 13 GiB per step: at the floor |
  | `group_expert_assignments` | none | 1.64 ms | pure overhead; now a counting sort |
  | BF16 tall tiles (linear, split output) | 1.68 ms | 2.6 ms | about 45–50% of bandwidth |
  | LM head (`logit_mma_tall_tiles`) | 0.63 ms | 1.57 ms | 508 MB and 1.0 GB of weights: 45% and 36% |
  | Prefill row-grid tiles | 0.65 ms | 1.2 ms | |

- c = 64 profile of the 0.8B at `0594e9d` (`logs/prof-c64-attn-tiles-08b.txt`), per decode step of about 5.4 ms (vLLM: 4.0 ms):
  - the delta rule 1.43 ms, 90% of its F32-state floor;
  - BF16 tall tiles 1.40 ms, 31% of bandwidth (gate/up: 14.7 MB in 26.9 µs);
  - the split-output row grid 0.34 ms;
  - the LM head on row-grid tiles 0.33 ms, 85% of bandwidth;
  - attention 0.25 ms;
  - argmax 0.08 ms.
- The tall tiles are the remaining lever at c ≥ 32. Section 10 lists the four forms measured on 2026-11-30 that did not help.

- All three checkpoints declare `mamba_ssm_dtype: float32`. vLLM uses it: `Qwen3_5ForConditionalGenerationConfig.verify_and_update_config` (`vllm/model_executor/models/config.py` in the pinned image) copies it into `mamba_ssm_cache_dtype` when that is `auto`. So vLLM moves the same F32 recurrent state, and mist's delta rule (98% of that floor at c = 32 on the 0.8B) is not the gap.
- **Prefill is the largest gap.** Workload: 2,048 prompt tokens and 16 output tokens, 4 requests per unit of concurrency (`tools/bench_prefill.sh`, `logs/prefill/`). Latency p50 at c = 1, and the whole run at c = 8:

  | Model | mist `bac2d23` | mist `9351b63` | mist `e4723ab` | vLLM |
  |---|---|---|---|---|
  | 0.8B, c = 1 | 131 ms | 108 ms | 89.6 ms | 46 ms |
  | 0.8B, c = 8 run | 2.81 s | 2.23 s | 1.84 s | 0.86 s |
  | 35B, c = 1 | 352 ms | 291 ms | 235.6 ms | 131 ms |
  | 35B, c = 8 run | 9.43 s | 7.60 s | 5.82 s | 3.07 s |
  | 27B, c = 1 | 1.29 s | 0.92 s | 0.84 s | 0.41 s |
  | 27B, c = 8 run | 34.6 s | 22.9 s | 19.7 s | 6.31 s |

- Profile of one 2,048-token prefill at `bac2d23` (`logs/prof-prefill-<model>.txt`):
  - 0.8B, 99 ms in total: the convolution 26 ms (now about 3 ms), the delta rule 25 ms, attention 25 ms, projections 19 ms.
  - 35B, 275 ms in total: attention 81 ms, the convolution 45 ms (now about 5 ms), the delta rule 42 ms, experts 51 ms, split-output projections 25 ms.
- The two remaining prefill items are plan D.6:
  - the delta rule walks a sequence's tokens one by one, so it needs the chunked (WY / UT-transform) form on tensor cores, as FLA computes it;
  - attention prefill runs on CUDA cores.
- Constraints on the two prefill rewrites, from the code at `25841ba`:
  - **Attention (done 2026-11-30, weekend log "Attention on tensor cores"; the notes below describe the CUDA-core kernel it replaced):** `attend_heads` ran one block per (token, query head). It folded keys in tiles of head-dimension keys (256) with an online softmax, so the tile size was part of the arithmetic.
    - A bit-exact GQA-grouped prototype (keys and values read once per group, reductions and state kept per head; see section 10) was slower: the per-head reductions serialize and the per-head state spills at the 64-register cap of 1,024-thread blocks. A faster variant needs warp-parallel group reductions (each warp reduces every head of its 32 keys, then warp g finishes head g: the same trees) and register-resident per-head state templated on the group size, or smaller blocks, which change the key slices and so the numerics.
    - Staging key and value tiles in shared memory, shared by the 8 query heads of a KV head or by neighbouring tokens, would cut the L2 re-reads (each 2,048-token prefill re-reads its keys about 16 GB per layer from L2) without changing any query's arithmetic. But one 256-key × 256-dimension BF16 key tile is 128 KB, beyond the 48 KB of static shared memory, so it needs dynamic shared memory or a column-split key tile that keeps the same reduction trees.
    - A tensor-core flash-attention kernel changes the numerics. It keeps the determinism specs only if every query's arithmetic depends only on its absolute key positions (tiles aligned to absolute positions), and if the decode path uses the same arithmetic. Otherwise `prefill_split_across_steps_gives_identical_logits` and the snapshot-resume tests would see a 1-token prefill chunk computed differently from the same token inside a longer chunk.
  - **Delta rule:** `gated_delta_rule_heads` applies the recurrence token by token. The chunked WY / UT-transform form (as FLA computes it) reassociates the state update, so its rounding depends on chunk boundaries. To keep split prefills and snapshot resumes bit-identical, chunks must be aligned to absolute positions; snapshots and prefill splits must fall on chunk boundaries, or a partial chunk must use the same arithmetic as the full one; and decode must reproduce the same per-token result. This is a numerics change to analyse and bound (section 3), and it may need a user decision on whether decode and prefill may differ.
  - **Experts in prefill:** about 64 tokens per expert at a 2,048-token prefill, cut into 8-row expert tiles (one MMA fragment), so each expert's weights are re-read 8 times per projection. Taller expert tiles (R fragments, the grouping kernel cutting tiles at 8R rows, `quantize_nvfp4_grouped_rows` following) would cut that. Decode, with about 2 tokens per expert, skips empty fragments.
- The next levers, by size:
  - The LM head still reaches only 36–45% of bandwidth at 64 rows. Each block re-reads every input row through L2, about 2 GB per step on the 0.8B and 4 GB on the 35B against 0.5 / 1 GB of weights, so it needs more output columns per block.
  - Prefill on tensor cores (plan D.6).
  - The 27B's FP8 and NVFP4 short tiles (35% and 32% of its c = 1 kernel time).

**E, CUDA graphs: closed by measurement. Graphs are slower on this host, so N_graph = 0.**
- c = 1 CUPTI per-kernel profiles of `3aef011`:
  - 0.8B: kernels cover 3,586 ms of a 3,925 ms span (91.4%);
  - 27B: 38,337 of 38,578 ms (99.4%).
- Idle-gap histogram, 0.8B at c = 1, 17 requests of 128 + 128 tokens (`logs/idle-c1-qwen3.5-0.8b.txt`, CUPTI `inject_idle.cpp`), counted over kernels and copies:

  | Gap | Count | Total |
  |---|---|---|
  | < 2 µs | 663,870 | 37 ms |
  | 2–5 µs | 13,409 | 57 ms |
  | 5–20 µs | 12,386 | 132 ms |
  | 20–100 µs | 174 | 6 ms |
  | 0.1–1 ms | 130 | 54 ms |
  | > 1 ms | 51 | 548 ms (load and waiting for the client) |

- The 2–20 µs gaps are inside steps: about 12 per step, 188 ms, 5% of the run.
- Prototype on an unmerged branch, deleted after measuring:
  - `CudaKernels` launched on an owned blocking stream instead of the legacy stream. This alone left throughput unchanged: 593 tok/s at c = 1, as in the table.
  - The forward-pass launch list was stream-captured once per decode count n = 1..16 and replayed whenever a round's counts were (n, n).
  - Capture kept PDL: all 319 edges of the 0.8B's 320-node graph are programmatic (`cuGraphGetEdges_v2`: from port and type both programmatic).
- Output tok/s, graphs off → on (`logs/graphs-<model>-n{0,16}.jsonl`):

  | Model | c = 1 | 2 | 4 | 8 | 16 |
  |---|---|---|---|---|---|
  | Qwen3.5-0.8B | 593 → 579 | 1,136 → 1,104 | 2,151 → 2,100 | 3,917 → 3,848 | 5,224 → 5,183 |
  | Qwen3.6-35B-A3B | 224 → 220 | 392 → 384 | 641 → 636 | 984 → 978 | 1,298 → 1,283 |

- Why: the same idle histogram with graphs on (`logs/idle-graphs-n{0,16}-c1-0.8b.txt`, same binary):
  - the sub-2 µs gaps vanish;
  - the 2–20 µs gaps stay (6,609 against 7,817), so they are device-side waits between dependent grids, not host launch rate;
  - each graph launch adds a 0.1–1 ms gap under CUPTI, and costs about 40 µs per step without it.
- The earlier unmerged measurement (+3–9%, section 5) predates PDL, which already overlaps most launch latency.
- What would remove the remaining gaps is fewer dependent grids per step (fusion), not graphs. `GRAPH_POOL_BYTES` stays 0.
- Profiles: `logs/prof-c1-qwen3.5-0.8b.txt` and `logs/prof-c1-qwen3.8-27b.txt`.

**Goals, at this handoff**

| Goal | Status |
|---|---|
| 1 | **Open:** performance (above) |
| 2, 3, 11 | Hold: the gate is clean (Heisenberg, both coverage checks, clippy in both configurations, clang-tidy, every test and model trial). A project-wide rules audit (all 1,728 Rust and CUDA files) found no code comments other than the `# Errors` doc sections that clippy requires, no suppressions, TODO notes, regular expressions, `unsafe` outside the two FFI crates, panicking calls outside test modules, sleeps, mocks or tuple returns; its one finding, parameter-name comments in two kernel headers, was removed by restructuring (`95e7584`). The remaining `unwrap_or` calls encode defined semantics: the E4M3 NaN code, and the OpenAI protocol's optional fields. |
| 4 | Holds. This session's duplicates were fixed: NVFP4 input global scales are decoded once per load and shared with their accumulator scales (`62c1cbe`); expert inputs are quantized once per token for every expert. Later changes compute each launch quantity once on the host (convolution chunks per sequence, tile row counts) and pass it to the kernel. |
| 5 | Holds: a heuristics scan of every production line added since `44cf38d` found only deterministic algorithms and the layout's first-rejection pattern; tile kinds are chosen from the declared row counts by measured crossovers |
| 6 | Holds: all seven served models (Qwen3.5-0.8B, Qwen3.6-35B-A3B, Qwen3.8-27B, Kev, Decision-2.0-Kai, Decision-2.0-EOS, Clef-Flash) have checkpoint and served trials, with load time excluded |
| 7 | Holds: blind naming rounds 53–79 cover the names of this session (69–70 the expert tiles, 71–72 `mist_bench` and the load-time scale table, 73 the expert grouping, 74–75 the tall-tile crossover, 76 the token-chunked convolution, 77 the expert tile rows, 78 the NVFP4 row-grid tiles, 79 the staged delta-rule state) |
| 8 | Holds. The benchmark's HTTP connections and the fixture engine's server are no longer detached tasks: each connection is joined with its request, and the fixture engine is shut down and joined, with every result checked. No new device resources: all kernels and workspaces live in the startup reservation. |
| 9 | Holds: only the `mist` and `mist_bench` binary tests spawn their own binaries; the SIGINT trial runs `setpriv` → `mist serve` (CUDA only); `nvcc` runs in the build script |
| 10 | **Open:** macOS can only be tested on a Mac. Statically, the default configuration has no Linux-only code: the kernel build script and the SIGINT trial are gated to Linux and CUDA, and `mist_bench` uses portable tokio and hyper. |

**Decisions (2026-11-30)**
- The user left algorithm choices to the session ("you need to make the call ... do not ask me about algorithms, feel free to keep improving the project"). They also said that macOS is verified by testing on Linux ("Linux testing suffices"), that the host's power cap suffices (no NVML check in mist), and that mist must stay self-contained at runtime.
1. **Hardware safety:** the host-level 540 W cap and OOM guards stay; mist gets no NVML check.
2. **Prefill arithmetic: option (a), the same chunked arithmetic in prefill and decode, with chunks at absolute positions.**
   - Option (b), chunked prefill with per-token decode, is out. Generated tokens are cacheable: `AdmittedGeneration::plan_step` passes `known_token_ids`, which grow with every sampled token, as `cacheable_token_count`, so state snapshots are taken during decode too.
   - Under (b), a later prompt that extends an earlier conversation would resume from a decode-computed snapshot, and its output would depend on whether the cache hit. That breaks "a request's output depends only on its input". Making only prompts cacheable would remove an existing feature.
   - Design for (a):
     - Chunk boundaries at multiples of C, with C dividing the KV page and the snapshot interval (64).
     - Prefill runs the chunked gated delta rule (as FLA computes it, on tensor cores with canonical MMA chains).
     - Decode keeps the chunk-start state S0 and computes its token's row incrementally: row m of A = (βK)Kᵀ with decays, row m of T = (I + A)⁻¹ by forward substitution over the cached rows, then w_m, u_m, v_new_m = u_m − w_m S0, and the output from S0 plus the intra-chunk sum. It updates S only when a chunk completes.
     - Each row depends only on earlier rows, so a full-length reduction with exact zeros past row m gives the same bits as the prefill chunk.
     - Cost: per head and sequence, C rows of k, v_new and T besides S0: about 80 KB at C = 64, against the 64 KB state, or 17 KB at C = 16. That counts against capacity, and the 27B is capacity-bound at c ≥ 32.
     - Attention: tensor-core tiles aligned to absolute key positions in both paths, with the query padded to an MMA fragment in decode, as the projection tiles already do.
   - It is a multi-session project: kernels, decode state layout and capacity accounting, plus bit-identity tests between a chunk prefilled whole and the same tokens decoded one by one.
   - Implemented 2026-11-30 (weekend log, "Chunked delta rule") with 8-token chunks and forward substitution on the deltas. Instead of the rows of T, the open chunk keeps its keys, deltas and log decay sums in the state pages.
3. **Asynchronous scheduling** (preparing step n + 1 while step n runs) changes the scheduler's structure but not its spec; no decision is needed unless you object.

**Next steps that need no decision, by expected size:**
- The NVFP4 and FP8 short tiles (the 27B at c = 1 / 8) run at 70–88% of bandwidth. Larger chunks or deeper pipelines measured worse (section 10, dynamic shared memory), so a gain would need a different tile structure.
- The 0.8B at c = 32 / 64: the coalesced tall tiles reach about 46% of DRAM, bound by L2 sectors (the activation re-reads of 16-column tiles). Wider column tiles cut that traffic, but they halve the blocks of narrow projections. Earlier forms that measured worse (section 10):
  - smaller batches, column-parallel warps and row-grid tiles at 64 rows;
  - several column tiles per block;
  - asynchronous-copy staging;
  - two column halves per warp.
- What the measurements say about the tall tiles:
  - The tiles in flight matter more than the bytes per tile: fewer, wider blocks lose even when they hold more in flight.
  - 16-row tiles (two fragments) were measured with the same 64-row cap and lost too: 7,491 / 8,342 against 7,995 / 9,196 at c = 32 / 64 (2026-11-29 sweep).
  - A gain likely needs a different decomposition of the canonical 8-segment chain than one warp per segment. Spreading one tile's segments over several SMs as a thread-block cluster did not help (section 10): a narrow call is bound by each warp's chain of dependent k-group batches, not by the SMs it occupies.
- Decode attention at many sequences: one 1,024-thread block per sequence and head at 13.5 µs, 0.25 ms per 0.8B step at c = 64.
- Done (weekend log, "beta and decay in one launch"): the 27B's beta and decay input projections run as one launch; 27B decode +1.3 to +3.4%.
- Why narrow tall-tile calls are slow (Nsight Compute, 0.8B c = 64, `logs/ncu-tall-stalls-08b.ncu-rep`): a 1,024-column call is 2 × 64 blocks of 8 warps, 16% achieved occupancy, two warps per scheduler; per issued instruction it stalls 4.0 cycles on global loads, 2.6 on fixed-latency results (the MMA accumulator chains) and 1.9 on shared memory, at 27–33% of DRAM and 9–13 µs per call (about 48 calls per step). The whole call is 1,024 warps against room for 8,160, so no single latency dominates: prefetching, more batches per warp and shorter tiles each measured worse (section 10). A gain needs more independent work per call within the canonical 8-segment arithmetic.
- Small kernels at c = 64 on the 0.8B (`logs/prof-c64-tall-coalesced-08b.txt`): convolution 5%, add-and-RMS-norm 3.6%, SwiGLU, L2 normalize, argmax and gated RMS norm 1–1.6% each. Their CUPTI durations partly overlap their predecessors under programmatic launch, so fusions would gain about 1–2% each.
- The argmax pass now runs at about 90% of DRAM at c = 64 (weekend log, "argmax blocks sized from the device"); fusing it into the vocabulary projection's epilogue would still drop the 63.5 MB logit write and read. Fusing argmax into the vocabulary projection's epilogue (per-row, per-tile rankings that keep the first non-finite logit, the allowed-token mask and the lowest-id tie-break) would drop the 63.5 MB logit write and the 78.6 µs argmax read on the 0.8B at c = 64: about 2.3%.
- A bit-exact GQA-grouped attention with warp-parallel group reductions only for rounds of many sequences (section 10 has both prototypes); it pays only at c ≥ 8. The query tiles (weekend log) already share keys and values across the tokens of a prompt; a GQA group would also share them across query heads.

---

## Weekend session (2026-11-28 →), on the benchmark host only

**User decisions this session**
- Decisions 1, 2, 4 and 5 of section 8 were delegated: "please figure the most declarative, unambiguous, scalable, reliable, quality way to achieve this, with good architecture, maintainability"; "you are free to pick the best solution, optimize for quality and best practices".
- 27B: "it needs to work; i've been even using 35B q4_k_m quantization on this card, so both 27B and 35B must work (quantized, sure, but you need to test them); if necessary to do quantization, do offline quantization".
- ComfyUI may be stopped while working (restart it at the end); gated commits go to origin `main`; use only this host.
- "after you are done with everything, can you do a table with performance comparison between mist, llama.cpp, vllm?"
- Purpose restated: "a maintainable easy to use, fast runner that can replace Paddler, or llama.cpp for me; it needs to be at least as fast as VLLM (or faster) with the specific hardware and models i mentioned".
- "also make sure that the entire codebase is either in cuda or rust"; clarified: "yeah thats fine, rust cuda, config, docs data etc is fine". Audit (2026-11-28): tracked code is Rust and CUDA only; the Makefile, CI YAML (one bash step installs the pinned nvcc packages), TOML, Markdown and JSON fixtures are configuration, docs and data. New tooling (the benchmark client `mist_bench`) is Rust.
- "ok i am going afk, be back in a few days, please work autonomously on the project".

**Decisions made (the approved plan; approving it approved the spec edits listed in it)**
1. 27B = `RedHatAI/Qwen3.8-27B-NVFP4@5dd2bd1f`: no own quantizer; vLLM runs the identical weights. Its `config.json` declares FP8 E4M3 weights with one scale per output channel and dynamic per-token FP8 activations (attention, linear-attention q|k|v / z / out, MLPs of layers 56–63), NVFP4 W4A4 for the other MLPs, an FP8 KV cache with static per-layer `k_scale` / `v_scale`, and F32 recurrent state (`mamba_ssm_dtype`).
2. Activations are quantized exactly as each checkpoint declares (W4A4, W8A8); W4A16 goes away.
3. Capacity: recurrent state lives in KV pages (a request reserves its KV pages plus `ceil(state bytes / page bytes)` state pages), batch rows are fixed at 256, and the served context is min(declared, the longest single request the pages hold). Spec edits in `mist_capacity.md` and `mist_models.md` as the plan words them.
4. Tensor cores through a bit-exact arithmetic model verified on the device (MMA-Sim, arXiv 2511.10909: FDA with 25 fractional bits and round-toward-zero for BF16/FP8, groups of 16 with 35 fractional bits for NVFP4); the PTX comes from vendored CUTLASS/CuTe atoms (clang-tidy forbids our own inline assembly, CCCL has no `mma.sync`).
5. CUDA graphs per decode sequence count up to a measured crossover, with a graph pool counted in the budget from a per-node constant measured for the pinned driver API version, verified at startup.

**Milestones, in order:** A close the handoff; B capacity in pages and served context; C Qwen3.8-27B end to end; D tensor cores; E CUDA graphs; F `mist_bench` and the mist / llama.cpp / vLLM table; G closing sweeps. The full plan is `~/.claude-1/plans/read-todo-md-and-pick-radiant-wilkes.md` on the host.

**Progress log**
- A.1 done (`7beec92`): the fused convolution and gate-derivation launch. Defect found by `highest_vocabulary_logit_is_the_greedy_choice_of_the_same_logits` and fixed: a model with fewer than 32 convolution channels launched blocks of fewer than one warp, so some gates were never derived (`FixedLaunchShape::channel_blocks_of_at_least_one_warp`). Outputs bit-identical to `44cf38d` (40 Qwen3.5-0.8B and 24 Qwen3.6-35B-A3B generations). Host, output tok/s, `44cf38d` → `7beec92`: 0.8B 577 → 592 / 3,436 → 3,509 / 7,196 → 7,238 / 7,693 → 7,714 at c = 1 / 8 / 32 / 64; 35B +1.7% at c = 1, +1.1% at c = 8, flat at c = 32.
- A.2 done (`57f33e8`): the low-rank update tiles kernel diverged from the rows kernel for ranks above 32 (32-column staging chunks gave lanes 0–7 columns the canonical order gives lanes 8 and up); reproduced at rank 48 first, fixed in `accumulate_projection_chunk`; Kev (rank 16) is unchanged.
- B done: capacity in pages.
  - Spec: `mist_capacity.md` (state in pages, served context, batch rows) and `mist_models.md` (FP8 per output channel, activations and KV as the checkpoint declares, room for one request of the served context).
  - Engine: `CapacityPlan { bytes_per_kv_page, kv_page_count, batch_row_capacity, kv_pages_per_recurrent_state, max_kv_pages_per_sequence, served_context_tokens }`; a reservation is a sequence slot, its KV pages and its recurrent-state pages (`SequenceReservation`), taken lowest first, KV pages before state pages; the queue bound counts pages and batch rows; `PageLongRequestDoesNotFit` before the engine starts. The backend receives `SequencePagesSource::{Assigned, Resident}`.
  - CUDA: one contiguous KV page pool; each attention layer's key and value units sit at fixed offsets inside every page; recurrent state is cut into fragments (one convolution state per DeltaNet layer, one per delta-rule head) packed first-fit at 256-byte alignment into `kv_pages_per_recurrent_state` pages (`CudaRecurrentStateFragmentMap::packed`); each sequence slot has a row of fragment addresses in the workspace, uploaded at assignment, which the convolution and delta-rule kernels read; snapshots are whole-page copies. The batch-row bisection is gone (256 rows, vLLM's default).
  - Plans (RTX 5090): Qwen3.5-0.8B 35,717 pages, 27 per recurrent state; Qwen3.6-35B-A3B 5,243 pages, 51 per recurrent state, served context 262,144 (about 95 concurrent 128 + 128 requests, was 26 state slots); Clef 6,508 pages; Decision-2.0-Kai 3,875 pages.
  - Each CUDA sequence slot holds its device tables and the pages it was last assigned (`CudaSequenceSlot { tables, pages }`), not a map beside it; `qwen3_6_35b_a3b_cuda_plan_reserves_95_concurrent_256_token_sequences` reserves on the real plan; the CUDA plan tests share `rtx5090_planned_cuda_backend`.
  - Blind naming rounds 53–60 (82 names, then each rename again until two rounds agreed): renames include `LayerKeyOrValueSliceOfEveryKvPage` (a layer's key or value slice of every page; "unit" and "cell slice" were misread), `pool_starting_at_slice_of_page_zero`, `elements_per_kv_page` (was a "stride" read as within a page), `ordinal_among_recurrent_state_pages`, `BudgetCannotHoldOnePageRequestWithRecurrentState`, `CudaSequenceSlotTables`, `CudaSequenceSlotPages::{NotAssigned, Assigned}`, `set_slot_pages_to_new_assignments_of_successful_step` ("full page" is a KV-cache term, "replace" read as clearing untouched slots), `little_endian_recurrent_state_fragment_addresses`, `convolve_sequence_channel`, `checked_byte_count_of_elements`, `RecurrentStatePageNeverWritten`; leftover "state slot" names in the architecture trait (`checked_recurrent_state_bytes_per_sequence`) and a test were renamed. Kept, with reasons: KV "cell", the `Reference*` and `tiny_*` prefixes, `ensure_*` validators, `Unplaced*`, `SequencePagesSource::Resident` (pre-existing "resident" convention of `RecurrentStateSource`).
  - API: `/v1` capacity and occupancy fields renamed (`state_slot_count` → `batch_row_capacity`, `unreserved_state_slots` → `unreserved_sequence_slots`, new `served_context_tokens`, `kv_pages_per_recurrent_state`); v1 is unreleased, so no new version.
  - Gated: gate 103 failed only its coverage checks (impossible-overflow `?` paths, two untested page validations, a prefix-cache branch the new plan numbers no longer reach); fixed in `e5bf36e`, gate 104 passed and was pushed.
- C.1 done: numerics of the 27B as vLLM 0.34.0 (the pinned image) runs it on sm_120, read from its sources, sm_120 SASS (host cuobjdump 13.2 on `_C_stable_libtorch.abi3.so`) and FlashInfer 0.7.3 sources; the key claims were re-checked against the dumps:
  - Scheme per layer: first matching config group wins (`compressed_tensors/utils.py:127-129`), so layers 56-63 MLPs are FP8 W8A8 and layers 0-55 MLPs NVFP4 W4A4; W8A8 is chosen on sm_120 (minimum capability 89, `compressed_tensors_w8a8_fp8.py:83-85`), W4A4 through FlashInfer CUTLASS (`nvfp4/flashinfer.py:204-209`).
  - FP8 activations, per token (`dynamic_per_token_scaled_fp8_quant_kernel_strided<BFloat16, e4m3>` SASS): absmax of the BF16 row widened to F32; scale = max(absmax / 448 (IEEE division), 1/(448*512) = 4.3596542e-06); each element = cvt.rn.satfinite.e4m3(x / scale) (IEEE division).
  - FP8 matmul: CUTLASS `SM120_16x8x32_TN<e4m3, e4m3, float>`, K tiles of 128, no stream-K; epilogue D = bf16_RNE(scale_token * (scale_channel * acc_f32)); weight scales BF16 widened to F32, not transposed or combined across fused shards.
  - FP8 KV: keys and values written as cvt.rn.satfinite.e4m3(k / k_scale) (IEEE division, `reshape_and_cache_flash_kernel` SASS); k_scale and v_scale BF16 widened to F32, no other transform; queries stay BF16 on sm_120; decode (FlashInfer XQA) folds k_scale into the logit scale and v_scale into the F32 output scale; prefill (FlashInfer FA2) folds k_scale into sm_scale and multiplies the BF16 output by v_scale.
  - Recurrent state: vLLM keeps the convolution state in the model dtype (BF16) and the delta-rule state in F32 (`mamba_ssm_dtype`); the checkpoint declares only the latter, and mist keeps both in F32.
  - NVFP4 W4A4: input_global_scale used as stored by the quantizers; block scale = e4m3_rn_satfinite(igs * absmax16 * (1/6)); element scale = 1/(block_scale * (1/igs)); alpha = (1/igs)(1/wgs); GEMM D = bf16_RNE(alpha * acc) with block scales inside the MMA.
- C.2–C.5 done: Qwen3.8-27B served end to end (`RedHatAI/Qwen3.8-27B-NVFP4@5dd2bd1f`, served id `qwen3.8-27b`).
  - FP8 W8A8 projections on CUDA cores (replaced in D): `quantize_fp8_e4m3_token_rows` (scale = max(absmax / 448, 1/(448·512)), codes = cvt.rn.satfinite.e4m3(x / scale)) is bit-identical to its host emulation `mist_fp8_e4m3_token_quantization`, whose constants the kernel build defines as f32 bit patterns; `fp8_e4m3_linear_rows` (exact products, the canonical F32 order, bf16_rn(token_scale · (channel_scale · sum))) stays within its rounding bound; projections reading the same rows quantize them once (`projection_input_quantized_as_required`).
  - FP8 KV cache with each layer's static `k_scale` / `v_scale`: `write_fp8_e4m3_kv_cells` stores cvt.rn.satfinite.e4m3(x / scale); `attend_heads_over_fp8_e4m3_kv_cells` folds the key scale into the score scale and applies the value scale to the weighted average before the BF16 rounding; for power-of-two scales it is bit-identical to BF16 attention over the dequantized cells. The layout rejects an F8_E4M3 cache without scale tensors and scale tensors beside a BF16 cache.
  - Layout: `ProjectionFormat::Fp8E4m3PerOutputChannel`, MLP formats per layer (`Qwen3_5MlpProjectionFormats::ChangingAtLayer`, NVFP4 layers 0–55, FP8 56–63), `Nvfp4WeightGlobalScaleForm` (the 27B stores BF16 scalars), vision tensors and `input_global_scale` explicitly ignored (1,451 of 1,952 tensors consumed).
  - Chat: Qwen3.8 reasoning effort {low, medium, xhigh} as the published template renders it (`QwenChatDialect` in the leaf crate `mist_chat_dialect_qwen`, rendered by `QwenChatPromptRenderer` in `mist_chat_prompt_qwen`); OpenAI `reasoning_effort` is required with thinking on for Qwen3.8, rejected with thinking off, rejected for Qwen3.5.
  - The reference transformer rejects FP8 activation quantization (`Fp8E4m3ActivationQuantizationUnsupported`): emulating W8A8 needs f64 → f32 narrowing it does not do; the CUDA FP8 paths are tested against host emulation and the alone-vs-batched identity of a tiny FP8 model (`tiny_fp8_qwen3_5_architecture`).
  - Plan on the RTX 5090: 2,948 KV pages, 75 per recurrent state, served context 183,872 tokens. About 55 tok/s single-request decode before D.
  - Blind naming rounds 61–63: renames include `QwenChatPromptRenderer` / `mist_chat_prompt_qwen` (it renders both dialects), `ProjectionInput::Bf16RowsAndTheirFp8E4m3TokenRows`, `projection_input_quantized_as_required`, `requires_fp8_e4m3_input`, `minimum_allowed_scale` and `LARGEST_DEQUANTIZED_MAGNITUDE_AT_MINIMUM_ALLOWED_SCALE` ("scale floor" read as rounding down), `*_F32_BITS` macros ("BITS" read as a width), `CudaKvCacheScaleRegions::{UnscaledBf16, StaticallyScaledFp8E4m3}`, the KV policy functions `encoded_key`, `attention_score_scale`, `scaled_by_value_scale` (the KV decode became the shared `widened` of `widening.cuh`, with `__nv_fp8_e4m3` cells, instead of a second decoder), the kernels `attend_heads_over_{bf16,fp8_e4m3}_kv_cells` and `write_{bf16,fp8_e4m3}_kv_cells` (the unmarked names read as generic), `CudaFp8E4m3WeightRows` / `CudaNvfp4WeightRows`, `Nvfp4WeightGlobalScaleForm` (NVFP4 also has an input global scale), `GlobalScaleTensorValueCountNotOne`, `ReasoningEffortForDialectWithoutEfforts`, `scalar_region_converted_to_f32`, `downloaded_kernel_quantized_rows` beside `emulated_quantized_rows`. Kept, with reasons: `Qwen3_8` (the project maps a version's dot to an underscore, `Qwen3_5`, `Qwen3_6_35b_a3b`; the specs name the family Qwen3.8), `*ProjectionWeights` in `mist_decoder_layout` (that crate describes checkpoints; the sibling `Nvfp4ProjectionWeights` predates it), `ensure_*` validators, "key slice" (the attention kernel's existing term), "token rows" (rows of activations per token, as `TokenScales`).
  - Also fixed on the way: a dev-dependency package cycle (model variants depended on the prompt renderer, whose crate's tests reach the variants), shared memory declared inside a header template (clang-tidy `bugprone-dynamic-static-initializers`; each entry point now declares `AttendHeadsSharedMemory`), and `test.models.cuda` / `coverage.cuda` ignoring `CARGO_TARGET_DIR`.
  - Gated 105 (coverage gaps in new Qwen3.8 code), fixed and gated 106, pushed as `ac92979`.
- D (BF16 and FP8 projections on tensor cores) done and merged with this commit:
  - `mist_mma_reference` (a test crate): the RTX Blackwell tensor-core arithmetic, from MMA-Sim (Microsoft Research, arXiv 2511.10909, commit `b953d74`, MIT). One instruction is a truncated fused dot-product-add of all its products and the incoming accumulator: aligned to the largest term exponent, 25 fraction bits (BF16 m16n8k16, FP8 m16n8k32) or 35 (NVFP4 m16n8k64, scaled 16-element block products as terms), dropped bits truncated toward zero, zero terms at exponent -133 (-139 block scaled), rounded toward zero to F32. Each rule has a hand-derived test.
  - The RTX 5090 matches the model bit for bit: every projection kernel equals the emulation on seeded and random finite BF16 bit patterns spanning about 178 binades with subnormals and zeros, and on FP8 codes.
  - Canonical segmented chains: the K groups of every output split into `MMA_CHAIN_SEGMENT_COUNT` = 8 contiguous segments (ceil of groups / 8 per segment), each chained from zero; segment sums add in F32 in segment order. The split depends only on K, so results are bit-identical for any row count and tile; it gives decode eight independent chains per output.
  - Three tile kinds per projection family (linear, split output, BF16 logits, FP8 W8A8 linear), chosen by row count: short (≤ 8 rows; one warp per segment, every segment's weights staged block-wide with coalesced 16-byte cp.async, inputs loaded into registers), tall (≤ 64 rows; one warp per segment, eight 8-row fragments, register-pipelined loads), row grid (> 64 rows; 64-row tiles with inputs and weights staged in shared memory). The CUDA-core rows kernels are gone for these projections. Tile constants come from sweeps on this host (0.8B and 27B, c = 1 / 8 / 32 / 64), recorded below.
  - FP8 W8A8 (27B attention, linear attention and MLPs 56–63) runs on `SM120_16x8x32_TN<e4m3, e4m3, float>` with the token × channel scale epilogue of vLLM; the CUDA-core FP8 kernel is gone.
  - CUTLASS v4.8.1 (`2c85f497`, BSD-3, vetted) is a shallow submodule at `vendor/cutlass` for its `mma.sync` atoms only, included `-isystem`; CI checks it out.
  - Output tok/s at c = 1 / 8 / 32 / 64 under the 540 W cap, main `f0c89f5` → this commit: Qwen3.5-0.8B 594 / 3,516 / 7,182 / 7,687 → 595 / 3,926 / 7,216 / 8,987; Qwen3.6-35B-A3B 212 / 902 / 1,536 / 1,697 → 215 / 947 / 1,600 / 1,856; Qwen3.8-27B 49 / 173 / ~196 / ~185 → 52 / 262 / 369 / 360.
  - Sweeps (0.8B c=1 / c=8 unless noted): short tile without segments 2 warps × 256-byte chunks 527 / 3,572, 1 warp × 512-byte chunks 575 / 3,552 (deeper staging was slower); segments 2 / 4 / 8 / 16 with register loads 499 / 572 / 595 / 582; prefetch depth 2 / 4 / 6 / 8 / 16 at 8 segments 565 / 600 / 594 / 595 / 571; one tall tile for every row count with 1 / 2 / 4 / 8 fragments 600 / 594 / 555 / 502 at c=1 but 6,164 / 6,207 / 6,918 / 7,233 at c=32, hence separate short and tall tiles; register-loaded short tiles lose 30% on long rows (35B linear-attention input projection 44.6 µs against 33.6 µs: each warp load touches 8 rows × 32 bytes), hence the staged short tile.
  - Blind naming rounds 64–65 (three reviewers, then a confirming round): tiles named by row regime (short, tall, row grid) with `mma` in kernel names (`linear_mma_short_tiles`), weight operands by output column, lane positions by quad, "k group" for the K extent of one instruction (PTX `groupID` is the quad), k-half operand words, in-bounds counts, segment helpers by direction (`move_segment_into_running_sum`, `stage_segment_sums`, `sum_staged_segments_and_store`); the reference states minimum normal exponents, ulp and IEEE exponents, fused-sum fraction widths, zero-term alignment exponents, unscaled block values, and names the non-finite value in each error. Kept, with reasons: `ensure_*` validators, `Linear*` for BF16 (project convention), `WeightRows` (as `WeightCodeRows` and `PackedWeightRows`), "input" and "weight" for the two operands of the reference.
  - Known duplication to remove with the W4A16 path: `mist_nvfp4_reference` restates the NVFP4 elements per byte and per block of `mist_nvfp4_row_bytes` for its W4A16 decompression twin.
- D (dense NVFP4 W4A4 on block-scaled tensor cores) done and merged with the commit after `420901c`:
  - `mist_nvfp4_token_quantization` (E2M1 nearest-even saturating encoder per CUDA 13.2 `cuda_fp4.hpp`, NaN to +6; the input global scale with its correctly rounded reciprocal; token rows quantized as vLLM's `scaled_fp4_quant`: block scale = e4m3_rn_satfinite((absmax × RN(1/6)) × igs), element scale = 1 / (block scale × (1 / igs)), with correctly rounded reciprocals where vLLM's sm_120 SASS uses `MUFU.RCP`, which is approximate and not specified bit for bit) and the `quantize_nvfp4_token_rows` kernel, bit-exact with it.
  - `nvfp4_linear_mma_{short,tall}_tiles` on `SM120_16x8x64_TN_VS<e2m1, e2m1, float, ue4m3, 16>` over the canonical eight chain segments, equal to the block-scaled MMA-Sim model bit for bit on the device. Operands at their true byte positions (lane words at 4t and 16 + 4t of each 32-byte k group) so block scales stay with their blocks; the weight scale factor of a lane is output column quad + 8 × (lane % 2) (CUTLASS `mma_traits_sm120.hpp`); staged scale rows are copied as 4-byte words (16-byte copies were misaligned at segment boundaries, CUDA 716, found with compute-sanitizer). Accumulator scale (1/igs)(1/wgs) applied before rounding to BF16. K must be whole 64-column k groups (every catalogued model is).
  - The schema consumes the dense `input_global_scale` tensors; the layout decides each shared input's quantization once per group (q/k/v, gate/up, the four delta-net inputs) with one input global scale region; a group mixing FP8 and NVFP4 is rejected; loading rejects differing group scales and a scale or reciprocal that is not positive and finite. The reference transformer rejects NVFP4 activation quantization as it does FP8.
  - Output tok/s at c = 1 / 8 / 32 / 64 under the 540 W cap, `420901c` → W4A4: Qwen3.6-35B-A3B 215 / 947 / 1,600 / 1,856 → 217 / 970 / 1,635 / 1,917; Qwen3.8-27B 52 / 262 / 369 / 360 → 58 / 333 / 459 / 483. Slowest-1% per-request decode at c = 64: 35B 26.4 tok/s, 27B 6.1 tok/s.
  - Blind naming rounds 66–68: "input global scale" (not "input scales", read as the activation block scales), accumulator scale (not output scale, read as an output quantization scale), `SharedInputFormatsDiffer` ("shared projection" read as the MoE shared expert), `Nvfp4InputGlobalScaleOrReciprocalNotPositiveFinite` (states the check), `shared_input_quantization(projections_sharing_the_input)`, `nvfp4_bytes_before_upper_k_half` (read as a nibble offset), `block_scales_of_scale_factor_output_column`, `ProjectionInput` variants mirroring `ProjectionInputQuantization`, `warp_per_chain_segment_projection`. Kept, with reasons: Linear and short/tall tile names (rounds 64–65), pieces, segment and chunk (defined terms), the `*ActivationQuantizationUnsupported` pair.
  - NVFP4 W4A4 experts (the commit after `ce4bb44`): each token's normalized row is quantized once with the layer's gate/up input global scale (all routed experts and the shared expert must declare one value), and `nvfp4_expert_linear_mma_tiles_gathering_token_rows` reads those rows through `grouped_row_token_indices`, so the BF16 gather of expert inputs is gone; `quantize_nvfp4_grouped_rows` quantizes the SwiGLU rows tile by tile with each expert's own down input global scale, and `nvfp4_expert_linear_mma_tiles` projects them. Accumulator scales are (1/igs)(1/wgs) per expert and per gate/up half, from each projection's own scales. Both kernels and the grouped quantization equal the block-scaled MMA-Sim model bit for bit. The checkpoint schema consumes every expert input global scale (35B 123,973 validated tensors). The W4A16 expert kernels, `Nvfp4DecompressedRowsCase` and the reference transformer's NVFP4 decompression are gone; `mist_nvfp4_reference` keeps only seeded weights and E2M1 decoding, on the shared constants.
  - vLLM differs here by design: its FLASHINFER_CUTLASS MoE backend (selected on this host) reduces the per-expert activation scales to one per layer, max of 1/igs over experts (`flashinfer_fp4_moe.py:495-503`, `quant_utils.py:77-96`), and reuses the gate weight global scale for up (`compressed_tensors_moe_w4a4_nvfp4.py:232-240`); mist follows the checkpoint.
  - Output tok/s at c = 1 / 8 / 32 / 64, Qwen3.6-35B-A3B, W4A16 experts → W4A4 experts: 217 / 970 / 1,635 / 1,917 → 218 / 952 / 1,550 / 1,843 (2-5% slower at c ≥ 8). Likely cause, to profile next: the expert MMA tile is the 16-column short tile with eight chain segments, so the down projection (K = 512, 8 k groups) gives each warp one MMA plus a cross-warp reduction, and gate/up (K = 2,048) four. Levers: more output columns per block for expert tiles, and a segment count that depends on K alone (results stay batch-invariant).
  - Expert tiles made column-parallel: each warp owns 16 output columns of one expert tile and runs every chain segment itself (the same segmented numerics, bit for bit), prefetching k groups into registers in batches of 4; 8 warps per block side by side, no shared staging. Profile before (c = 16): the down projection (K = 512, one k group per segment warp) took 444 ms and gate/up 371 ms of 2,278 ms kernel time. A first version without register prefetch was slower (202 / 798 / 1,379 / 1,761). Sweeps (c = 1 / 8 / 32 / 64): warps per block 2 / 4 / 8 / 16 gave c = 64 2,084 / 2,064 / 2,182 / 2,176; batch 2 / 4 / 8 at 8 warps gave 2,121 / 2,182 / 2,168. Result 224 / 992 / 1,770 / 2,182 tok/s, above the W4A16 experts at every concurrency (+3% / +2% / +8% / +14%).
  - Blind naming rounds 69-70: "grouped rows" for the expert-ordered rows (not "expert rows", read as weight rows), `Nvfp4QuantizedRows` (grouped rows are not token rows), `nvfp4_element_quantization_factor`, `thread_per_nvfp4_block_of_expert_tile`, `reserve_nvfp4_input_row_bytes` ("widen" read as type widening), `nvfp4_shared_input_global_scale`, `projections_by_shared_input`, `...NotWholeColumnTiles`, `KernelAndEmulatedOutputs`. Kept, with reasons: `*LinearRows` launch types, `routing`, `staging`, `tile` (one block's `ProjectionTile`), `_bytes` for data (counts are `_byte_count`).
  - Expert tiles done (above). Attention and DeltaNet prefill on tensor cores remain, to do only if the c = 32 / 64 profiles show them material.
- F done (`7348a8a`): `mist_bench` replaces the Python client.
  - Closed loop per concurrency level, seeded distinct token-id prompts, one unmeasured warm-up per loop.
  - mist's `/v1/generate`, or OpenAI completions with `ignore_eos` (vLLM and llama-server).
  - Every response must generate exactly the requested tokens.
  - One JSON line per loop.
  - Tested against an in-process fixture engine. Its `main` is tested by running the binary against an address where nothing listens.
- G, closing sweeps:
  - Goal 4 (`62c1cbe`): the weight-upload encoder decoded each NVFP4 input global scale and took its reciprocal once for the shared-input group check and again for every accumulator scale. It now keeps a per-load table from the input-global-scale tensor name to its scale. The layout emits the expert input global scales before the expert weights.
  - Goal 8: the benchmark detached every HTTP connection and the fixture engine detached its server, both dropping their results. Each connection is now joined with its request (`HttpConnectionFailedAfterHandshake`). The fixture engine owns its serving task and is shut down and joined with every result checked (`shut_down_and_count_served_requests`).
  - A server reply that is not JSON now fails as `ResponseBodyNotJson` with the body, and an error status keeps its status whatever its body. The errors carry the response bodies; each such path has a test.
  - Blind naming rounds 71–72 (`mist_bench`, the scale table, `SyntheticValueSource`). Renames include:
    - `measured_requests_per_unit_of_concurrency`: "rounds" read as lockstep waves.
    - `token_id_exclusive_upper_bound`, `requested_output_token_count`, `measured_request_count` and `measured_duration`: whether the warm-up counts.
    - `run_writing_reports_to`, `run_client`, `ClosedLoopReport`, `of_unsorted_latencies`, `check_response` (it returns nothing) and `ensure_generated_token_count_matches_requested`.
    - `TcpConnectionNotEstablished`: "unreachable" names one errno, and the tested case is a refused connection.
    - `MistResponseWithoutGeneratedTokensArray` and `OpenAiResponseWithoutCompletionTokensCount`: these cover a missing field and a field of the wrong type.
    - The report keys `*_per_request`, `measured_*` and `per_request_output_tokens_per_s_{p50,p1}`: "request rate" read as requests per second, "p01" as the 0.1th percentile, and `_s` as seconds.
    - The subcommand `openai-completions`, which now carries `--model` (the mist API takes none).
    - `UnwritableOutput` and `spawn_engine`.
    - `next_uniform_f32_from_minus_one_inclusive_to_one_exclusive`.
    - `Nvfp4InputGlobalScaleNotEncodedBeforeItsAccumulatorScale`, which also covers a scale that is never emitted, and `input_global_scale_by_its_tensor_name`.
  - `group_expert_assignments` was O(experts × assignments): for each of the 257 experts, a warp rescanned every assignment twice with dependent loads. At c = 64 it took 1.64 ms per step on the 35B.
    - It is now a counting sort in one block. Rows are counted with shared-memory atomic additions (order-independent). The existing scan follows.
    - Then a stable placement runs in passes of one assignment per thread. Each assignment's row is its expert's next row, plus its rank among the lanes of its warp holding the same expert (`__match_any_sync`), plus those expert's lanes in earlier warps of the pass (a per-warp table of 32 × 1,024 bytes). The placement is the same as before, byte for byte.
    - An expert id not below the expert count now traps. The old scan dropped it silently.
    - 80 generations of the 35B at 40 concurrent requests are byte-identical to the table binary.
    - Output tok/s: 224 / 986 / 1,759 / 2,195 → 227 / 1,012 / 1,848 / 2,321 at c = 1 / 8 / 32 / 64.
    - Tests:
      - `group_expert_assignments_over_several_passes_keep_token_order`: 300 tokens × 9 of 257 experts, as the 35B routes them.
      - `group_expert_assignments_trap_on_an_expert_not_below_the_expert_count`.
    - Blind naming round 73: `SameExpertLanes { lane_mask, rank_among_lanes, leads }`, because "rank" collided with the routing rank and "peers" read as other experts. Also `pass_warp_expert_row_counts`, `pass_first_assignment`, `holds_assignment`, `warp_expert_row_count` and `block_warps`.
  - Tall tiles of 32 rows (`MMA_TALL_TILE_ROW_FRAGMENTS` 8 → 4), launched over ⌈rows / 32⌉ row blocks for calls of up to `MMA_TALL_TILES_MAX_CALL_ROWS` = 64 rows (until now one 64-row block). Numerics are unchanged; 80 generations of each of the 0.8B, 35B and 27B are byte-identical.
    - The emulation tests of BF16, logit and FP8 rows add 40 rows, two tall row blocks.
    - Sweeps (`logs/sweep-tall-rows.log`), output tok/s at c = 8 / 16 / 32 / 64:
      - 64-row tall, crossover 64: 0.8B 3,919 / 5,234 / 7,378 / 9,071; 35B 1,012 / 1,341 / 1,846 / 2,316.
      - 32-row tall, crossover 32: 0.8B 3,918 / 6,026 / 8,000 / 8,682; 35B 1,016 / 1,435 / 1,899 / 2,363.
      - 32-row tall, crossover 64: 0.8B 3,918 / 6,023 / 7,995 / 9,196; 35B 1,016 / 1,436 / 1,901 / 2,316.
      - 16-row tall, crossover 32: 0.8B 3,955 / 6,134 / 7,495 / 8,670; 35B 1,014 / 1,413 / 1,856 / 2,339.
    - The 27B gained most: 58 / 334 / 324 / 459 / 483 → 58 / 354 / 502 / 641 / 624 at c = 1 / 8 / 16 / 32 / 64.
    - Blind naming round 74: `MMA_TALL_TILES_MAX_CALL_ROWS` (the first name differed from `mma_tall_tile_rows` only by a plural "s").
  - Logit and split-output projections use tall tiles only for calls that one 32-row tall block covers. Linear and FP8 projections keep tall tiles up to 64 rows.
    - The c = 64 profile of the previous change: two tall blocks stream the weights twice. Per step, the LM head went 0.63 → 0.65 ms (0.8B) and 1.57 → 1.71 ms (35B), and the 35B's 50 MB split-output projection 1.90 → 2.18 ms. The 0.8B's small linear projections gained (1.24 → 1.11 ms).
    - The family declares it as `ProjectionKernels::MmaTiles::tall_tiles_call_rows: MmaTallTilesCallRows::{UpToTallTileRows, UpToMaxCallRows}`. A one-byte enum, because a `c_uint` pushed `ChunkedLogitProjection` past clippy's large-variant bound.
    - Output tok/s at c = 64: 0.8B 9,233 → 10,137, 35B 2,318 → 2,410, 27B 628 → 641; c = 1–32 unchanged. 80 generations of each model are byte-identical.
    - Blind naming round 75: `MmaTallTilesCallRows` ("reach" read as tile shape, "several" as unbounded).
  - Row-grid tiles of 64 rows × 64 output columns, as 2 × 4 warps with two stage buffers. Until now they were 64 × 32 tiles, 2 × 2 warps with three buffers.
    - Static shared memory (48 KB) bounds the choice: 4 column warps fit only with two buffers.
    - Sweeps (`logs/sweep-row-grid.log`), output tok/s at c = 16 / 32 / 64:

      | Shape | 0.8B | 35B |
      |---|---|---|
      | 2 × 2 warps, 3 buffers (before) | 6,022 / 8,076 / 10,137 | 1,437 / 1,902 / 2,410 |
      | 2 × 2 warps, 2 buffers | 6,067 / 8,145 / 10,240 | 1,438 / 1,906 / 2,456 |
      | 2 × 4 warps, 2 buffers | 6,142 / 8,213 / 10,704 | 1,451 / 1,926 / 2,516 |
      | 1 × 4 warps of 8 row fragments | 6,130 / 8,198 / 10,599 | 1,448 / 1,916 / 2,509 |
      | 1 × 8 warps of 32 rows | 6,098 / 8,189 / 10,415 | 1,445 / 1,916 / 2,490 |

    - 27B: 58 / 354 / 500 / 642 / 641 → 58 / 359 / 510 / 652 / 655 at c = 1 / 8 / 16 / 32 / 64.
    - 80 generations of each model are byte-identical.
  - The causal convolution is computed in chunks of 64 tokens per thread block (`CONVOLUTION_TOKEN_CHUNK_TOKENS`). Until now each thread walked all of its channel's tokens serially: one sequence launched 6 blocks on the 0.8B, and a 2,048-token prefill spent 26 ms there.
    - Every sequence of a launch gets `max_token_chunks_per_sequence` = ⌈(tokens − sequences + 1) / 64⌉ chunks. Chunks past a sequence's end exit at once. Decode rounds keep one chunk per sequence, exactly the old shape.
    - Only a sequence's first chunk reads the carried state and rewrites it, in the same thread per channel, so a kernel whose history (kernel_size − 1) is longer than a chunk is rejected (`CausalConvolveChannelsHistoryLongerThanTokenChunk`).
    - Prefill p50: 0.8B 131 → 108 ms, 35B 352 → 311 ms.
    - Chunk sweep: 32 / 64 / 128 tokens give 107.5 / 108.0 / 109.3 ms on the 0.8B and the same within 0.6% on the 35B. The standard workload is equal within noise for 32 and 64; 64 launches fewer empty blocks in mixed rounds.
    - 80 generations of each model are byte-identical.
    - New tests: outputs across several chunks match the reference; a multi-chunk sequence split across launches is byte-identical; a history longer than a chunk is rejected.
    - Blind naming round 76: `MaxTokenChunksPerSequence` (it is a bound, and short sequences leave chunks empty) and `…HistoryLongerThanTokenChunk` ("past" read as "previous chunk").
  - NVFP4 expert tiles hold up to 32 rows: 4 MMA row fragments (`NVFP4_EXPERT_TILE_ROW_FRAGMENTS`). The grouping kernel cuts tiles at `nvfp4_expert_tile_rows`. Until now tiles were one 8-row fragment, so a 2,048-token prefill (about 64 tokens per expert) re-read each expert's weights 8 times per projection.
    - Empty fragments are skipped. The fragment count is now a runtime bound, which slows the one-fragment shape by 8% at c = 8, so the gain needs the taller tile.
    - 35B, by fragments 1 / 2 / 4 (`logs/sweep-expert-tile-rows.log`):
      - prefill p50 313 / 301 / 291 ms;
      - c = 8 prefill run 8.39 / 7.93 / 7.62 s;
      - standard output tok/s 226 / 940 / 1,790 / 2,384, then 226 / 1,036 / 1,943 / 2,564, then 223 / 1,022 / 1,921 / 2,558 at c = 1 / 8 / 32 / 64.
    - Against the old kernel (227 / 1,021 / 1,927 / 2,515): prefill −6.4% (c = 8 run −9%), c = 1 decode −1.8%, c = 64 +1.7%. The skewed-assignment test now puts 40 rows on one expert, two tiles.
    - Generations are byte-identical.
    - Blind naming round 77: no renames.
  - NVFP4 projections of more than 64 rows run on row-grid tiles (`nvfp4_linear_mma_row_grid_tiles`): 64 × 64 output blocks of 2 × 4 warps, with packed codes and block scales of inputs and weights staged per 4-k-group chunk in shared memory.
    - Until now NVFP4 had no row-grid kernel, so a 2,048-token prefill ran its MLPs as 64 tall row blocks re-reading their inputs (about 11 GB per projection through L2). The 27B's prefill spent 517 of about 1,026 ms there (`logs/prof-prefill-qwen3.8-27b.txt`).
    - The tiles equal the block-scaled emulation bit for bit; the emulation test adds 40 rows (two tall blocks), and its 75 rows now take the row-grid path.
    - Generations of the 27B and 35B are byte-identical.
    - 27B prefill p50 1.29 → 0.92 s; c = 8 prefill run 34.6 → 22.9 s.
    - 27B standard output tok/s 58 / 359 / 652 / 655 → 59 / 382 / 742 / 744 at c = 1 / 8 / 32 / 64. That is 0.94 / 0.81 / 1.00 / 0.97 of vLLM.
    - 35B prefill −1.5%, standard unchanged.
    - The row-grid launch shape became `PlannedKernelLaunch::of_row_grid_tiles`, shared by BF16, FP8 and NVFP4.
    - Blind naming round 78: `ChunkRowPackedBytes` and `chunk_row_block_scale_bytes` (per staged row, not per chunk), and the same in the short tile.
  - `gated_delta_rule_heads` stages its block's 32 state columns in shared memory with 16-byte loads and writes them back the same way. The columns are contiguous in the column-major state.
    - Each thread reads and writes exactly the rows it did before, so the arithmetic is unchanged.
    - The staged column stride is padded by 32 banks ÷ 4 columns per warp = 8 floats, which puts a warp's reads on distinct banks.
    - The host rejects a key dimension above the staged maximum of 128, the catalogue's largest (`GatedDeltaRuleHeadsKeyDimensionAboveStagedStateMax`), or one that is not whole vectors (`GatedDeltaRuleHeadsKeyDimensionNotWholeVectors`).
    - Output tok/s: 0.8B 593 / 3,982 / 8,203 / 10,672 → 588 / 3,908 / 8,356 / 11,261; 35B 222 / 1,023 / 1,936 / 2,578 → 222 / 1,021 / 1,969 / 2,683; 27B 59 / 382 / 742 / 744 → 59 / 378 / 757 / 757. That is +3–6% at c = 32–64, −1–2% at c = 1–8.
    - Generations of all three models are byte-identical.
    - Blind naming round 79: `write_back_block_state` ("unstage" read as discarding), `BlockStateStaging` (it carries the block's pointer; a layout would not), `…KeyDimensionAboveStagedStateMax` ("past state" read as the previous step's state), `floats_per_vector` in the error (it counts floats, not bytes), `columns_per_warp_at_staged_state_max_key_dimension`.
  - `gated_delta_rule_heads` loads the following token's key element, query element, gate and value while it applies the current token (`ThreadTokenInputs`, `load_thread_token_inputs`). Until now a token's key and query loads and its value and gate loads were two serialized global-memory latencies per token: about 0.64 µs per token in a 2,048-token prefill (`logs/prof-prefill-attn-tiles-08b.txt`).
    - Its launch bound is now the kernel's real maximum block, 32 columns × ⌈128 / 16⌉ parts = 256 threads, instead of 1,024. The 1,024 bound capped registers at 64 and spilled 40 B of stack even before the prefetch (80 B with it); now 127 registers, no stack. Under the old bound the same prefetch spilled 80 B and lost 3.4% at c = 64 on the 0.8B, which points at the spill as the cause of the earlier attempt's decode loss (section 10).
    - Its token key and query buffers hold the staged maximum of 128 rows instead of 1,024: shared memory per block 34,816 → 20,480 B.
    - Each thread loads at most one key and one query element, so the host rejects a block with fewer threads than the key dimension (`GatedDeltaRuleHeadsBlockThreadsFewerThanKeyDimension`). Every catalogued model and test fixture has at least as many. A segment of zero tokens traps.
    - Prefill (2,048 + 16 tokens): 0.8B p50 109.8 → 99.0 ms, c = 8 run 2.27 → 2.13 s; 35B p50 287.6 → 270.3 ms, c = 8 run 7.27 → 7.02 s.
    - Output tok/s at c = 1 / 8 / 32 / 64: 0.8B 588 / 3,919 / 8,396 / 11,397 → 593 / 3,991 / 8,605 / 11,705; 35B 222 / 1,021 / 1,970 / 2,677 → 223 / 1,028 / 1,999 / 2,749 (`logs/delta-prefetch.txt`).
    - Generations of all three models are byte-identical.
    - Blind naming rounds 80–82: `ThreadTokenInputs` (a thread's elements, not the token's vectors), `load_thread_token_inputs` (it loads; `…_of` read as an accessor), `following_token_inputs` / `current_token_inputs` ("next token" read as the predicted token), `thread_row_is_within_key_dimension` (a predicate, not an index), `launch_bounds_max_threads_per_block` (not the device limit), `…BlockThreadsFewerThanKeyDimension` ("key rows" read as tokens).
  - `attend_heads` runs one block per query head and query tile: up to 4 consecutive tokens of one segment (`AttentionQueryTile`, `AttendHeads::query_tiles_of_segment`). Keys and values loaded once serve every token of the tile. Until now each (token, head) block re-read all of its keys and values through L2, about 16 GB per layer for a 2,048-token prefill.
    - Every token keeps its own arithmetic. Key tiles stay aligned to absolute positions, and the per-lane products, butterfly trees, key slices and online-softmax updates are the same. The 4 key slices hold one tile query each in the reductions. The new test checks that 4 tokens in one tile and the same tokens in 4 one-token tiles are bit-identical.
    - Each step's round metadata carries the tile table, uploaded with the other per-round arrays, and the forward pass counts it (`ForwardPassCountExpression::AttentionQueryTiles`). The grid has one block per tile.
    - The kernel traps on an empty tile, a tile larger than the key-slice count, a tile past the step's tokens, or tile tokens with different page tables.
    - The launch now always runs 4 key slices, so the host rejects a head dimension whose 4 slices pass the 1,024-thread block (`AttendHeadsKeySliceThreadsPastBlockLimit`). That means head dimensions up to 256, the catalogue's largest. Before, larger head dimensions ran fewer slices.
    - Scores load each key element once for every tile query. Values are accumulated 4 keys at a time from 16-byte loads of their weights and cell indices.
    - The tile body is a template on the tile's maximum query count, instantiated for 1 and for 4. One-token tiles (decode) run the 1-instance.
      - A single 4-slot body made decode attention 11.3 → 20.1 µs per launch (c = 1 decode −3%). The templated form is at 13.5 µs; the rest is the tile-table read in front of the position loads.
    - Prefill (2,048 + 16 tokens), against `9458d29`: 0.8B p50 99.0 → 90.1 ms, c = 8 run 2.13 → 1.85 s; 35B p50 270.3 → 237.0 ms, c = 8 run 7.02 → 5.85 s.
    - Output tok/s at c = 1 / 8 / 32 / 64: 0.8B 593 / 3,991 / 8,605 / 11,705 → 586 / 3,947 / 8,629 / 11,768; 35B 223 / 1,028 / 1,999 / 2,749 → 222 / 1,024 / 2,007 / 2,767 (`logs/attention-tiles.txt`).
    - Generations of all three models are byte-identical.
    - Blind naming rounds 83–86:
      - KeyGroup, not KeyVector: a "key vector" reads as a key's K row.
      - `TileQueryScalars` and `WarpPartialScalars`: "values" reads as V.
      - `query_positions`: "last positions" read as progress.
      - `MaxTileQueryCount`: 2- and 3-token tiles run the 4-instance.
      - `AttendedKeysAndValues`: "tile keys" read as a key tile, then "query tile keys" as the tile's own fresh keys.
      - `write_generated_rust_constants_of_sequence_mixers`: "generated sequence" read as the output tokens, and dropping "rust" from the sibling's prefix read as kernel-side output.
      - `TileQueriesAndOutputs { block_query_head }`: "heads" is plural for one head.
      - The split test name: it now says what it checks.
    - Heisenberg placed the key-slice count in the kernel crate, its only domain: a build constant like the delta-rule ones. The split is therefore `AttendHeads::query_tiles_of_segment`. The tile struct lives in `mist_attention_query_tile`, because the memory layout sizes its region.
  - The split-output projection kernels (short, tall and row-grid MMA tiles) no longer spill.
    - Finding a column's segment used an early return inside an unrolled loop, which the compiler turned into a computed index. That forced the 48-byte segment table into local memory (STACK 48, `LDL [Rn]` in the store epilogue).
    - A select chain over the segments now gives the same placement: the segment ends are cumulative sums of non-zero widths, so they strictly increase. It indexes only by constants. The store lambdas capture the segment table by value.
    - Registers and stack: tall 156 → 154 with stack 48 → 0; row grid 83 → 79; short 61 → 58.
    - Output tok/s at c = 1 / 8 / 32 / 64: 0.8B 586 / 3,947 / 8,629 / 11,768 → 594 / 3,986 / 8,807 / 11,802; 35B 222 / 1,024 / 2,007 / 2,767 → 224 / 1,038 / 2,033 / 2,780 (`logs/split-capture.txt`). Generations of all three models are byte-identical. `rotate_heads` keeps 40 B of stack from double-precision `sincos`, whose slow argument-reduction path uses a local array.
  - Rules audit, 2026-11-30: automated over the whole project at `47bdf24` (1,733 Rust and CUDA files), and by hand over the 45 files changed since `9351b63`.
    - Clean:
      - no comments, suppressions, TODO notes, sleeps or mocks;
      - `unsafe` only in the two FFI crates (`mist_cuda_driver_api`, `mist_cuda_kernels`);
      - no `unwrap`, `expect` or panics outside test modules, and no tuple signatures;
      - the only regular expressions are the tokenizers crate's, for the published tokenizer's pre-tokenization (vendored).
    - The two `unwrap_or_else` in the memory layout builder record a typed rejection on the layout cursor, and the builder returns that error, so they are not fallbacks.
    - Found and fixed:
      - Attention's value accumulation inferred the head dimension from the block size (threads ÷ key slices) even though the declared head-column count is passed. It now takes the declared count.
      - The delta rule computed each token's (token, value head) row twice: once when prefetching and once for the output. Its prefetched inputs now carry it (`ThreadTokenInputs::value_head_row`; blind naming round 87: "token head" did not say which of the key-head and value-head layouts).
      - Attention computed each tile query's row twice: once to stage the query and once for the output. It is now computed once, in `TileQueryStates::query_head_rows`.
    - Generations of all three models are byte-identical; output tok/s is unchanged within noise (`logs/audit-fix.txt`).
    - Coverage and Heisenberg: every gate runs `heisenberg.check`, `coverage` and `coverage.cuda` over the whole workspace and pushes only on three "No errors found". Gate 134 on `47bdf24` passed all three.
  - BF16 and FP8 tall tiles load whole 128-byte row segments.
    - Nsight Compute, run on the host as a local profiling tool (`~/workspace/intentee/bench/claude-session/nsight-compute`, not a mist dependency), showed the c = 64 tall tiles limited by L2 tag requests: 70% of peak against 37% for L2 sectors and 26% for DRAM.
    - Every lane loaded its own 8-byte operand words, so one warp load touched 8 rows at 32 bytes each, one sector per request (`logs/ncu-tall-c64-tables.ncu-rep`).
    - Now each warp copies, per batch of 4 k groups, its 48 rows (16 weight rows and 32 input rows) × 128 bytes as 16-byte chunks: 8 lanes per row, 4 sectors per request. The copy goes into a private shared-memory region, XOR-swizzled by 2 × (row mod 4) chunks so the chunk writes and the 8-byte operand reads are free of bank conflicts.
    - Each lane reads back exactly the operand words it loaded before, and the MMA order is unchanged, so the result is bit for bit the same.
    - The segment sums reuse the same 48 KB. Registers 156 → 128.
    - Output tok/s at c = 1 / 8 / 32 / 64:
      - 0.8B 592 / 4,002 / 8,739 / 11,856 → 593 / 3,997 / 9,818 / 12,707;
      - 35B 224 / 1,040 / 2,033 / 2,777 → 224 / 1,037 / 2,212 / 2,814 (`logs/tall-coalesced.txt`);
      - against vLLM, 0.8B c = 32 / 64 goes 0.76 / 0.75 → 0.86 / 0.80, and 35B 0.77 / 0.85 → 0.84 / 0.86.
    - Generations of all three models are byte-identical.
    - Blind naming round 88: `k_group_in_batch` and `batch_first_k_group` ("group" read as a group of batches); `batch_k_group_count` (a count, not a position); `lane_chunk_count` (it collided with the type `LaneChunks`); `block_staged_batch_bytes` and `block_segment_sums_bytes` (their scope).
    - Next: the same request-size limit likely holds for the NVFP4 tall, short and expert tiles, which also load 8-byte lane words.
  - The mixture-of-experts router projection (2,048 → 257 logits on the 35B) runs on tall tiles up to 64 rows (`ROUTER_LOGIT_ROWS_KERNEL`); the vocabulary projection keeps row-grid tiles above 32 rows (`VOCABULARY_LOGIT_ROWS_KERNEL`, measured in `f9bc5a5`).
    - At 64 rows the router had run as 5 row-grid blocks for 170 SMs: 29.6 µs × 40 layers, 1.18 ms of a 22.7 ms step (`logs/prof-c64-tall-coalesced-35b.txt`).
    - 35B output tok/s at c = 1 / 8 / 32 / 64: 224 / 1,037 / 2,212 / 2,814 → 224 / 1,038 / 2,224 / 2,917, now 0.90 of vLLM at c = 64 (`logs/router-tall.txt`). Generations byte-identical.
    - Blind naming round 89: `ROUTER_LOGIT_ROWS_KERNEL` (a bare `LOGIT_ROWS_KERNEL` read as the default for every logit projection, the vocabulary one included).
  - Beta and decay in one launch (the 27B):
    - Its delta-rule beta and decay input projections (5,120 → 48 columns each, BF16) ran as two launches of 3 blocks for 170 SMs: 8.8 µs × 95 per step, 0.84 ms of a 20.2 ms step at c = 8 (`logs/prof-c8-main-27b.txt`). Its q/k/v and z projections are FP8, so the four-way fused input projection of the BF16 models does not apply.
    - When both are unadapted BF16, the layout now uploads `[beta rows; decay rows]` as one weight (`CudaDeltaNetBetaAndDecayProjections::BetaThenDecayRows`), and one `LinearRows` launch writes each token's beta columns then decay columns into `token_gate_inputs`.
    - The gate derivation reads beta and decay through column views (`DeltaRuleTokenGateInputs`, two `TokenRowColumns`), so the same workspace region serves both layouts: interleaved columns after the one launch, or beta rows then decay rows (its two halves) after separate or four-way fused projections. The views are computed once per layer and give the projections their output rows, so producer and consumer cannot disagree.
    - No new device memory: the two former regions of tokens × value heads became one of tokens × 2 value heads. An extra region had cost Clef-Flash one KV page (6,508 → 6,507), so it was not kept.
    - 27B output tok/s at c = 1 / 8 / 32 / 64: 59 / 383 / 863 / 856 → 61 / 391 / 879 / 867; against vLLM 0.97 / 0.82 / 1.18 / 1.13 (`logs/bench-gate-inputs.log`). Prefill unchanged. Generations of the 27B, 35B and 0.8B byte-identical (`logs/identity-*-gate-inputs.json`).
    - `KernelLaunch` grew past clippy's 256-byte pass-by-value limit with the two views, so launches are now passed by reference.
    - Blind naming round 90 renamed: the variant `Fused` to `BetaThenDecayRows` (a "fused" variant inside `CudaDeltaNetSeparateInputProjections` read as fused with the other projections); `beta_and_decay_inputs` to `token_gate_inputs` (it read as the input of the beta and decay projections); "stacked" in the carving error and locals (undefined, and it could name either layout); `beta_and_decay_width`; the CUDA mirrors to the Rust names `TokenRowColumns` and `DeltaRuleTokenGateInputs`; "beside" in a test name to "when". Round 91 renamed `DeltaRuleGateInputs` to `DeltaRuleTokenGateInputs` (three names for one idea; it now matches `DeltaRuleTokenGate`) and the workspace sizing local to `token_gate_inputs_per_token` (a column count fits only the interleaved layout). Rejected: `TokenRowColumns.row_column_count` → `row_stride` (an existing type used by four kernels; the CUDA struct mirrors it).
  - Argmax blocks sized from the device:
    - `highest_vocabulary_logit_rows` (one block per row and slice of 64) ran 1,024-thread blocks at every row count: about 4 tokens per thread at 64 rows, then a 32-warp reduction. It read the 63.5 MB of 0.8B logits at c = 64 in 78.6 µs, 45% of DRAM.
    - A sweep of 64–1,024 threads at 1, 8, 16, 32 and 64 rows (`logs/sweep-argmax-threads.txt`) found the fastest block size at threads × rows ≈ 4,096 every time, i.e. rows × 64 slices × threads ≈ 262,144, the device's resident thread capacity (170 multiprocessors × 1,536 threads).
    - Blocks now hold the fewest whole warps whose threads, over every row and slice, reach the capacity the device reports (`CudaDevice::resident_thread_capacity`, queried once when the kernels load), and at most the threads that cover a slice. The ranking is order-independent, so results do not change.
    - Blind naming round 92 renamed the launch shape to `row_slices_filling_resident_threads_up_to_a_slice` (the slice cap can stop it short of filling the device) and its per-block local to `block_threads_filling_resident_threads`.
    - Argmax per launch on the 0.8B: c = 64 78.6 → 38.6 µs, c = 32 37.5 → 19.8 µs, c = 8 10.4 → 6.9 µs, c = 1 unchanged at 3.3 µs. Output tok/s 593 / 3,978 / 9,814 / 12,765 → 594 / 3,987 / 9,872 / 12,873 at c = 1 / 8 / 32 / 64; 27B unchanged (`logs/bench-argmax.log`). Generations of the 0.8B and 27B byte-identical.
  - NVFP4 gate and up in one launch (the 27B):
    - Its 56 NVFP4 MLP layers ran gate and up as two launches of 1,088 short tiles (39.4 µs each at c = 8, 71% of DRAM; 4.3 ms of a 20.2 ms step, `logs/prof-c8-main-27b.txt`).
    - Dense NVFP4 projections now take one accumulator scale per group of output columns (`Nvfp4LinearRows::output_columns_per_accumulator_scale`, as the expert tiles already did), so gate and up need not share a weight global scale. When both are NVFP4, the layout uploads their packed rows and block scales as one array with two accumulator scales (`CudaMlpFusedGateAndUpWeights::Nvfp4`), and one launch writes each token's gate then up columns, which SwiGLU reads through its column views. Each column keeps its own scale and sum, so the result is bit for bit the same.
    - Blind naming round 93: the layout test was named "into one region", but the fused NVFP4 weight is four regions (`..._upload_their_rows_into_one_array`, as the expert test reads); `CudaMlpFusedGateAndUpWeights` (beside `CudaMlpSeparateGateAndUpWeights`); the fused builder takes the shared input global scale instead of the projection slice it was derived from.
    - 27B output tok/s at c = 1 / 8 / 32 / 64: 61 / 391 / 880 / 868 → 61 / 396 / 882 / 872 (`logs/bench-nvfp4-gate-up.log`); 35B unchanged (its MLPs are experts). Generations of all three models byte-identical.
  - Input quantization inside the norm:
    - The 27B quantized each normalized input in its own kernel after `add_rms_norm` (FP8 before the token mixers and the FP8 MLPs, NVFP4 before the NVFP4 MLPs): about 128 launches per step. The 35B did the same for its expert inputs.
    - `add_rms_norm_and_quantize_fp8_e4m3_rows` and `add_rms_norm_and_quantize_nvfp4_rows` now normalize and quantize in one launch, with the same block size as `add_rms_norm_rows` and the arithmetic shared through `add_rms_norm_row.cuh` and `fp8_e4m3_token_quantization.cuh`. Kernel tests assert the fused outputs equal norm-then-quantize byte for byte.
    - The forward pass asks each consumer (token mixer, MLP) for its declared input quantization before the norm (`TokenMixerSteps`, `mlp_input_quantization`) and hands it the quantized input, so no consumer quantizes `normalized` again.
    - Blind naming round 94: the norm weight `norm_scale` (beside token, block and global quantization scales); `AddRmsNormRowsOperands` and `add_rms_norm_row_of_block` (the operands address whole matrices, the row is the block's); `ensure_nvfp4_quantized_rows` (it may launch a quantization, unlike the accessor `nvfp4_quantized_rows`).
    - 27B output tok/s 61.3 / 395.6 / 881.6 / 872.4 → 61.6 / 397.7 / 885.0 / 874.6 (+0.3–0.5%; the quantize kernels were small and mostly overlapped under programmatic launch); 35B and 0.8B unchanged within noise (0.8B A/B at c = 32 / 64: 9,847 / 12,775 against 9,784 / 12,767, `logs/ab-*.serve`). Generations of all three models byte-identical.
  - Grouped decode attention:
    - The attention kernel runs one 1,024-thread block per query tile and query head; only one such block fits on a multiprocessor (1,536 resident threads), so at c = 64 the 0.8B's 512 blocks ran as about three waves of 13.5 µs (41.6 µs).
    - `attend_one_token_query_head_groups_over_{bf16,fp8_e4m3}_kv_cells` run one block per single-token tile and KV head over up to 4 of its query heads (the 4-query tile body, bit for bit the same per query; groups of more than 4 heads take several passes). A test asserts 128 single-token tiles attended by group equal the same tokens attended per head.
    - The launch picks it only when every tile is a single token and the per-head blocks' threads exceed the resident thread capacity the device reports; below that, the per-head blocks finish in one wave with less work each. Unconditional grouping had cost 2–3% at c ≤ 8 (section 10).
    - Blind naming round 95: the kernels say their one-token precondition (`attend_one_token_query_head_groups_over_*`); a block's queries are "block queries" throughout `attend_heads.cuh` (they are a tile's tokens or a group's heads), `query_heads_per_token`, `first_query_head_of_pass_in_group`, `per_query_head_launch_threads` (a whole launch's threads, not a block's), and `query_head_attention_kernel` beside `query_head_group_attention_kernel`.
    - Output tok/s against `9d92f71` in the same session (`logs/bench-head-groups-capacity.log`): 0.8B 593.9 / 3,988.7 / 9,852.6 / 12,756.7 → 593.7 / 3,982.7 / 9,858.8 / 12,990.7; 35B 224.4 / 1,038.7 / 2,225.4 / 2,915.1 → 224.3 / 1,038.3 / 2,249.2 / 2,960.0; 27B 61.6 / 397.2 / 882.4 / 873.7 → 61.6 / 397.4 / 891.3 / 881.5. Generations of all three models byte-identical.
  - Readout kernels queued, one wait:
    - At c = 1 the 0.8B's kernels filled 1.64 ms of each 1.78 ms step (`logs/prof-c1-main-08b.txt`): the device idled between dependent host round trips. A greedy step synchronized five times: after the forward pass, the readout gather, the logit chunk and the argmax, and in the download.
    - Kernels run on the legacy default stream, so queued launches already run in order. The readout gather (`KernelLaunchList::enqueue_all`), the logit chunk and the argmax are now only queued, and the readout download waits once (`CudaBackendError::ReadoutKernelsNotCompleted`). The forward pass keeps its own wait, so its failures stay attributed to it.
    - A/B against `9d85da3`, two alternating rounds: 0.8B c = 1 593.7 → 599.0 (+0.9%, 0.99 of vLLM), c = 8 3,987 → 4,041 (+1.4%); 27B c = 1 61.6 → 61.7. Generations of all three models byte-identical.
    - Blind naming round 96: `CudaKernels::await_queued_kernels` (it waits for everything queued, not one list) with `CudaKernelsError::QueuedKernelsNotCompleted`, and `KernelLaunchList::launch_all_and_await` beside `enqueue_all`.
  - Attention on tensor cores:
    - Fresh 2,048-token prefill profiles of `0e9d3d0` (`logs/prof-prefill-now-<model>.txt`): attention was the largest kernel of the 0.8B and the 35B (27–28% of kernel time) and 17% of the 27B's.
    - `attend_heads_over_{bf16,fp8_e4m3}_kv_cells` now run on `SM80_16x8x16_F32BF16BF16F32_TN`. A block of 4 warps attends a row block of up to 16 rows, a row being one (token, query head) of one key-value head, token-major, so a decode token's query heads share every key and value load. The grid is query tiles × (key-value heads × row blocks per query tile); the one-token group kernels and the resident-thread choice between them are gone.
    - One arithmetic for prefill and decode, independent of what shares a block: keys are folded in 64-key tiles at absolute positions; a score is the MMA chain over the head dimension in ascending 16-column k steps, times the score scale; the tile maximum is exact; the weights are BF16(exp(score − running maximum)); values and the weight sum are MMA chains over the tile's keys (the sum against a column of ones, so numerator and denominator use the same rounded weights); the output is the weighted values over the weight sum, times the value scale. MMA rows are independent, so a row's bits do not depend on the other rows of its block.
    - A query tile never spans two key tiles: `AttendHeads::query_tiles_of_segment` cuts a segment where positions are multiples of 16, and the kernel traps on a tile whose rows end in different key tiles. Every row of a block is then active in every key tile it visits, so no row is updated by a tile past its position.
    - Key and value tiles stream through separate shared-memory buffers by asynchronous copies (FP8 codes are staged as codes and widened in the fragment loads); the next tile's keys load during the current product of weights and values, and its values during the next scores. 79 KB (BF16) and 46 KB (FP8) of staging need dynamic shared memory: each such kernel module exports `dynamic_shared_memory_bytes`, which `CudaKernels::load` reads (`cuModuleGetGlobal`), allows (`cuFuncSetAttribute`, `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` = 8 in the pinned `cuda.h`) and launches with (`CudaKernel::dynamic_shared_memory`, `KernelDynamicSharedMemory`).
    - A first version with one shared buffer and synchronous staging loads made decode slower (0.8B c = 1 599 → 533): a decode round has only key-value-heads blocks, and each waited for every load in turn (48 µs per launch at a short context, 467 µs after a 2,048-token prompt, against 14 and 107 µs). The pipelined version removed that.
    - Numerics change (BF16 weights), so the identity baselines were regenerated. `attend_heads_match_the_reference_within_their_rounding_bound` now bounds a weighted average with BF16-rounded weights (`RoundingErrorBound::bf16_weighted_average_absolute_tolerance`, `TensorCoreAttentionRoundingBound`: a fused 16-term sum truncated at 25 fractional bits and rounded toward zero counts 11 roundings); swapping two value elements in the fragment loader fails it. The CUDA model trials pass.
    - Output tok/s at c = 1 / 8 / 32 / 64 against `0e9d3d0` in the same session (`logs/bench-mma-attention.log`): 0.8B 599 / 4,050 / 9,914 / 13,003 → 597 / 4,070 / 10,085 / 13,307; 35B 225 / 1,042 / 2,253 / 2,954 → 225 / 1,063 / 2,283 / 3,041; 27B 62 / 398 / 891 / 881 → 62 / 402 / 910 / 899. Prefill p50 at c = 1 and c = 8 run: 0.8B 90.6 ms / 1.88 s → 77.4 ms / 1.50 s; 35B 239 ms / 5.98 s → 197 ms / 4.53 s; 27B 829 ms / 19.8 s → 710 ms / 15.9 s.
    - Next for attention: long-context decode streams a key-value head through one block (about 1 µs per 64-key tile), so contexts far past the benchmark's would want key ranges split at absolute positions with a fixed combine order, used by prefill too.
    - Blind naming rounds 97–99: row blocks (not "row groups", which read as GQA groups) per query tile and key-value head, `score_exponentials` (unnormalized, not "attention weights"), element pitches, `lane_in_quad` ("position" means token positions), `KeyValueHeadCellAddressing`, `cell_element_offsets`, `query_tensor_row_of`, `bf16_without_kv_scale_of`, `head_dimension_granularity`, `max_head_dimension`, `DynamicSharedMemoryBytesSymbolStorageSizeMismatch`, `raise_dynamic_shared_memory_limit`.
  - An interrupt received while the model loads now shuts `mist serve` down as soon as loading finishes:
    - Found when a benchmark script interrupted a server during load and the server went on serving with no client: a process started in the background by a non-interactive shell inherits SIGINT as ignored, and `mist serve` installed its interrupt handler only after loading, so an interrupt during load was lost. The trials' `setpriv --pdeathsig INT` has the same exposure when the harness itself inherits the ignore. With the default disposition the interrupt instead killed the process mid-load (wait status 2).
    - `mist serve` installs its interrupt handler first, prints `mist loads <model>` (`MistCommandError::LoadingNotReported`), loads, and serves until the interrupt, which completes at once if it arrived during loading.
    - New trial `mist_serve_exits_successfully_when_interrupted_while_loading` on the `LoadingMistServeProcess` fixture (a spawned process that announced loading; `serving()` turns it into `MistServeProcess`, both over `MistServeChild`). It failed before the fix with wait status 2 and passes with exit code 0. Its time includes the rest of the 0.8B's load (about 4.5 s), which is the behaviour under test.
    - Blind naming round 100: no renames.
  - Large row-grid tiles for the FP8 and NVFP4 projections:
    - After attention, the 27B's 2,048-token prefill spent 316 ms per request in the FP8 and NVFP4 row-grid tiles (`logs/prof-prefill-mma-27b.txt`), twice vLLM's whole prefill. Nsight Compute on its 10,240 × 5,120 FP8 projection (`logs/ncu-row-grid-fp8-27b.ncu-rep`): 984 µs (about 218 TFLOPS), L2 at 75% (each 64 × 64 tile restages inputs and weights from L2 at 64 FLOP per byte), DRAM 4%, two blocks per SM; a 128 × 64 tile of the same warps cut L2 to 46% but took 1.20 ms at one block per SM (`logs/ncu-row-grid-fp8-27b-128x64.ncu-rep`).
    - A row-grid warp now covers `ColumnFragmentsPerWarp` 16-column fragments. The FP8 and NVFP4 families compile 128 × 128 tiles of 2 × 4 warps of 8 row fragments × 2 column fragments (`MMA_LARGE_ROW_GRID_TILE_*`, 74 KB of dynamic shared memory, 171 and 186 registers): half the L2 traffic per FLOP, and 16 independent MMA chains per warp. Each family declares the tile its row-grid kernel is compiled for (`ProjectionKernels::MmaTiles::row_grid_tile`, `MmaRowGridTile`). BF16 keeps 64 × 64 with its code byte-identical to before: with one column fragment the k group streams inputs (`accumulate_k_group_streaming_inputs`); with several it loads all row fragments' inputs first and reuses them (`accumulate_k_group_reusing_inputs`), which measured faster for the large tile (27B prefill 667 → 637 ms).
    - The arithmetic of every output is unchanged (the canonical chain order does not depend on the tile), so generations of all three models are byte-identical.
    - 128 × 128 for every family made BF16 slower (0.8B prefill 77.3 → 81.4 ms, decode c = 64 13,371 → 12,085); other shapes with two column fragments (64 × 128, 128 × 64, 64 × 64) were slower for the 27B than 128 × 128 (`logs/bench-wide-row-grid.log`).
    - Output tok/s at c = 1 / 8 / 32 / 64 against `6b68a84`: 27B 62 / 400 / 906 / 895 → 61 / 405 / 943 / 926; 2,048-token prefill p50 719 → 637 ms and c = 8 run 16.1 → 13.2 s. The 35B (224 / 1,063 / 2,288 / 3,049; prefill 197 ms) and 0.8B are unchanged.
    - Blind naming round 101: `column_fragments_per_warp` (beside `columns_per_warp`), "large" tile (not "wide", read as the output-column dimension only or as the wide element format).
  - Key splits for long-context decode attention:
    - After a 2,048-token prompt, a decode round attended each token with only key-value-heads blocks (2 on the 0.8B) streaming every key tile: 108 µs per launch (`logs/prof-prefill-mma-08b.txt`), about 10 ms of the 0.8B's 77 ms prefill request.
    - Keys now also group into 512-key splits at absolute positions (`ATTENTION_KEY_SPLIT_KEYS`). The online softmax restarts at each split, and split states (maximum, unnormalized weighted values, weight sum) fold in ascending split order: maxima by `fmaxf`, then each side scaled by `expf` of its maximum minus the folded one, weighted values and weight sums as `fma(merged, a, split × b)`. This is the split-KV (flash-decoding) scheme with fixed split positions and a fixed fold order, so a token's output does not depend on how blocks share the work. A context within one split folds nothing: its bits are unchanged, and generations of all three models are byte-identical to the baselines.
    - A pure decode round whose splits fit the workspace splits keys across blocks (`RoundKeySplits::of_round`): grid x = tokens × the key split thread blocks per token (the most splits of any token); each block attends one split and writes its state to the workspace (`AttentionKeySplits`, records offset per token by `token_key_split_offsets`); an atomic counter per token and row block elects the last block, which folds every split state in order and stores the output. Other rounds fold every split within one block. Both give identical bits (`attend_heads_output_is_identical_with_keys_split_within_blocks_and_across_blocks`); `attend_heads_over_several_key_splits_match_the_reference_within_their_rounding_bound` checks the fold against f64 with keys scaled and values shifted per split (with periodic test data every split had the same maximum, and swapped fold factors went unnoticed). Dropping a split from the fold or swapping its factors fails these tests.
    - The workspace holds one declared-context sequence of splits (`key_split_record_capacity`): 4–13 MB per model, a fixed cost (0.8B 35,717 → 35,711 KV pages, 35B 5,293 → 5,286, Clef 6,508 → 6,507). A round whose splits exceed it folds within blocks, with the same bits.
    - A first version instantiated the tile loop for both modes and inlined the fold three times (8,960 instructions against 3,864): decode attention at short contexts went 14.2 → 23.0 µs per launch from instruction-cache misses. One shared tile loop that folds at the end of each split and one shared store bring it to 5,536 instructions and 15.7 µs.
    - Split size sweep on the 0.8B (2,048-token prefill p50): 256 keys 70.0 ms, 512 keys 70.9 ms, 1,024 keys 73.0 ms; 512 halves the workspace of 256 for 1%.
    - Blind naming rounds 102–103: key split *block* counts (`key_split_thread_blocks_per_token`, `KeySplitThreadBlocksPerToken`, `attention_key_split_thread_blocks_per_token`: the blocks a token's keys spread over, 1 within blocks, not its splits), `folds_key_split_partials`, `cell_addressing`.
    - Output tok/s at c = 1 / 8 / 32 / 64 against `f99ee29`: 0.8B 597 / 4,054 / 10,108 / 13,210 → 593 / 4,057 / 10,205 / 13,286; 27B 61 / 405 / 943 / 926 → 61 / 404 / 939 / 921 (within noise). Prefill p50 (2,048 + 16 tokens): 0.8B 77.9 → 70.9 ms, 35B 196.7 → 186.1 ms, 27B 637 → 616 ms (`logs/bench-key-splits.log`).
  - Chunked delta rule (decision 2a), 2026-11-30:
    - The delta rule walked a sequence's tokens one by one: a 2,048-token prefill spent about 15.7 ms in it on the 0.8B (20% of the request), 25 ms on the 35B and 64 ms on the 27B, latency-bound at about 0.4 µs per token. Decode read and wrote every head's F32 state each token.
    - Tokens now group into 8-token chunks at absolute positions (`DELTA_RULE_CHUNK_TOKENS`). Within a chunk, with S0 the state at its start, row t has the cumulative log decay G_t (F32 sums from the chunk start), γ_t = expf(G_t) and ρ_tj = expf(G_t − G_j). Its delta is β_t (v_t − γ_t S0ᵀk_t) minus Σ_{j<t} β_t ρ_tj (k_t·k_j) δ_j by forward substitution, and its output is γ_t S0ᵀq_t + Σ_{j≤t} ρ_tj (q_t·k_j) δ_j. A completed chunk advances the state once: S = γ_7 S0 + Σ_j ρ_7j k_j δ_jᵀ. Every sum has a fixed order. Each row depends only on S0, the earlier rows of its chunk and its own token, so prefill splits, decode steps and snapshots give identical bits at any position.
    - The rows of the open (unfinished) chunk live in the recurrent-state pages:
      - per value head, its deltas and log decay sums (an open-chunk rows fragment of 4.1 KB at 128 value columns);
      - per query-key head, its normalized keys (BF16, 2 KB).
      The packer now places fragments first-fit, so these small fragments fill the room the 64 KB state fragments leave. State pages per sequence: 0.8B 27 → 29, 35B 51 → 55, Clef 26 → 28. The 35B plan reserves 89 concurrent 256-token sequences, down from 96.
    - Kernels:
      - `normalize_delta_rule_heads_and_derive_chunk_coefficients` replaces the two `l2_normalize_heads` launches. It runs one block per (sequence chunk, query-key head), normalizes the chunk's queries and keys, and writes per (token, value head) the substitution and output coefficients, the decays since the chunk start and, for a chunk's last row, the decays to the chunk end (`DeltaRuleChunkCoefficients`).
      - `gated_delta_rule_heads` loops over a sequence's chunks with double-buffered asynchronous staging.
      - A round where every sequence brings one new token runs `gated_delta_rule_heads_of_one_new_token_per_sequence`: 80 registers, no shared memory, the same per-row helpers (`delta_rule_column_parts.cuh`). It reads the state but writes it back only when a chunk completes.
      - Chunk size sweep (0.8B / 35B): 4 tokens loses 4% of prefill, 16 matches 8 on prefill but decodes 2–6% slower and doubles the open-chunk state, so 8. Columns per block: 16 (`DELTA_RULE_BLOCK_COLUMNS`, was 32); 2,048-token prefill delta rule 9.7 → 7.2 ms on the 0.8B, 8 columns 7.4 ms.
      - Profiling found the first version no faster than per-token: only 25% of its instructions were FMAs (a runtime-length shuffle loop, select-based bank swizzles, per-row predicates). Unrolled reductions, padded shared-memory rows, a whole-chunk path and the decode kernel fixed that.
    - Tests:
      - `gated_delta_rule_heads_match_the_reference_within_their_rounding_bound` replays the chunked arithmetic in f64 with a running bound on the device's F32 rounding (`ValueWithErrorBound`, `FloatRoundingModel`). It compares against a per-token recurrence in f64 over 2 query-key heads with 4 value heads, two sequences (one starting mid-chunk), and weak and strong decays.
      - `gated_delta_rule_heads_output_is_identical_when_a_sequence_is_split_across_launches` covers one launch, single-token launches (the decode kernel) and uneven splits. It compares BF16 outputs and the F32 states after a continuation that ends on a chunk boundary, with weak decays, because strong decays made one-ulp state differences invisible.
      - `normalized_delta_rule_queries_and_keys_match_the_reference_within_their_rounding_bound` replaces the L2 normalization test.
      - Mutations caught: a one-ulp change in cached deltas or cached keys (split test); an interleaved head grouping, and a 10⁻³ error in the state update (reference test).
    - Generations are deterministic across runs at concurrency 40 on all three models. Baselines were regenerated (`logs/identity-*-base.json`; the previous ones are kept as `-base-b31bf56.json`). Against the old baselines, 74/80 outputs are identical on the 0.8B, 17/80 on the 35B and 16/80 on the 27B, the same spread the tensor-core attention change produced (74, 16, 20).
    - Against `b31bf56`, 2,048 + 16 token prefill p50 and the c = 8 run:
      - 0.8B: 70.9 → 65.3 ms, 1.47 → 1.18 s;
      - 35B: 186.1 → 178.2 ms, 4.53 → 4.10 s;
      - 27B: 616 → 592 ms, 13.1 → 12.6 s.
    - Output tok/s at c = 1 / 8 / 32 / 64 (`logs/bench-chunked.log`):
      - 0.8B: 593 / 4,057 / 10,205 / 13,286 → 584 / 4,085 / 10,695 / 14,682;
      - 35B: 224 / 1,063 / 2,288 / 3,049 → 221 / 1,075 / 2,439 / 3,409;
      - 27B: 61 / 404 / 939 / 921 → 61 / 414 / 992 / 894. At c = 64 it is capacity-bound: fewer sequences fit with the larger state.
    - Open:
      - c = 1 decode lost about 1.5%: the coefficient kernel takes 4.8 µs per layer against 2.2 µs for the two normalizations it replaced.
      - Prefill still trails vLLM (0.8B 65 against 46 ms).
    - Blind naming round 104:
      - "scores" became coefficients (the kernel derives decays too);
      - "single-token sequences" became one new token per sequence;
      - open-chunk rows and keys fragments;
      - the helper verbs (`delta_rule_forward_substitution_step`, `add_chunk_row_to_delta_rule_state`, `sum_delta_rule_column_parts`);
      - test-support `ValueWithErrorBound`, `run_kernels`, `recurrence_reference`, `DeltaRuleLaunchShape`.
  - Decode delta-rule loads issued together, 2026-12-01:
    - Nsight Compute on `gated_delta_rule_heads_of_one_new_token_per_sequence` (0.8B c = 32, 28.9 µs per launch, 65% of DRAM): most stall samples waited on loads that were issued one after another. The key and query rows sat in separate branches on the key dimension, so the query load issued only after the key had arrived. The earlier-row loop had a runtime trip count and loaded each row's delta and coefficients in its own iteration. The chunk-completion path re-read the deltas it had just used.
    - Now the key and query rows load as predicated 8-byte words in one place (`load_packed_part_rows`, any key dimension of whole F32 vectors). The earlier rows' deltas and coefficients load in a loop of fixed length (`rows_before_final_row_of_chunk`, 7), predicated on the token's row. The completion path loads all 7 cached key rows before it updates the state, and reuses the deltas. Every sum keeps its order, so the bits are unchanged.
    - 120 registers (was 80), 4 blocks per SM. Register caps of 96 and 80 by launch bounds measure the same (section 10).
    - Per launch: 0.8B c = 32 28.85 → 24.44 µs (DRAM 65 → 74%), c = 1 3.84 → 2.87 µs.
    - Output tok/s at c = 1 / 8 / 32 / 64 against `192d4ea` (`logs/bench-decode-loads.log`):
      - 0.8B: 584 / 4,085 / 10,695 / 14,682 → 590 / 4,158 / 10,852 / 14,863;
      - 35B: 221 / 1,075 / 2,439 / 3,409 → 222 / 1,088 / 2,470 / 3,432;
      - 27B: 61 / 414 / 992 / 894 → 61 / 419 / 1,004 / 903.
    - 80 generations of each of the 0.8B, 35B and 27B are byte-identical to the baselines (`logs/identity-*-decode-loads.json`).
    - The value load still issues after the first wait (ptxas places it there whatever the source order), 612 of 2,430 stall samples.
    - Blind naming rounds 105–107: `EarlierRowScalars` ("values" read as the delta rule's v), `rows_before_final_row_of_chunk` ("last chunk" and "final chunk" read as a chunk, not its final row), `packed_earlier_row_keys` ("key rows" read as key-dimension rows), `HeadEntriesSource {entries}` (a third meaning of "row"), `query_key_head_first_entry` (an element offset named as a row). Kept: `load_packed_part_rows`, `unpack_part_rows`, `unpack_bf16_pair`, `bf16_value` (it is the value v), `earlier_deltas`.
  - Residual sums in F32, 2026-12-01:
    - Every add-and-RMS-norm kernel summed the residual and branch in double precision (`__dadd_rn`, then `__double2bfloat16`). The RTX 5090 runs double precision at 1/64 of the F32 rate, so a 5,120-wide row (the 27B) spent about 1 µs on five double additions per thread.
    - Rounding the F32 sum gives the same BF16 for every finite or infinite result. Either the exponents of two BF16 values differ by at most 15 and their F32 sum is exact, or the smaller one is below 2⁻¹⁵ of the larger, far under half a BF16 ulp. A device check over all 2³² BF16 pairs with the kernel's intrinsics found no differing finite or infinite result (`logs/bf16-sum-equivalence-check.cu`); only NaN payloads differ, and a NaN residual fails its request either way.
    - 80 generations of each of the 0.8B, 35B and 27B are byte-identical to the baselines (`logs/identity-*-residual-f32.json`).
    - Output tok/s at c = 1 / 8 / 32 / 64 against `fe41a37` (`logs/bench-residual-f32.log`):
      - 0.8B: 590 / 4,158 / 10,852 / 14,863 → 602 / 4,217 / 11,085 / 14,983;
      - 35B: 222 / 1,088 / 2,470 / 3,432 → 227 / 1,104 / 2,488 / 3,451;
      - 27B: 61 / 419 / 1,004 / 903 → 62 / 426 / 1,018 / 914.
    - 2,048 + 16 token prefill p50: 0.8B 65.1 → 64.4 ms, 35B 177.9 → 175.6 ms, 27B 591 → 582 ms.
    - Still in double precision: the convolution kernel's gate derivation (softplus and sigmoid through `exp`/`log1p`) and `rotate_heads`. An F32 stand-in for the gates measured 0.4–0.7% faster but changes the results, so it was not kept; an exact form would be a table per BF16 input computed at load with the same double formula (256 KB for the beta gate; the decay gate depends on each head's bias and rate).
  - Gated attention input projections in one launch, 2026-12-01:
    - A gated attention layer ran four projections of the same input: the query and gate pieces of the query projection, then the key and value projections. On the 0.8B at c = 1 that was 3.96 + 3.96 + 2.11 + 2.11 µs per layer plus three dependent launches.
    - When the query, key and value projections are all plain BF16 (no quantization, no low-rank adaptation), the layout now concatenates their rows into one region: the query rows of every head, the gate rows of every head, then the key and value rows (`CudaGatedAttentionInputProjections::Fused`). The forward pass runs it as one split-output projection with four output segments, as the linear-attention layers already did. Other formats keep separate projections (`Separate`, `CudaSeparateAttentionInputProjections`, shared with the ungated Qwen3 attention).
    - The 0.8B takes the fused path. The 35B's and 27B's full-attention projections are quantized (NVFP4 and FP8), so they keep separate projections and are unchanged.
    - Each output's arithmetic is the canonical segmented chain either way, so 80 generations of the 0.8B and the 35B are byte-identical to the baselines (`logs/identity-*-fused-attention.json`).
    - Output tok/s on the 0.8B at c = 1 / 8 / 32 / 64 against `7a6e21c` (`logs/bench-fused-attention.log`): 602 / 4,217 / 11,085 / 14,983 → 611 / 4,280 / 11,184 / 15,135. c = 1 now passes vLLM (605). Prefill p50 64.4 → 63.5 ms.
    - Blind naming round 109: `CudaAttentionNormAndOutputWeightRegions` (the type kept its old name after the input projections moved out), `checked_query_and_gate_piece_row_ranges` (it also checks the width), the tests `bf16_gated_attention_input_projections_upload_into_one_region` and `fp8_e4m3_gated_attention_splits_per_head_interleaved_rows_into_query_and_gate_pieces`; the key and value projection helper no longer takes the token count it always received as the round's tokens.
  - Attention head norm and rotation in one launch, 2026-12-01:
    - Each attention layer normalized its query heads, normalized its key heads, then rotated each in place: four dependent launches (0.8B at c = 1: 1.39 + 1.32 + 1.78 + 1.61 µs).
    - `normalize_and_rotate_attention_heads` runs one block per (token, head) over the query heads then the key heads. It RMS-normalizes the head with the block shape and reduction tree of `rms_norm_rows`, stages the normalized row in shared memory, and rotates the rotated pairs with the double-precision formula `rotate_heads` used, so the outputs are bit-identical; `rotate_heads` is gone. The norm formula is shared by every RMS norm kernel (`inverse_root_mean_square.cuh`).
    - A first form ran one block per token over its heads in passes of four, computing each pair's rotary angle once per token. It lost at c = 64 (0.8B 15,135 → 15,033 / 14,896 in two runs), so the angles are still computed per (token, head) and per layer. The same angles repeat in every attention layer of a step; the next entry computes them once per step.
    - 80 generations of each of the 0.8B, 35B and 27B are byte-identical to the baselines (`logs/identity-*-fused-rotation.json`).
    - Output tok/s on the 0.8B at c = 1 / 8 / 32 / 64 against `a7a5dbe`: 611 / 4,280 / 11,184 / 15,135 → 619 / 4,324 / 11,388 / 15,154 (`logs/bench-fused-rotation.log`); the 35B and 27B are unchanged within noise (227 / 1,106 / 2,476 / 3,457 and 62 / 425 / 1,014 / 912 in the per-token form).
    - Tests: the outputs match a host rotation of the `rms_norm_rows` outputs within their rounding bound; the unrotated columns equal `rms_norm_rows` bit for bit; a token's output is identical alone and among others; four launch-limit rejections.
    - Blind naming round 110: `NormalizedAndRotatedQueries` / `NormalizedAndRotatedKeys` (the outputs are rotated too), `TokenHead { token, query_then_key_head }`, `max_staged_rotated_pairs`, test support `token_value_seeds`, `rotary_base`, `sums_of_absolute_rotation_terms`, `with_every_buffer_in`, and the `normalize_and_rotate_` prefix on the rejection tests.
  - Rotary angles once per step, 2026-12-01:
    - The rotary angle of a (token, pair) depends only on the token's position and the pair's inverse frequency, but `normalize_and_rotate_attention_heads` computed its double-precision sine and cosine in every head of every attention layer (the 0.8B: 10 heads × 6 layers per token per step).
    - `derive_rotary_cosines_and_sines` now runs once per forward pass, right after the embedding gather, and writes both values of every (token, pair) into two F64 workspace tables (`CudaAttentionWorkspaceRegions::{rotary_cosines, rotary_sines}`, step tokens × rotated pairs). The head kernel reads them. The values come from the same `sincos` of the same product, so 80 generations of each of the 0.8B, 35B and 27B are byte-identical (`logs/identity-*-rotary-table.json`).
    - The tables cost about 1 MB of workspace: 0.8B 35,706 → 35,704 KV pages, 35B 5,279 → 5,278, Decision-2.0 Kai 3,875 → 3,874; the 35B still reserves 89 concurrent 256-token sequences. The head kernel's staged-pairs limit is gone with its staging.
    - Throughput unchanged within noise (`logs/bench-rotary-table.log`): 0.8B 619 / 4,324 / 11,388 / 15,154 → 620 / 4,353 / 11,260 / 15,119; 27B 62 / 425 / 1,014 / 912 → 62 / 428 / 1,012 / 918, prefill p50 586 → 581 ms.
    - Blind naming round 111: no rename needed; the test support's table became `RotaryCosinesAndSines` to match the production names.
  - Prefill tiles, 2026-12-01:
    - Where the 27B's c = 8 gap is, measured rather than summed: a CUPTI timeline injector (`cupti/inject_timeline.cpp`, every kernel's start and end) gives each kernel's marginal time, end minus the later of its start and the previous end, which counts PDL overlap once. Host gaps are 28 µs per step (`cupti/inject_gap_list.cpp`), so the GPU is busy throughout.
    - A round (`logs/timeline-c8-27b-long.txt`): 2,423 ms = 126.5 decode steps of 17.48 ms, a 768-token prefill (125.9 ms) and a 262-token step holding the other two prompts (64.3 ms). vLLM (`logs/vllm-trace-27b/`, torch profiler through `--profiler-config`): 2,160 ms per request unprofiled; its profiled decode iterations have a median of 17.15 ms and its 770-token prefill 77 ms.
    - The prefill projections ran at 50–65% of CUTLASS's throughput: FP8 200–235 TFLOPS against vLLM's 283–381, NVFP4 575–603 against 855.
    - Nsight Compute (`logs/ncu-fp8-row-grid*.ncu-rep`, 1,024-token prompt): the FP8 row-grid tile issued 13 instructions per QMMA. Each 8-byte shared load hit a two-way bank conflict, every MMA sat behind a row predicate (WARPSYNC, BSSY/BSYNC), every k group computed a runtime modulo for the segment boundary, and the A operand needed 4 MOVs per QMMA because 8-byte loads return (lo, hi) pairs while QMMA wants (column, column + 8) words adjacent.
    - Changes:
      - Operands come from `ldmatrix.x4` (CuTe's `SM75_U32x4_LDSM_N`) into the exact register order of the instruction. FP8 and BF16 tiles now use the standard fragment byte layout instead of eight consecutive bytes per lane. The arithmetic model sums each instruction's products as one order-independent fused sum, so outputs stay bit-identical.
      - Staged rows are `cute::uint128_t` vectors (no casts); the one-vector padding makes `ldmatrix` conflict-free. The BF16 row-grid kernels moved to dynamic shared memory, because the vector type's constructor is not allowed in static `__shared__`.
      - Full tiles take a path without row predicates (`TileFillsRowCapacity`). Segment boundaries are checked once per chunk, and a chunk that holds all its k groups inside one segment runs without per-k-group checks (`ChunkFillsKGroupCapacityWithinOneSegment`). FP8/BF16 and NVFP4 share the chunk driver (`stage_and_accumulate_row_grid_chunks`).
      - `run_staged_chunk_pipeline` synchronizes once per chunk (wait, barrier, stage the chunk ahead into the buffer the previous chunk freed, compute) instead of twice.
    - Nsight on the same prompt: FP8 qkv 463 → 418 µs, instructions 170 M → 99 M, bank conflicts 19.7 M → 0, tensor pipe 55 → 60% active; NVFP4 gate/up 663 → 597 µs, down 332 → 306 µs.
    - Byte-identical: 80 generations of each of the 0.8B, 35B and 27B (`logs/identity-*-rowgrid.json`). New tests cover the full-tile path of the FP8 and NVFP4 tiles (128 rows); the existing 75-row cases cover partial tiles.
    - Host (`logs/bench-row-grid-ldmatrix.log`, against `logs/bench-rotary-table.log`): 27B prefill p50 581 → 554 ms, c = 8 prefill run 12.46 → 11.46 s, decode 62 / 428 / 1,012 / 918 → 63 / 431 / 1,032 / 933; 0.8B prefill 63.3 → 62.4 ms, decode 620 / 4,353 / 11,260 / 15,119 → 620 / 4,348 / 11,388 / 15,358; 35B 229 / 1,113 / 2,503 / 3,506.
    - Tried in the same change: deciding segment boundaries per chunk and dropping one barrier per chunk changed the qkv tile by 424 → 418 µs only. The tile is now limited by its lockstep loop: all eight warps compute a chunk, then all issue copies and wait at the barrier, so the tensor pipe idles between chunks (math-pipe-throttle stalls in bursts, 60% active overall). CUTLASS's sm120 kernel reaches about 82% with a producer warp group, TMA and per-stage barriers. The next prefill lever is a producer/consumer tile: cp.async or TMA completion on mbarriers and three swizzled stages of 32 KB (98 KB, within the 99 KB block limit, which the padded layout exceeds).
    - Blind naming rounds 112–115 (four rounds until none required a rename): `ldmatrix_matrix_addressed_by_lane` / `ldmatrix_row_addressed_by_lane` (a lane addresses one row but receives words of all four matrices; "loaded_" read as a load), `ChunkFillsKGroupCapacityWithinOneSegment` ("full" read as "whole", "filled" as "staged"), `row_fragment_has_any_held_row` ("held rows" read as "all held"), `_in_tile` / `_in_warp` suffixes on warp offsets and fragment indices, `k_group_in_chunk`, `staged_row_stride_vectors` / `StagedRowStrideWords` (a bare row length invites the padded length as a copy bound), `RowGridSegmentBoundary`, `ChunkKGroupRange`, `accumulate_segmented_row_grid_k_group_range`, `stage_and_accumulate_row_grid_chunks` (its result `sum_of_segments` is zeroed inside), `StagedWord` (staging copies raw vectors), `vector_in_chunk_row`; the full-tile tests project exactly 128 rows.
  - FP8 split-output projections, 2026-12-01:
    - vLLM fuses the 27B's `in_proj_qkv` with `in_proj_z` (16,384 rows, 55.7 µs per call at c = 8) and the attention q (queries and gates interleaved per head), k and v (14,336 rows, 50.4 µs). mist ran them as 2 and 4 FP8 launches: 58.9 and 62.1 µs. About 0.34 ms per step.
    - Kernels `fp8_e4m3_split_output_linear_mma_{short,tall,row_grid}_tiles`. They share the FP8 tile code; `project_fp8_e4m3_rows_on_tensor_cores` takes the store of the scaled sum. The launch is `Fp8E4m3SplitOutputLinearRows` with `ProjectionOutputSegments::{Two, Four}`, also used by the BF16 split-output launch. The kernel always takes four slots; the two-segment form fills the last two with zero-width segments at its end.
    - Layout: `CudaDeltaNetInputProjections::Fp8E4m3QueryKeyValueAndOutputGateFused` concatenates the FP8 code rows and the channel scales of q|k|v and z (beta and decay keep their form: BF16 rows, beta then decay). `CudaGatedAttentionInputProjections::Fp8E4m3Fused` concatenates queries, gates, keys and values. The BF16 variants became `Bf16Fused`.
    - The scaled sums are the same expression as in the plain FP8 kernel, so 80 generations of each of the 27B, 0.8B and 35B stay byte-identical (`logs/identity-*-fp8split.json`). The kernel test compares each segment with the plain FP8 projection of its rows, in both segment counts and all three tile kinds.
    - Host (`logs/bench-fp8-split-output.log`): 27B decode 63 / 431 / 1,032 / 933 → 64 / 442 / 1,047 / 947; prefill p50 554 → 549 ms.
    - Blind naming rounds 116–118: `Bf16Fused` (a dtype-less `Fused` next to `Fp8E4m3Fused` read as dtype-agnostic), `Fp8E4m3QueryKeyValueAndOutputGateFused`, `ensure_fp8_e4m3_token_rows` (the method may launch the quantization, as `ensure_nvfp4_quantized_rows` does), `fp8_e4m3_row_ranges_of_whole_projection`; `project_delta_net_beta_and_decay` takes the layout, whose fields name beta and decay, instead of a positional pair, and writes beta-then-decay rows through the beta view instead of a second destination parameter.
  - Chunk lists, 2026-12-01:
    - vLLM's 0.8B at c = 64 (`logs/vllm-trace-08b/`, 15,505 tok/s unprofiled that day against mist's 15,358): its decode iteration is 3.34 ms (with 106 µs of Gumbel sampling) against mist's 3.26 ms, so mist decodes faster. Its delta-rule decode kernel takes 70.7 µs against mist's 47.2 µs, while its q|k|v|z GEMM is faster (12.8 against 17.0 µs) and its convolution update too (3.7 against 8.6 µs). The gap is prefill: about 22 ms per 2,000-token iteration against mist's 27 ms (`logs/timeline-c64-08b.txt`).
    - In mist's 2,017-token prefill step, the delta-net kernels took 7.6 of 27 ms: chunked delta rule 176 µs, coefficients 111 µs, convolution 133 µs per layer. vLLM's `FullyFusedDeltaRuleSm120` plus its convolution take about 70 µs.
    - The coefficient and convolution grids were sized for the worst case (sequences × the chunks one sequence could hold): 193,648 coefficient blocks for about 4,800 chunks with work, and 1,688 × 6 convolution blocks for about 80 token chunks. A two-point fit (27B 897-token and 0.8B 2,017-token steps) gives 0.3 ns per empty block, about 58 of the 111 µs.
    - The round builder now lists the chunks of each segment (`NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients::chunks_of_segment`, `CausalConvolveChannels::token_chunks_of_segment`, elements `SegmentChunk { sequence, chunk_of_segment }` from the new crate `mist_segment_chunk`). It uploads them with the step metadata (`CudaStepMetadataRegions::{delta_rule_chunks, convolution_token_chunks}`), as the attention query tiles are. The kernels launch one block per entry (`ForwardPassCounts::{delta_rule_chunks, convolution_token_chunks}`, capacity the token budget, since every chunk holds a token) and trap on an entry outside its sequence.
    - The same chunks run with the same arithmetic, so 80 generations of each of the 0.8B, 35B and 27B are byte-identical (`logs/identity-*-compact.json`).
    - Host (`logs/bench-compact-chunks.log`): 0.8B 620 / 4,348 / 11,388 / 15,358 → 617 / 4,339 / 11,423 / 15,719, c = 8 prefill run 1.132 → 1.110 s; 35B 229 / 1,113 / 2,503 / 3,506 → 229 / 1,114 / 2,500 / 3,550; 27B unchanged within noise.
    - Remaining prefill gap: the 8-token chunk recurrence. A long prompt runs its chunks sequentially (16 per 128-token prompt), and the chunk size was chosen against 4 and 16 tokens. vLLM's chunked kernel uses tensor cores over 64-token chunks. A tensor-core form of the same exact chunk arithmetic is the lever (decision 2a).
    - Blind naming round 119: `SegmentChunk { sequence, chunk_of_segment }` (the ordinal counts from the segment's first chunk, not from position 0), `SegmentChunks`, `ensure_region_holds_chunk_count`.
  - Warp-specialized prefill tiles, 2026-12-01:
    - Nsight on the 27B's FP8 q|k|v|z row grid (1,024 tokens, 128 × 128 tiles, `logs/ncu-fp8-row-grid-main.ncu-rep`): 725 µs at 54.5% SM throughput. All eight warps staged a chunk, met at a block barrier, then multiplied it, so the tensor pipe idled while copies landed. Three swizzled buffers alone gave 701 µs (`logs/ncu-fp8-row-grid-stages.ncu-rep`, `logs/row-grid-three-swizzled-stages.diff`), and in the lockstep form deeper row-grid pipelines had lost 3–5% at c = 64 (section 10).
    - Each row-grid block now has a ninth warp (`MMA_ROW_GRID_TILE_STAGING_WARPS`, 288 threads) that only stages chunks (`stage_row_grid_chunks`). Its `cp.async` copies arrive on a per-buffer mbarrier when they land (CUTLASS `cpasync_barrier_arrive_noinc` and `ClusterBarrier`, `buffer_filled_barriers`). The eight MMA warps (`accumulate_staged_row_grid_chunks`) wait on that barrier and give the buffer back through a second one (`buffer_released_barriers`). No block barrier runs inside the chunk loop. Staged rows are exactly 128 bytes, with each 16-byte vector's slot XOR-swizzled by its row (`RowXorSwizzledVectorPlacement`) instead of a padding vector, which keeps `ldmatrix` conflict-free.
    - Buffers: 3 for the BF16 and FP8 tiles (`MMA_BF16_AND_FP8_ROW_GRID_TILE_CHUNK_BUFFERS`; the most that fit the RTX 5090's 99 KiB of shared memory per block for the FP8 128 × 128 tile, since 4 need 131,136 bytes; 2 measured 618 µs against 613 µs, `logs/ncu-fp8-row-grid-specialized-2.ncu-rep`) and 2 for the NVFP4 tile (`MMA_NVFP4_ROW_GRID_TILE_CHUNK_BUFFERS`; a third would exceed the limit with the block scales).
    - Nsight (`logs/ncu-fp8-row-grid-specialized.ncu-rep`): 725 → 613 µs, SM throughput 54.5 → 66.7%. The warps' top stall is now the tensor pipe itself (6.6 of 13.5 cycles between issues). The SMs are active 86% of the elapsed cycles: 1,024 blocks at one per SM (167 registers × 288 threads, 98 KB of staging) make 6.02 waves, so a seventh wave holds 4 blocks. Within the active cycles the throughput is about 78%. Wave quantization is the next lever for this shape.
    - The arithmetic is unchanged, so 80 generations of each of the 0.8B, 35B and 27B are byte-identical (`logs/identity-*-specialized.json`). The kernel suite passes unchanged.
    - Host (`logs/bench-specialized-row-grid.log`): 0.8B 617 / 4,339 / 11,423 / 15,719 → 618 / 4,374 / 11,750 / 16,562, c = 8 prefill run 1.110 → 0.991 s; 35B 229 / 1,114 / 2,500 / 3,550 → 229 / 1,118 / 2,521 / 3,599, c = 8 prefill run 3.93 → 3.70 s; 27B 64 / 437 / 1,049 / 951 → 64 / 441 / 1,064 / 966, prefill p50 553 → 520 ms, c = 8 prefill run 11.46 → 10.51 s.
    - Blind naming rounds 120–121. Producer/consumer became staging/MMA warps. The barriers are named by buffer, since they are indexed by buffer, not by chunk. The placement policies and `ChunkVectorCoordinate` were renamed: the first names read as containers. `participant` became `copying_thread_index`. The unqualified `MMA_ROW_GRID_TILE_CHUNK_BUFFERS` became `MMA_BF16_AND_FP8_…`, once NVFP4 had its own count. `multiply_staged_…` became `accumulate_staged_…`: "multiply-staged" parses as an adverb.
  - Vector SwiGLU, 2026-12-01:
    - Against vLLM's 27B trace, a 897-token prefill step spent 6.6 ms in `swiglu_rows` (102.6 µs per call). vLLM's fused SiLU-and-NVFP4 kernel takes 16.1 µs per call at 770 tokens (`logs/timeline-c8-27b-fp8split.txt`, `logs/vllm-trace-27b/`). The kernel loaded and stored one BF16 element per thread.
    - `swiglu_rows` now moves one 16-byte vector per thread (`BF16_ELEMENTS_PER_VECTOR_LOAD`, written by the build script from the vector-load bytes). The launch validates whole vectors: `SwigluRowsColumnCountNotWholeVectors`, and `SwigluRowsArgumentNotVectorAligned` via `TokenRowColumns::admits_vector_loads`. Every catalogued model's intermediate width is a multiple of 8.
    - With 1,024-thread blocks, the 0.8B's decode SwiGLU went from 1.20 to 1.66 µs per call: 8 rows made 8 blocks, each thread computing 8 sigmoids on 8 SMs. Blocks now hold one warp per SM scheduler (`FixedLaunchShape::blocks_of_one_warp_per_scheduler`; 4 schedulers per SM, CUDA C++ Programming Guide 12.9 §17.10.1, compute capability 12.0), which spreads a row over 4 blocks: 1.43 µs.
    - `sigmoid` computed both `1 / (1 + e)` and `e / (1 + e)` and selected one. It now selects the numerator and divides once. That is the same correctly rounded division of the same operands, so it is bit-identical for every input, including infinities and NaN. Decode SwiGLU is now 1.13 µs (the old kernel 1.20). Gated RMS norm, the sigmoid gate and the convolution (which use it) are 4–9% faster per call (`logs/timeline-c8-08b-swiglu-*.txt`).
    - 80 generations of each of the 0.8B, 35B and 27B are byte-identical (`logs/identity-*-swiglu.json`). The reference test runs 8,200 columns, so the last block is partial.
    - Host (`logs/bench-vector-swiglu.log`, run `vector-swiglu-2`): 0.8B 618 / 4,374 / 11,750 / 16,562 → 620 / 4,375 / 11,755 / 16,680, c = 8 prefill run 0.991 → 0.979 s; 35B 229 / 1,118 / 2,521 / 3,599 → 230 / 1,121 / 2,534 / 3,612; 27B 64 / 441 / 1,064 / 966 → 64 / 442 / 1,076 / 973, prefill p50 520 → 512 ms, c = 8 prefill run 10.51 → 10.23 s.
    - Blind naming round 122 renamed: the launch shape takes a thread count (`blocks_of_one_warp_per_scheduler`, not `channel_blocks_…`); `columns_per_vector` (`vector_columns` read as a count of vectors); "argument" in both the variant and its field; `RowSegment` in the kernel ("column vector" means a matrix column).
    - Where the 35B and 27B gaps are now (traces of 2026-12-01):
      - 35B at c = 32: decode steps are even (11.35 ms against mist's 11.54), but vLLM's 2,000-token prefill iteration is about 60 ms against mist's 87. The prefill alone predicts the 0.95 ratio. Per 2,000-token step, mist against vLLM: NVFP4 experts 29.2 against 13.1 ms (expert tiles are 32 rows tall, so each expert's weights are read once per row tile, about twice per layer at about 62 rows per expert); BF16 q|k|v|z 22.0 against 13.7 ms; delta rule 9 against 2.5–3 ms; output projection 7.8 against 4.6 ms; convolution 3.8 against 1.3 ms.
      - 27B at c = 8: per decode step, NVFP4 gate/up +0.31 ms (71.4 µs against 65.8 µs per call: 2,176 blocks at two per SM make 6.4 waves), the norm and quantization kernels +0.27 ms (the fused add-norm-NVFP4 kernel 5.35 µs against vLLM's 2.32 µs), the delta-rule chain +0.24 ms, beta/decay +0.17 ms. mist's down, out and q|k|v|z projections are faster than vLLM's (−0.57 ms). Prefill per token: NVFP4 GEMMs 45 against 32 µs, FP8 GEMMs about 67 against 53 µs, delta rule 10.5 against 3.8 µs, convolution 4.9 against 1.2 µs, and the beta/decay projection 3.0 against 0.6 µs (a 64 × 64 row grid gives 30 blocks for 96 output columns).
  - Register-resident norms, 2026-12-01:
    - Nsight with dense warp sampling (`--warp-sampling-interval 0`, `logs/ncu-norm-nvfp4-old.ncu-rep`) put 61% of the fused add-norm-NVFP4 kernel's stall samples on the first use of a global load. Its column loops loaded, computed and stored one column per iteration. A store to the sum or normalized row may alias the next iteration's load, so a 5,120-column row made 5 serial round trips per pass, and the NVFP4 pass reloaded the normalized row after a block barrier.
    - `add_rms_norm_row_of_block<ColumnsPerThread>` now issues all of a thread's scale, residual and branch loads, then computes, stores and accumulates. It returns the normalized columns in registers (`ThreadNormalizedColumns`). The FP8 kernel takes the row maximum and the codes from them.
    - The NVFP4 kernel quantizes from registers: the 16 consecutive columns of a block sit in a half-warp. `nvfp4_block_absolute_maximum_of_half_warp` reduces the block's absolute maximum with `fmaxf` shuffles, each lane starting from `fmaxf(0, |x|)`, which is exact and order-independent. Even lanes pack their own code and their neighbour's with the same conversion as before. The block-scale formula is one function, `nvfp4_block_scale`, shared with the separate quantization kernel.
    - The thread mapping and the sum-of-squares order are unchanged, so every output is bit-identical. 80 generations of each of the 0.8B, 35B and 27B are byte-identical (`logs/identity-*-norms.json`).
    - A fixed 5-column unrolled body made the 0.8B's 1,024-column norm slower (1.67 → 1.82 µs), so `dispatch_on_columns_per_thread` runs the body unrolled for the row's actual columns per thread, from 1 to `ADD_RMS_NORM_MAX_COLUMNS_PER_THREAD` (5: the widest catalogued hidden row is the 27B's 5,120, at 1,024 threads). Wider rows are rejected (`AddRmsNormRowsColumnsPastBlockCapacity`). Loading the scales before the dependency sync was tried: the compiler moves the wait above them, and placing them after it measured 2.02 µs.
    - Per call, at c = 8 (`logs/timeline-c8-27b-norms-c.txt`, `logs/timeline-c8-08b-norms-c.txt`): 27B FP8 6.05 → 3.76 µs, NVFP4 5.35 → 3.96 µs; 0.8B add-and-norm 1.67 → 1.45 µs.
    - Host (`logs/bench-register-norms.log`, run `register-norms-2`): 0.8B 620 / 4,375 / 11,755 / 16,680 → 625 / 4,411 / 11,817 / 16,794; 35B 230 / 1,121 / 2,534 / 3,612 → 232 / 1,124 / 2,535 / 3,620; 27B 64 / 442 / 1,076 / 973 → 65 / 447 / 1,083 / 979, prefill p50 512 → 506 ms.
    - Blind naming round 123: "max" added to the columns-per-thread constant (it is a bound, not the count of every launch); "block capacity" instead of "thread capacity"; `thread_column_at_stride(stride)` (a "column of thread" parameter read as an absolute column); `dispatch_on_columns_per_thread` (`with_…` read as a builder); `ThreadNormalizedColumns { values }`; `…_of_half_warp`; `warp_sums_of_squares` and `warp_absolute_maxima`; `Nvfp4RowQuantization` (an "output" struct held the read-only global scale).
    - The other row kernels (`quantize_fp8_e4m3_token_rows`, 3.07 µs × 72 calls per 27B step; `gated_rms_norm_rows`; `quantize_nvfp4_token_rows`) have the same load-then-store loops. FP8 token quantization takes a maximum, which is order-independent, so it can also move to vector loads.
  - Paired beta/decay projection, 2026-12-01:
    - The 27B's beta and decay projections are BF16 (96 output columns, beta then decay) while its q|k|v|z are FP8. They ran as a separate BF16 launch: 9.2 µs per decode call on 6 blocks (16 columns each), 48 calls per step (0.44 ms), and a 64 × 64 row grid of 30 blocks in prefill (55.6 µs per call at 897 rows). vLLM's split-K BF16 GEMM takes 3.5 + 2.2 µs.
    - `PairedFp8E4m3AndBf16Projections { fp8_e4m3, bf16: PairedBf16Projection }` runs both in one launch (`paired_fp8_e4m3_and_bf16_projections_mma_{short,tall,row_grid}_tiles`). The first grid columns compute BF16 tiles and the rest FP8 tiles, each block through the existing tile code at an explicit `ProjectionTileIndex` (`project_mma_tile_at`, `project_fp8_e4m3_rows_on_tensor_cores_at`). The BF16 tiles start in the first wave and finish under the FP8 tiles. Both halves share the tile kind chosen by row count; the row grid pairs the FP8 128 × 128 tile with a BF16 128 × 128 one (`Bf16MmaLargeRowGridTileShape`). Staging is dynamic shared memory with one view per shape.
    - The BF16 half validates through `LinearRows` with its own buffer names (`PAIRED_BF16_PROJECTION_KERNEL`). The FP8 half's buffer checks take their names as an argument (`validate_buffers_reported_as(Fp8E4m3SplitOutputBufferNames)`), so errors name the paired launch.
    - Each tile computes exactly as in its own kernel. `paired_fp8_e4m3_and_bf16_projections_equal_their_separate_launches_bit_for_bit` compares both halves with the separate launches at 5, 40 and 150 rows (short, tall and row-grid tiles). 80 generations of each of the 27B, 0.8B and 35B are byte-identical (`logs/identity-*-betadecay.json`).
    - The FP8 layout with FP8 beta/decay (separate gate projections) used to share a call site with the BF16 case and now has its own branch. `fp8_model_whose_beta_and_decay_are_fp8_has_identical_logits_alone_and_batched_with_another_sequence` runs it.
    - Host (`logs/bench-beta-decay-blocks.log`): 27B 65 / 447 / 1,083 / 979 → 67 / 458 / 1,100 / 979, prefill p50 506 → 497 ms, c = 8 prefill run 10.18 → 10.03 s. The 0.8B and 35B kernels compile to identical SASS (`cuobjdump` diff of the BF16 tiles), and their runs moved within ±1.7% of noise.
    - Blind naming rounds 124–125: "And" in the first names read as one mixed-precision GEMM, so the launch became "paired" projections (plural). "Buffer arguments" became buffer names. `ensure_buffers` became `validate_buffers_reported_as` ("ensure" reads as allocating). The grid helper is now `fp8_e4m3_tile_columns_then_bf16_columns`.
  - Row-grid expert tiles, 2026-12-01:
    - In a 2,048-token 35B prefill, the gathering gate/up expert tiles took 485 µs per call and down 282 µs (40 layers each). Against vLLM's grouped GEMM that is about 16 ms per step, most of the 35B c = 32 gap. Nsight (`logs/ncu-expert-prefill.ncu-rep`): L1 at 85%, DRAM 33%, SM 24%, 222 registers and one block per SM. Each of the 8 warps loaded all 32 rows' input fragments from global memory itself.
    - The expert tile is now a row-grid tile of the same dimensions (32 rows × 128 columns: 8 MMA warps of 16 columns plus the staging warp, `Nvfp4ExpertTileShape`). It reuses the existing expert tile list and the canonical chain order. The staging warp copies each chunk of inputs and weights into shared memory once per block. `stage_rows_of_chunk_from_gathered_rows` and `stage_block_scale_rows_of_chunk_from_gathered_rows` take a row-address functor, so the gathering variant stages token rows through the grouped-row index. `project_nvfp4_row_grid_tile_of_gathered_input_rows` is now the core of the dense NVFP4 row grid as well, and the per-expert accumulator scale is applied in the store.
    - It beats the decode kernel at every concurrency (c = 32: gathering 103.7 → 77.5 µs, plain 44.0 → 40.1 µs), so it replaces the decode kernel under the same kernel names.
    - Buffers: 2 (`NVFP4_EXPERT_TILE_CHUNK_BUFFERS`). Three need 67 KB of staging, which leaves one block per SM: prefill gate/up 238 → 330 µs and down 162 → 241 µs (`logs/timeline-*-35b-experts-{2,3}.txt`).
    - Per call in a 2,048-token prefill (`logs/timeline-prefill-35b*.txt`): gate/up 485 → 238 µs, down 282 → 162 µs. The tiles compute exactly as the tensor-core emulation: the existing expert tests pass unchanged, and `nvfp4_expert_tiles_over_more_input_chunks_than_buffers_equal_their_tensor_core_emulation` adds 3 chunks for 2 buffers, with full and partial tiles, in both input forms. 80 generations of each of the 35B, 27B and 0.8B are byte-identical (`logs/identity-*-experts.json`).
    - Host (`logs/bench-expert-row-grid.log`): 35B 231 / 1,123 / 2,540 / 3,605 → 235 / 1,190 / 2,855 / 4,023, prefill p50 164 → 148 ms, c = 8 prefill run 3.69 → 3.16 s; 27B and 0.8B unchanged within noise.
    - The staging callbacks of the row-grid driver now take one `RowGridChunkCopy { chunk_first_input_column, buffer_index, copying_lane }` (clang-tidy flagged three adjacent integers).
    - Blind naming round 126: the expert tile's warp counts became `nvfp4_expert_tile_mma_warps` and `nvfp4_expert_tile_warps_with_staging` ("block warps" and "warps per block" read the same); "from row starts" became "from gathered rows" with `row_address_of` functors ("row start" read as a first-row index); the test names "more input chunks than buffers".
  - Coefficient prefetch and vector FP8 quantization, 2026-12-01:
    - The chunk coefficient kernel worked through a query-key head's value heads one at a time (3 on the 27B). Each one loaded the open-chunk decays, waited at a barrier, had one thread sum the token gates loaded from global memory, then waited again. Now one thread per pair of a value head and a chunk row loads the decays and gates into shared memory before the normalization barrier. Each value head's decays are accumulated by its own thread (`accumulate_log_decays_since_chunk_start`), and all coefficients are written after one barrier. The sums keep their order, so the results are bit-identical. At most a warp's worth of value heads can share a query-key head (`…ValueHeadsPerQueryKeyHeadPastBlockCapacity`; the largest catalogued group is the 27B's 3). Per call at 27B c = 8: 6.42 → 5.41 µs.
    - `quantize_fp8_e4m3_token_rows` loads 16-byte vectors into registers (at most `FP8_E4M3_TOKEN_QUANTIZATION_MAX_INPUT_VECTORS_PER_THREAD` = 3, from the 27B's 17,408-column MLP rows over 1,024 threads), takes the maximum, and stores 8-byte code vectors. The maximum does not depend on order, so the codes are bit-identical. The launch rejects column counts that are not whole vectors, rows wider than a thread block holds, and unaligned arguments. The host-emulation test's width changed from 1,500 to 1,504 columns, the nearest whole number of vectors; its cases are unchanged. Per call at 27B c = 8: 3.17 → 2.06 µs (72 calls per step).
    - The per-thread dispatch shared with the add-and-norm kernels moved to `thread_strides.cuh` (`dispatch_on_strides_per_thread`, `thread_item_at_stride`).
    - 80 generations of each of the 27B, 35B and 0.8B are byte-identical (`logs/identity-*-coef.json`, `logs/identity-*-fp8quant.json`). Host (`logs/bench-coef-fp8quant.log`): 27B 67 / 461 / 1,104 / 981 (was 67 / 458 / 1,101 / 977); the 35B and 0.8B moved within noise.
    - Blind naming round 127: "capacity" for limits that come from the block; `ValueHeadInGroupChunkRow` (`group_head` read as the query-key head); `accumulate_…` (`sum_…` read as one total); input and code vectors instead of segments; "thread block" where FP8 "block" means scaling blocks.
  - SwiGLU and NVFP4 quantization in one launch, 2026-12-01:
    - On the 27B's 56 NVFP4 MLP layers, SwiGLU wrote BF16 rows that `quantize_nvfp4_token_rows` read straight back: 1.73 + 1.94 µs per layer at c = 8, both mostly fixed launch cost.
    - `swiglu_and_quantize_nvfp4_rows` gives each thread one 16-column NVFP4 block: it loads the block's gate and up columns, applies SwiGLU with its BF16 rounding (`swiglu`, now shared with `swiglu_rows`) and quantizes the values in registers (`quantize_nvfp4_block_values`, which `quantize_nvfp4_block` now calls after its load). The codes and scales are bit-identical to the two launches: the test compares them, including an all-zero row, and fails when gate and up are swapped.
    - The backend launches it when the down projection is NVFP4 and hands the quantized rows to `project_nvfp4_quantized_rows`; BF16 and FP8 down projections keep the SwiGLU launch. The NVFP4 path writes no BF16 copy of the SwiGLU rows.
    - The NVFP4 output-buffer checks shared by the quantization kernels moved into `Nvfp4RowBlocks` (block count, packed-code and block-scale sizes).
    - Per call 2.28 µs (`logs/timeline-c8-27b-swiglu-nvfp4.txt`). 80 generations of each of the 27B, 35B and 0.8B are byte-identical (`logs/identity-*-swiglu-nvfp4.json`). Host (`logs/bench-swiglu-nvfp4.log`): 27B 67 / 463 / 1,112 / 985 (was 67 / 461 / 1,104 / 981), prefill p50 496 → 492 ms, c = 8 prefill run 10.05 → 9.92 s.
    - Nsight Compute the same day (`logs/ncu-nvfp4-c8.ncu-rep`): the 27B's gate/up short tile reads exactly its 100.3 MB of codes and scales, at 1.52 TB/s (86% of DRAM peak), while DRAM also writes back 5.2 MB of earlier kernels' dirty lines. The 27B c = 8 step is GPU-bound: 16.2 ms of kernels, about 20 µs of gaps between steps.
    - Blind naming round 128: `down_layout` (a bare `down` beside `down_weight` and `output_rows` read as a buffer), `load_block_elements` (block "inputs" read as the values to quantize, so gate values could skip SwiGLU), `quantize_nvfp4_block_values` (values in registers against `quantize_nvfp4_block`'s pointer).
  - Grouped SwiGLU and NVFP4 quantization in one launch, 2026-12-01:
    - The 35B's 40 expert layers ran `swiglu_rows` over every assignment row and then `quantize_nvfp4_grouped_rows` per expert tile. `swiglu_and_quantize_nvfp4_grouped_rows` replaces both: it reads each tile's expert, applies SwiGLU to the gate and up columns of the tile's grouped rows and quantizes them with that expert's down-input global scale. The removed kernel had no other caller, and the expert SwiGLU workspace region (BF16 rows for 2,048 tokens × 9 experts) is gone: the 35B plan holds 5,292 KV pages instead of 5,278.
    - The dense and grouped kernels share `swiglu_nvfp4_block.cuh` (`GateAndUpColumns`, `swiglu_block_values`).
    - Launch shape: one 1,024-thread block per tile was slower than the two launches at c = 32 (3.88 against 1.48 + 1.96 µs), because the shared expert's tile holds all 32 rows of the step and one SM streamed it; 8-row blocks were slower still (5.57 µs, the same tile in four passes). Splitting each tile across grid y in 128-thread blocks (`thread_per_expert_tile_nvfp4_block_in_blocks_of_one_warp_per_scheduler`) spreads a full tile over 8 SMs: 2.48 µs at c = 32, 2.08 µs at c = 1, 17.7 µs in a 2,048-token prefill (was 16.7 + 7.9). Issuing the tile metadata loads before the tile-count check measured the same and was dropped.
    - Same-session A/B against `main` (`logs/timeline-*-35b-ab-*.txt`): step wall at c = 32 5,120 → 5,111 µs, at c = 1 2,159 → 2,145 µs, 2,048-token prefill step 81.94 → 81.76 ms. Host (`logs/bench-grouped-swiglu.log`, both runs back to back): 35B 234 / 1,190 / 2,848 / 4,001 → 236 / 1,192 / 2,849 / 4,018, prefill p50 148.3 → 147.3 ms, c = 8 prefill run 3.19 → 3.16 s. 80 generations of each of the 35B, 27B and 0.8B are byte-identical.
    - Tests: the fused codes and scales equal the GPU SwiGLU rows quantized on the host with each row's expert scale (swapping gate and up fails it); unaligned gate, up and code arguments are rejected. The expert projection tests now upload host-quantized grouped inputs instead of running the removed kernel.
    - Blind naming round 129: `thread_per_expert_tile_nvfp4_block_in_blocks_of_one_warp_per_scheduler` (without the mapping, a caller could pass a column count for a per-element kernel and launch 16 times too few threads), `expert_down_input_global_scales` (the gate/up scales would fit "expert input"), `GateAndUpColumns` (`SwigluColumns` read as the output), `fused_and_unfused_quantized_rows` (the reference runs SwiGLU on the GPU).
  - One metadata copy per round, 2026-12-01:
    - Gaps between kernels, per step at c = 8 (`logs/timeline-c8-*.txt`): the 0.8B spent 52 µs between its eleven blocking metadata copies (5.2 µs each) out of a 1.9 ms step, plus 26 µs of host work between the logits readout and the next upload; the 27B spent 54 + 28 µs and the 35B at c = 32 86 + 55 µs. Everything else between kernels sums to a few µs.
    - The memory layout now places the eleven metadata regions back to back and records their span (`CudaStepMetadataRegions.span`, 93 KB at the 2,048-token budget); the backend writes each round's arrays into one reused host buffer at their regions' offsets (`write_metadata_region`, which rejects arrays longer than their region) and uploads the span with one copy. Unused tails hold stale values, as they did on the device before; kernels read only the round's counts.
    - The copy takes 14.4 µs (pageable host memory); the eleven copies and their gaps took about 58 µs. A pinned host buffer would take it to about 4 µs.
    - 80 generations of each of the 0.8B, 35B and 27B are byte-identical (`logs/identity-*-metadata-block.json`). Host, back to back with `main` (`logs/bench-metadata-block.log`): 0.8B 624 / 4,406 / 11,761 / 16,643 → 636 / 4,477 / 11,937 / 16,714, prefill p50 56.5 → 55.9 ms, c = 8 prefill run 0.972 → 0.959 s.
    - Blind naming round 130: `CudaStepMetadataRegions.span` and `step_metadata_bytes` ("block" read as a block table or a per-thread-block array of the same region type), `StepMetadataRegionPastItsSpan`, `StepMetadataSpanByteCountExceedsU32` (the unit stated); the region offset is now a checked subtraction with its own error (`StepMetadataRegionBeforeItsSpan`) instead of saturating, and `StepMetadataPastItsRegion` names the region's offset.
  - Nsight Compute profiles, 2026-11-30 (`logs/ncu-*.ncu-rep`):
    - The 27B's NVFP4 and FP8 short tiles at c = 8 run at 71–87% of DRAM, with L2 tag requests at 36–43%. They are DRAM-bound, so the request-size fix does not apply.
    - Decode attention at c = 64 stalls on barriers (10.5 of 25 cycles per instruction); DRAM and L2 are at 25%.
    - The coalesced tall tile is limited by L2 sectors (59%, the activation re-reads), DRAM at 42%, two blocks per SM.
    - Nsight's kernel replay caught only single-token rounds of the 35B expert tiles, so they were measured with CUPTI instead: gate/up and down at about 92% of DRAM for the experts a c = 64 step touches.
  - Rules audit of `ff489e1..efb7c2f` (the coalesced tall tiles, the router family, TODO.md):
    - The changed Rust and CUDA files have no comments, suppressions, TODO notes, sleeps, mocks, `unwrap`, `expect` or panics, and no tuple signatures. No value is inferred from the block size; the tall tile reads only its warp index and its shape's constants.
    - One judgment call: the tall tile re-evaluates `staged_row_source`, a staged row's clamped global row pointer, for every batch of k groups.
      - The mapping is defined once, in that function.
      - Holding the 12 per-lane pointers in registers would add 24 registers and take the kernel past the 128 that allow two blocks per SM.
      - So it is recorded as address recomputation under the register budget, not as the same data derived twice.
  - Goal 6 evidence (gate 138):
    - The trial harness runs every catalogued model, and all passed: clef-flash 18/18, decision-2.0-eos-0.8b 18/18, decision-2.0-kai-0.6b 18/18, kev-0.8b 26/26, qwen3.5-0.8b 96/96, qwen3.6-35b-a3b 14/14, qwen3.8-27b 40/40.
    - Checkpoint provisioning and loading run in `ModelTrialPlan::provisioned_checkpoint` before the trials, and each trial's timer starts inside the trial (`model_trial_plan.rs`), so loading is never timed.
    - `qwen3.5-0.9b` appears only as the name of the unsupported-model test.
  - Goal 10: the user decided that testing on Linux verifies macOS ("Linux testing suffices", 2026-11-30). Every gate builds and tests the default (non-CUDA) configuration, which macOS would use, with full coverage; it compiles no Linux-only code.
  - Rules audit of every line added since `44cf38d`: no comments, suppressions, TODO notes, regular expressions, tuple signatures, `unsafe` outside the two FFI crates, sleeps or mocks; every `unwrap`/`expect` sits in a test module; no new external dependency.
  - macOS: the default configuration compiles no Linux-only code (the kernel build script and the SIGINT trial are gated to Linux and CUDA) and includes no build-script output. `cargo tree --target aarch64-apple-darwin` resolves 341 third-party crates, none Linux- or CUDA-specific. Running it needs a Mac.
- 2026-11-28 22:55: the host powered off again under sustained 600 W GPU draw (telemetry). The PSU trips; a 540 W board power cap is persisted in `/etc/nixos/configuration.nix` (`systemd.services.nvidia-power-limit`, after `nvidia-persistenced`; backup `configuration.nix.bak-gpu-power-limit`). Validated by full-load benchmarks since: the draw holds at 540 W (brief 552 W transients), 74–76 °C. Measured cost: 0.8B c=64 7,687 at 600 W, 7,294 at 500 W, 6,986 at 450 W; c=1 unchanged.
- 2026-11-28 ~22:15: the host powered off abruptly while mist `ac92979` was benchmarking Qwen3.6-35B-A3B. The journal ends with no OOM, MCE, thermal or GPU error, which points at power rather than memory. OOM guards were added to `/etc/nixos/configuration.nix` at the user's request (backup `configuration.nix.bak-oom-guards`): systemd-oomd on the root, system (Docker) and user slices at 60% memory pressure for 10 s and 25% swap used, earlyoom at 5% available RAM regardless of swap, `vm.swappiness = 10`. `/tmp` is cleaned at boot, so session tooling, worktrees and build directories now live in `~/workspace/intentee/bench/claude-session/`; benchmarks log GPU power, temperature and memory to `logs/gpu-telemetry.csv` there.
- vLLM reference numbers (same image, client and host, 2026-11-28): Qwen3.6-35B-A3B `--max-model-len 32768`: 200.5 / 1,041 / 2,672 / 3,065 tok/s at c = 1 / 8 / 32 / 64; Qwen3.8-27B `--max-model-len 32768 --max-num-seqs 135`: 66.1 / 456.5 / 679.1 / 678.8. llama.cpp `b1b770d` builds as `~/workspace/intentee/bench/llama.cpp-b1b770d/build/bin/llama-server` (UI assets disabled); GGUFs with verified hashes in `~/workspace/intentee/bench/gguf/` (unsloth Qwen3.5-0.8B BF16, Qwen3.6-35B-A3B UD-Q4_K_M, Qwen3.8-27B UD-Q4_K_M).

## 0. Start here

**State of the repository**
- `main` was at `44cf38d` at the handoff, gated (gate 101) and pushed. The weekend session fast-forwards `main` to `handoff-2026-11-28` after a passing gate and continues on `main`.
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

## Project purpose (from the user's original brief, 2026-11-25)

**Why mist exists.** Working with `llama-cpp-bindings` and `paddler` was painful, because llama.cpp changes constantly and is much slower than vLLM. The user needs only a few models (Qwen and decision models) and wants a custom engine, optimized for specific hardware and models, with a stable API. mist replaces both llama.cpp (the engine) and paddler (the serving layer), and carries over none of their patterns.

**What it must be:**
- Purely Rust on the host. CUDA C++ is allowed only for kernels (later Metal Shading Language). Python is never acceptable, including tooling.
- A closed set of models: Qwen 3.5 and Qwen 3.8, plus the decision models OpenJev, Kev, Clef and Decision-2.0, which use Qwen backbones. Custom grammars and decision models are used extensively.
- Backends are cargo-feature plugins: CUDA first (RTX 5090), then Metal, then CPU.
- Fast by default, at least as fast as vLLM on an RTX 5090, optimizing for throughput: the number of parallel requests served without significant per-request degradation.
- Deterministic capacity: the maximum resources and requests are computable ahead of time, so the engine is easy to scale up and down, on AWS for example.
- Deterministic, valid output: bit-exact batch invariance; tool calls and structured output are validated.
- Strict: any ambiguity is a hard, typed error.
- No user-end configuration: only the model and the listen address.
- A Heisenberg-clean codebase with 100% coverage, checked continuously rather than as a last step.
- Specs in the Heisenberg style, as rules in `.claude/rules`. They are not linked to tests and nothing generates code from them.
- Architectures, models, heads and devices are pluggable, each its own crate, modelled as objects rather than constants or config files.
- Hugging Face is the only weight source: hf-hub's shared cache is reused and never re-verified.
- Every name passes a blind adversarial review.
- Opinionated where that removes ambiguity. The project "is really important and will help a lot of people", so quality comes first.

The full original plan (architecture, milestones M0–M10, fixed decisions, kernel and performance strategy, stability, capacity and benchmark design, crate naming history) is reproduced verbatim in **Appendix A**.

## 1. Every instruction the user typed, verbatim and in order

Extracted from the session transcript: slash-command arguments (`/discuss`, `/plan`, `/goal`) and typed messages. System messages and hook feedback are left out.

**2026-11-25 16:59 UTC**

> `/discuss` it is really painful for me to work with ~/workspace/intentee/llama-cpp-bindings and ~/workspace/intentee/paddler because of how much llama.cpp changes; plus llama.cpp itself is much slower than VLLM and others; i need to support just a few models (like qwen, or decision models); i want to create my own custom engine optimized for a really specific hardware and models with a stable API (you can take inspiration from llama.cpp, VLLM, and other open source projects); what options do I have?

**2026-11-25 17:23 UTC**

> `/discuss` i am leaning towards a custom engine that only supports a few speciufic models and works on both CPU, Metal, CUDA as plugins; it needs to be fast by default; i need to control the inference and supported models; python is never acceptable

**2026-11-25 17:23 UTC**

> `/discuss` i am leaning towards a custom engine that only supports a few speciufic models and works on both CPU, Metal, CUDA as plugins; it needs to be fast by default; i need to control the inference and supported models; python is never acceptable; it must be rust

**2026-11-25 17:23 UTC**

> `/discuss` i am leaning towards a custom engine that only supports a few speciufic models and works on both CPU, Metal, CUDA as plugins; it needs to be fast by default; i need to control the inference and supported models; python is never acceptable; it must be rust; i am optimizing for throughput (the number of requests in parallel it can handle without the performance degrading siginificantly)

**2026-11-25 17:25 UTC**

> i am looking for a general, performant  solution to the problem; backwards compatibility doest not matter to me

**2026-11-25 17:26 UTC**

> also I need to optimize for small models (anything that can fit into RTX 5090) if that helps

**2026-11-25 17:27 UTC**

> also i am using custom grammars, and decision models extensively

**2026-11-25 17:29 UTC**

> ignore my code; i only used it to illustrate the issues, but i need to move forward with something else, something better

**2026-11-25 17:29 UTC**

> its not even that, do not treat it as a list of requirements, my requirements are what i write in the session myself

**2026-11-25 17:50 UTC**

> `/plan` ok let us plan this, we need a custom purely rust solution, that needs to support qwen 3.5, qwen 3.8, and the decision models and other features I mentioned; it must be scalable, so the maximum amount of resources and requests it can support must be deterministic (so it must be easy to scale up/down on AWS for example); plus the codebase must be compatible with heisenberg linter rules; optimize for GPU from the start (you can use C++ for CUDA and such, or other low level stuff, that's fine); it must be at least as fast as VLLM on RTX 5090; it can be opinionated; backends can be compiled in (enabled by cargo features); by decision models i mean stuff like openjev, or something that uses qwen as a backbone

**2026-11-25 18:01 UTC**

> also i need proper specs, and specs conformance tests so the project is maintainable

**2026-11-25 18:13 UTC**

> also determinism, and valid output are exteremly imporatnt to me, so for example tool calls must be validated, configuration must be strict and so one; kind of same mentality that heisenberg checks, just apply it to the entire project

**2026-11-25 18:14 UTC**

> yes, any kind of ambiguity must be a hard error that needs to be corrected

**2026-11-25 18:17 UTC**

> also use heisenberg to validaet the codebase from time to time; do not leave it as a last step

**2026-11-25 18:21 UTC**

> `/plan` do not do that; remember i want to replace paddler and llama.cpp so do not carry over the existing bad patterns

**2026-11-25 18:33 UTC**

> do not add project requirements based on heisenberg etc; do not add metarequirements to specs, remove them

**2026-11-25 18:34 UTC**

> only use the heisenberg version installed locally

**2026-11-25 18:36 UTC**

> `/plan` can you rebuild specs as macro attributes instead? so the tests can point to specs they satisfy instead? I want to kind of reverse the order of responsibility here

**2026-11-25 18:39 UTC**

> you know what remove the code generator for specs; do it heisenberg style

**2026-11-25 18:40 UTC**

> do not link tests with specs, thats a wrong assumption

**2026-11-25 18:46 UTC**

> `/plan` i need you to rething this; architectures and models need to be transparent and pluggable, each represented by its own crates; divide the project into mroe semantic crates

**2026-11-25 18:47 UTC**

> so instead of defining constants, do this oop style with a proper architecture

**2026-11-25 18:47 UTC**

> i do not want to rely on config files at all either

**2026-11-25 18:47 UTC**

> the less configuration options the better (preferable no configurablilty at user-end)

**2026-11-25 19:05 UTC**

> remove everyrthing platform specific from makeifle, remove test  models , and cache paths

**2026-11-25 19:06 UTC**

> makefile cannot  be a part of domain logic, or a test harness

**2026-11-25 19:08 UTC**

> also if possible reuse the existing huggingface cache, and default to huggingface

**2026-11-25 19:09 UTC**

> i do not want mist to reimplement and kind of model downloads cache IF it is pointed towards huggingface; the point of huggingface client is to reuse cache between projects; do not go against that

**2026-11-25 19:10 UTC**

> do not double check what hugggingface client already does

**2026-11-25 19:10 UTC**

> `/plan` generally  model downloads must be decoupled from the remaining processes

**2026-11-25 19:11 UTC**

> only support loading from huggingface for now

**2026-11-25 19:33 UTC**

> `/plan` rename mist_architecture, mist_reference to something that objectively explains what the crate does; do blind test of the naming with adversarial agents first always

**2026-11-25 19:33 UTC**

> same for all the crates really

**2026-11-25 19:35 UTC**

> do the same for all the naming

**2026-11-25 20:30 UTC**

> try to never mock anything; instead try to move logic to a shared behavior crate instead (if possible)

**2026-11-25 20:31 UTC**

> yes, make sure there is zero duplication

**2026-11-25 21:17 UTC**

> `/plan` i do not want arbitrary slots

**2026-11-25 21:17 UTC**

> we need some objective measure

**2026-11-25 21:18 UTC**

> we need some objective measure, like something based on sequences maybe; suggest something also

**2026-11-25 21:29 UTC**

> i am going to take a nap, be back later; continue work as far as you can go, leave doubts and questions (if any) until the last moment, so you can do as much as possible until I return

**2026-11-25 21:46 UTC**

> `/plan` make sure there are zero string heuristics in the project, and especially there is nothing that digs into templates or python specifics, or templates, nor anything similar

**2026-11-26 12:15 UTC**

> do use tokio and serde_json in tests

**2026-11-26 12:15 UTC**

> i think you misunderstood the purpose behind heisenberg's rule

**2026-11-26 14:43 UTC**

> `/goal` 1. make sure the plan is implemented
> 2. make sure that all the entire project respects all the local, and global rules
> 3. make sure the entire project has 100% code coverage (according to heisenberg linter)
> 4. make sure that the same data is never computed more than once, or inferred more than once over the entire lifecycle (only applies to Intentee-owned code, never vendored code)
> 5. make sure that there are no string heuristics (or any kind of heuristics and guessing) in the project; everything must be logically inferred and deterministically testable
> 6. make sure that all the issues reported by heisenberg linter are correctly resolved

**2026-11-26 14:47 UTC**

> `/plan` when it comes to testing specific models you can take inspiration from how ~/workspace/intentee/llama-cpp-bindings do that; it implemented a custom harness to minimize model reloads and model-related tests download them and load them before timing a tests; we can create an improved version of that, mist-specific for certain tests that involve testing the same thing over multiple models, or loading models; that could also eliminate the model download/fetch as a separate step

**2026-11-26 14:48 UTC**

> i do not want you to model it on llama-cpp-bindings, you should only use the principle, but model something better

**2026-11-26 14:55 UTC**

> i do approve the plan

**2026-11-26 14:57 UTC**

> i do accept the plan

**2026-11-26 14:59 UTC**

> you can use 192.168.2.70 (you can ssh into that) if you need GPU (recreate same directory structure as on this PC) if you want to run something on unoccupied GPU

**2026-11-26 15:02 UTC**

> i mean through /etc/nixos

**2026-11-26 16:41 UTC**

> you can reboot 192.168.2.70; make sure everything you do will be of the utmost quality; please, the project you are working on is really important and will help a lot of people, so please do your best to keep it unambiguous, solid, well architected

**2026-11-26 16:55 UTC**

> do not modify heisenberg; you can only modify mist

**2026-11-26 16:56 UTC**

> i mean, sure you can update remote heisenberg to its latest version, but do not touch heisenberg's code itself

**2026-11-26 21:56 UTC**

> i mean, if something is ENTIRELY unused do not upload it to GPU, there is no point i guess

**2026-11-27 07:41 UTC**

> do reorganize them to be optimal, yes

**2026-11-27 09:07 UTC**

> build just on this host, i am making changes to the remote one

**2026-11-27 11:41 UTC**

> just make sure to pick solutions that are never ambiguous, that are always deterministic, treat any kind of ambiguity, guessing or heuristics as an issue

**2026-11-27 11:57 UTC**

> also the harness needs some fixes; killing the harness abruptly would orphan mist serve and lose its coverage profile.

**2026-11-27 11:59 UTC**

> Goal set: 1. make sure the plan is implemented
> 2. make sure that all the entire project respects all the local, and global rules
> 3. make sure the entire project has 100% code coverage (according to heisenberg linter)
> 4. make sure that the same data is never computed more than once, or inferred more than once over the entire lifecycle (only applies to Intentee-owned code, never vendored code)
> 5. make sure that there are no string heuristics (or any kind of heuristics and guessing) in the project; everything must be logically inferred and deterministically testable
> 6. make sure that every supported model is covered by automated tests (make sure that model loading time does not count towards the tests themselves - i do not want to test the host's IO)
> 7. make sure all the naming you introduced (structs, classes, functions, any item) is objectively understandable; do blind adversarial testing to confirm this
> 8. make sure there are no memory leaks or orphaned resources left (even in the case of failure) in the entire project
> 9. make sure that mist harness and tests do not spawn any binaries
> 10. make sure that all the issues reported by heisenberg linter are correctly resolved

**2026-11-27 12:01 UTC**

> Goal set: 1. make sure the plan is implemented
> 2. make sure that all the entire project respects all the local, and global rules
> 3. make sure the entire project has 100% code coverage (according to heisenberg linter)
> 4. make sure that the same data is never computed more than once, or inferred more than once over the entire lifecycle (only applies to Intentee-owned code, never vendored code)
> 5. make sure that there are no string heuristics (or any kind of heuristics and guessing) in the project; everything must be logically inferred and deterministically testable
> 6. make sure that every supported model is covered by automated tests (make sure that model loading time does not count towards the tests themselves - i do not want to test the host's IO)
> 7. make sure all the naming you introduced (structs, classes, functions, any item) is objectively understandable; do blind adversarial testing to confirm this
> 8. make sure there are no memory leaks or orphaned resources left (even in the case of failure) in the entire project
> 9. make sure that mist harness and tests do not spawn any binaries; the exception is testing `main`, and singnal handling (only if necessary)
> 10. make sure that all the issues reported by heisenberg linter are correctly resolved

**2026-11-27 12:10 UTC**

> `/goal` 1. make sure the plan is implemented
> 2. make sure that all the entire project respects all the local, and global rules
> 3. make sure the entire project has 100% code coverage (according to heisenberg linter)
> 4. make sure that the same data is never computed more than once, or inferred more than once over the entire lifecycle (only applies to Intentee-owned code, never vendored code)
> 5. make sure that there are no string heuristics (or any kind of heuristics and guessing) in the project; everything must be logically inferred and deterministically testable
> 6. make sure that every supported model is covered by automated tests (make sure that model loading time does not count towards the tests themselves - i do not want to test the host's IO)
> 7. make sure all the naming you introduced (structs, classes, functions, any item) is objectively understandable; do blind adversarial testing to confirm this
> 8. make sure there are no memory leaks or orphaned resources left (even in the case of failure) in the entire project
> 9. make sure that mist harness and tests do not spawn any binaries; the exception is testing `main`, and singnal handling (only if necessary)
> 10. mist must work on linux, and mac (but only test it in a current setup, so never cross-compile; if you are developing on linux only test on linux etc)
> 11. make sure that all the issues reported by heisenberg linter are correctly resolved

**2026-11-27 14:45 UTC**

> continue

**2026-11-27 14:49 UTC**

> can you repair it?

**2026-11-27 14:50 UTC**

> i will install claude-restore-dump myself

**2026-11-27 20:18 UTC**

> you do not need the repo, i installed it locally

**2026-11-27 20:18 UTC**

> nvm use the older version

**2026-11-28 00:43 UTC**

> 27B, 35B for sure work, you can use quantized versions

**2026-11-28 00:43 UTC**

> you can use both this host and 192.168.2.70

**2026-11-28 00:44 UTC**

> and do not ask me whether to continue, just continue

**2026-11-28 14:05 UTC**

> also remember, if you need unused PC you can ssh into 192.168.2.70 to do clean benchmarks

**2026-11-28 14:06 UTC**

> wait, i need to use THIS pc for something else; is there a way you can transfer all your in-progress work to 192.168.2.70 and continue there? just asking

**2026-11-28 14:07 UTC**

> nah, i need you to document and transfer everything, save it into TODO.md file in the repo and i will run a claude session there

**2026-11-28 14:07 UTC**

> i need you to document and transfer everything, save it into TODO.md file in the repo and i will run a claude session there; so option 2 I guesss

**2026-11-28 14:07 UTC**

> but make sure to document everything, the research, the principles, the plan, the goals, the progress etc

**2026-11-28 14:12 UTC**

> can you put mist in ~/workspace/intentee/mist? I do not want to spawn multiple projects; also point the mist repo there to the same origin, i want to keep both PCs more or less in sync

**2026-11-28 14:13 UTC**

> did you document everything? including the original plan, projects purpose etc?

**2026-11-28, weekend session on the benchmark host (in order)**

> /goal 1. make sure the plan is implemented 2. make sure that all the entire project respects all the local, and global rules 3. make sure the entire project has 100% code coverage (according to heisenberg linter) 4. make sure that the same data is never computed more than once, or inferred more than once over the entire lifecycle (only applies to Intentee-owned code, never vendored code) 5. make sure that there are no string heuristics (or any kind of heuristics and guessing) in the project; everything must be logically inferred and deterministically testable 6. make sure that every supported model is covered by automated tests (make sure that model loading time does not count towards the tests themselves - i do not want to test the host's IO) 7. make sure all the naming you introduced (structs, classes, functions, any item) is objectively understandable; do blind adversarial testing to confirm this 8. make sure there are no memory leaks or orphaned resources left (even in the case of failure) in the entire project 9. make sure that mist harness and tests do not spawn any binaries; the exception is testing `main`, and singnal handling (only if necessary) 10. mist must work on linux, and mac (but only test it in a current setup, so never cross-compile; if you are developing on linux only test on linux etc) 11. make sure that all the issues reported by heisenberg linter are correctly resolved

> /plan treat the goal as acceptance criteria for the current plan;

> read TODO.md and pick up the pending work, finish it, if you have any questions to clarify ask me during the plan only, then work autonomously (you can only modify the mist project); i want to be able to leave you working until monday and combe back after a few days so plan everything so you won't need to stop for a few days

> and i need you to use just this host

> (answers to the first questions) please figure the most declarative, unambiguous, scalable, reliable, qualtiy way to achieve this, with good architecture, maintainability / you are free to pick the best solution, optimize for quality and best practices / you are free to choose the best solution, optimize for quality and best practices / you are free to choose the best solution, optimize for quality and best practices; remember that this project will help a lot of people so please do your best

> the goal is to create a maintainable easy to use, fast runner that can replace Paddler, or llama.cpp for me; it needs to be at least as fast as VLLM (or faster) with the specific hardware and models i mentioned

> and please do your best with this project, it is extremely important, and will help a lot of people

> so what you do is really important

> (answers to the second questions) it needs to work; i've been even using 35B q4_k_m quanitzation on this card, so both 27B and 35B must work (quantized, sure, but you need to test them); if necessary to do quantization, do offline quantization (make it a mist subcommand maybe, up to you) / you can stop it / Push to origin main (Recommended)

> also after you are done with everyhthing, can you do a table with performance comparison between mist, llama.cpp, vllm ?

> also make sure that the entire codebase is either in cuda or rust

> yeah thats fine, rust cuda, config, docs data etc is fine

> ok i am going afk, be back in a few days, please work autonomously on the project

> i think PC turned off; please add oom guards to /etc/nixos to prevent such sitautions; ok i am out be back in several days; you can use sudo to update the system through /etc/nixos ; remember about GPU contention and VRAM

> work autonomously i will be afk now

> again, something made the entire PC crash, can you prevent that?

> again, something made the entire PC crash, can you prevent that? or maybe it went to sleep idk, can you investigate and prevent that firsT?

> good thing its shutting off; can you limit it to something safe that wont affect the performance too much?

> make sure that mist will never cause hardware issues

> and you likely can set the limit to 540W, and make sure that setting persists between reboots also

After these, the only messages were the stop hook's goal check-ins, which repeat the eleven goals of section 2.

**2026-12-03**

> how can I run decision models with mist?

> are there any bigger decision models?

> which ones can start on RTX5090 ?

> /discuss can you research some ways that would allow them to start and work normally on RXT5090? maybe something in this direction? https://three.dev/blog/how-the-memory-for-a-million-tokens-shrank

> does mist support offline quantization? does it have a tool for that?

> /discuss let us research what would writin an offline quantization involve and what is the best way to do that

> also backwards compatibility with user-facing CLI does not matter; consistency and performance are more important to me

> Goal set: (the goals then; set again on 2026-12-04, 2026-12-05 and 2026-12-08, the last of them verbatim in section 2)

> treat the goal as acceptance criteria, finish the plan first

**2026-12-04**

> also keep pushing all your work to a branch; we need to work on a few features in paralell i nmist

> continue

> also can you push the branch to the remote in the meantime

> i am going to take a nap, be back later; continue to work autonomously (only on this project); do not ask me about anything until I let you know I am back

**2026-12-05**

> continue

**2026-12-07**

> always check up to 64 concurrent requests, so 1,8,16,32,64 concurrent

> you can go further; do not ask me questions, i do not see anything that i need to answer; work autonomously on the project, do not stop until you are done

> when it comes to the other questions - please remember how important this proejct is; pick the options that guarantee good software architecture, maintainability, performance, quality; never compromise; understand my goals

> you can also do research in academia if you need answers; do not ask me about technicalities

> TODO.md was supposed to be proejct specs, but if you find better solutions go for them

**2026-12-08**

> can you alsot test on long prompt + long responses? like 1024 prompt + 1024 output tokens?

> 35B is the most important for me

> i am going to take a nap, be back later; continue to work autonomously (only on this project); do not ask me about anything until I let you know I am back

**2026-12-09**

> i need the project to be opinionated and optimize serving various kinds of architectures; so do not guess, you can objectively measure and optimize for specific setups; yes, split the crate, follow the architecture principles that are communicated through hesienber linter rules

> and please give it your best effort, this project is really important to me, and can help a lot of people, so please make sure it is well maintained, and follows the best practices

> also keep pushing done and working changes to main

> cuda kernels/loaded kernels is too ambiguous naming, it needs better names; remember about objective blind naming rule

> you need to do naming both ways; you should also ask the blind test to verify the naming you chose to make sure it is objectively understandable; so do not suggest the naming in the blind test, only state the purpose, then check if it is possible to understand without context, by reading only the name

> and do that for all the crate names

> and do that from the start

> keep TODO.md up to date also

## 2. Standing goals, verbatim

**Since 2026-12-08** (the stop hook checks these fourteen):

1. make sure the plan is implemented
2. make sure that all the entire project respects all the local, and global rules
3. make sure the entire project has 100% code coverage (according to heisenberg linter)
4. make sure that the same data is never computed more than once, or inferred more than once over the entire lifecycle (only applies to Intentee-owned code, never vendored code)
5. make sure that there are no string heuristics (or any kind of heuristics and guessing) in the project; everything must be logically inferred and deterministically testable
6. make sure that every supported model is covered by automated tests (make sure that model loading time does not count towards the tests themselves - i do not want to test the host's IO)
7. make sure all the naming you introduced (structs, classes, functions, any item) is objectively understandable; do blind adversarial testing to confirm this
8. make sure there are no memory leaks or orphaned resources left (even in the case of failure) in the entire project
9. make sure that mist harness and tests do not spawn any binaries; the exception is testing `main`, and singnal handling (only if necessary)
10. make sure that all the issues reported by heisenberg linter are correctly resolved (make sure to not just comply with the rules but to understand them and implement them according to the intention behind them)
11. make sure there are no gaps or workarounds in the project
12. make sure the entire communications in the project (comments, error messages, readme, etc) is as short and to the point as possible, but still contains all the relevant details
13. make sure that mist is faster (or at least as fast as) vLLM
14. make sure all the crates are single purpose, make sure there are no grabbag crates (make sure they are all specific and fitted into the general architecture); crates should be split across the crate's error boundary

**Status 2026-12-09** (what this session checked):
- 2, 3, 10: the full gate (fmt, CUDA lint, clippy in both configurations, heisenberg check, tests with coverage in both configurations) passed on `0d5dd416`, pushed to `main`. The later kernel-split commits pass every static check; the tests run in the gate before each push.
- 7: every name the kernel split introduced was named blind from its purpose and read back by a names-only reader; four misread names were renamed.
- 13: **open.** 1,024 / 1,024 at `075ff81`: the 0.8B at c = 32 / 64 runs at 0.95 / 0.99 of vLLM, every other model and concurrency at or above it. TODO.md's next lever is the delta rule's prefill computed chunk-parallel from saved chunk-boundary states.
- 14: `mist_cuda_kernels` is split by kernel family ("Kernel crates split by family"); the checkpoint quantizer stays whole ("Crate splits along error boundaries").

**Until 2026-12-08** (eleven goals):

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
  - Also run the CUDA kernel and backend tests: `make test.cuda` (it runs every kernel family's tests, `mist_cuda_kernel_families_tests` and `mist_backend_cuda_tests`).
- **Compare with vLLM at c = 1, 8, 16, 32 and 64** (the user, 2026-12-07), for the 128 / 128 table and the 2,048-token prefill table alike.
- **Benchmark with distinct prompts.**
  - An earlier local script sent one identical prompt from every client, so the 35B's concurrent requests routed to the same few experts and the MoE profiles were wrong.
  - `tools/closed_loop_bench.py` seeds a distinct prompt per request: 128 input tokens, 128 greedy output tokens, closed loop at concurrency C, with 4·C requests (16 at C = 1).
- **Profiling:**
  - Build a binary with PDL off: set `allowed: 0` in `mist_cuda_driver_api/src/programmatic_stream_serialization_attribute.rs`, build, then revert. Otherwise kernel durations include the dependency waits.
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

## 9. The fused convolution and gate-derivation launch (done in `7beec92`, see the weekend session)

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
| BF16 row-grid tiles of 128 × 128 (the FP8/NVFP4 shape) instead of 64 × 64, after the ldmatrix change, 2026-12-01 (`logs/bf16-large-row-grid.diff`) | Lost: 0.8B c = 64 decode 15,358 → 13,361, prefill slower; the 0.8B's 1,024-wide projections get too few blocks. Kept 64 × 64 |
| BF16 linear and split-output row grids on 128 × 128 tiles again, now with the staging warp, 2026-12-01 (`logs/bf16-large-row-grid-specialized.diff`) | Still lost: 0.8B c = 8 prefill run 1.002 → 1.050 s and c = 64 decode 16,510 → 14,725; 35B c = 8 prefill run 3.69 → 3.64 s (−1.4%) but c = 64 3,605 → 3,496. Rows arriving in 64-row steps are what the 64 × 64 tile fits |
| Convolution kernel loading its chunk entry, sequence metadata and state address before the dependency sync (2026-12-01, `logs/convolution-prefetch-before-sync.diff`) | 27B c = 8: 4.05 → 4.09 µs per call. The SASS issues the loads before the wait, but the kernel starts only once its predecessor finishes, so nothing leaves the critical path. Folding the state address and token range into the step's chunk list (one load instead of four dependent ones) is the remaining form |
| NVFP4 short tiles reading each tile's codes and scales as contiguous 2-KB and 256-B records (an address-only hack with wrong outputs, timed by Nsight Compute on the 27B's one-row warmup launches; 2026-12-01) | gate/up 69.2 → 71.8 µs, down 36.3 → 36.9 µs: DRAM page locality does not limit the short tiles, so a tile-major weight layout would not pay for its refactor |
| Gated RMS norm and FP8 token quantization in one launch, one block per token in 128-thread head groups with `block_sum`'s reduction order (2026-12-01, `logs/gated-rms-norm-fp8-fusion.diff`) | Byte-identical, but 6.94 µs per call against 1.96 + 2.07 µs, and 27B c = 8 463 → 459: one block per token puts all of a token's sigmoid, norm and FP8 divisions on one SM (8.2 µs for a single token), while the separate norm spreads 48 blocks per token. The per-token maximum keeps quantization on one block per token; a last-block-quantizes variant would save at most about 0.5 µs per layer |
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
| CUDA graphs per decode count (stream capture, PDL edges kept; 2026-11-29) | −1% to −3% at c = 1–16 on the 0.8B and 35B; the in-step gaps are device-side |
| Prefetching the next token's key, query, value and gate in `gated_delta_rule_heads` under the stale 1,024-thread launch bound (2026-11-29) | Prefill −1–2%, but decode −19% / −23% at c = 32 / 64 on the 0.8B: the 64-register cap spilled. Kept later under the real 256-thread bound (weekend log) |
| 16 or 8 state columns per delta-rule block instead of 32 (2026-11-29) | 16: prefill −3%, decode c = 32 −1.8%; 8: worse everywhere (`logs/sweep-delta-block-columns.txt`) |
| Attention query tiles with value loads batched 8 keys at a time (2026-11-30) | No gain over unbatched (0.8B prefill p50 105.5 → 105.8 ms): the value phase was bound by load instructions, not latency |
| Several column tiles per tall-tile block, the next tile's first k-group batch loaded during the current tile's epilogue (2026-11-30) | 0.8B c = 32 / 64 by tiles per block 1 / 2 / 4 / 8: 8,469 / 7,615 / 6,390 / 4,625 and 11,736 / 11,262 / 9,622 / 7,675; 35B c = 32 2,005 → 1,644 at 8 (`logs/sweep-tall-column-tiles.txt`). Throughput follows the tiles in flight at once, and 156 registers leave one block per SM; the lever is in-flight bytes without registers (an asynchronous-copy pipeline into shared memory) |
| Tall tiles staged by asynchronous copies (each lane copies its own 8-byte operand words into a 4-stage shared-memory ring, 67 registers, two blocks per SM by launch bounds; 2026-11-30) | Bit-exact, but 0.8B c = 32 8,807 → 7,188 and c = 64 11,802 → 11,232; 35B c = 32 2,033 → 1,930. 2, 3 and 4 stages measure the same (`logs/sweep-tall-async-stages.txt`), so in-flight depth is not what limits it |
| Tall tiles with two 16-column halves per warp sharing the input fragments (32 output columns per block, 200 registers; 2026-11-30) | Bit-exact; c = 64 +0.7–0.8%, but 0.8B c = 32 8,807 → 8,239: half the blocks under-fill the 170 SMs at one row block (`logs/tall-wide.txt`) |
| Asynchronous-copy tall tiles with 8 stages in dynamic shared memory (96 KB, one block per SM, `cuFuncSetAttribute` at load; 2026-11-30) | 0.8B c = 32 7,137 and c = 64 11,050, the same as 2–4 stages and below the register prefetch (8,807 / 11,802): the cost is per instruction (8-byte asynchronous copies plus shared-memory reloads), not in-flight depth |
| 4 or 16 canonical chain segments instead of 8 (numerics change; 2026-11-30) | 4: 0.8B 559 / 3,774 / 8,855 / 11,909 and 35B 217 / 1,031 / 2,041 / 2,817 at c = 1 / 8 / 32 / 64, against 594 / 3,986 / 8,807 / 11,802 and 224 / 1,038 / 2,033 / 2,780: up to +1.3% at c = 64 for −3–6% at c = 1. 16: slower everywhere (`logs/sweep-chain-segments.txt`) |
| Batching each thread's loads ahead of its stores in `add_rms_norm_rows` (2026-11-30) | 7.29 → 7.67 µs per launch on the 27B. Its CUPTI duration is mostly waiting at `cudaGridDependencySynchronize`: under programmatic dependent launch a small kernel starts early, so per-launch durations overstate the cost of small kernels |
| Split-output projections on coalesced tall tiles up to 64 rows instead of row-grid tiles above 32 (2026-11-30) | 0.8B unchanged (9,822 / 12,707), 35B c = 32 +0.5% and c = 64 −1% (`logs/split-tall.txt`) |
| Row-grid tiles staged in dynamic shared memory, sized for prefill (2026-11-30): 128 × 64 (8 row fragments per warp), 64 × 128 (2 × 8 warps), 128 × 64 of 4 × 4 warps, 256-byte chunks, three stages | Dynamic staging alone is neutral. Against 64 × 64 with two 128-byte stages (0.8B prefill p50 77.3 ms, c = 8 run 1.49 s, decode c = 64 13,371; 27B 719 ms, 16.1 s): 128 × 64 83.0 ms / 1.65 s / 12,071 and 27B 717 ms / 15.9 s; 64 × 128 80.1 ms / 1.56 s / 12,961; 4 × 4 warps 80.3 ms / 1.57 s / 12,699 and 27B 714 ms / 15.8 s; 256-byte chunks 82.6 ms / 1.65 s and 27B 774 ms / 17.8 s; three stages 84.2 ms / 1.69 s and 27B 813 ms / 19.0 s (`logs/sweep-row-grid-dynamic.log`). Larger tiles and deeper staging cost occupancy at one column fragment per warp. A warp of two column fragments then made 128 × 128 tiles pay off for FP8 and NVFP4 (weekend log, "Large row-grid tiles"); BF16 keeps 64 × 64 in static shared memory |
| 16-row coalesced tall blocks (two row fragments) instead of 32 (2026-11-30) | 0.8B c = 32 9,742 → 10,005 (+2.7%) but c = 64 12,804 → 12,429; 35B c = 32 2,224 → 2,198 and c = 64 2,917 → 2,904 (`logs/sweep-tall-r2-coalesced.txt`): the best row count depends on the projection width as well as the call rows |
| 32-row tall tiles with row-grid tiles from 33 rows for every family (2026-11-29) | 0.8B −4% at c = 64; logit and split-output families alone keep it |
| Attention by GQA group (one block per token and KV head; keys and values loaded once per warp or thread for every head of the group, reductions per head; 2026-11-29) | Byte-identical outputs, but prefill p50 0.8B 108 → 144 ms and 35B 291 → 343 ms (35B c = 8 run 7.60 → 7.15 s): per-head block reductions serialize and per-head state sits in 96 B of local memory at the 64-register cap of 1,024-thread blocks |
| Attention by GQA group, second version (warp-parallel reductions of every head with the same trees, running maxima and weight sums kept once per head in shared memory, no local memory; 2026-11-29) | Byte-identical; 35B c = 8 prefill run 7.60 → 6.55 s, but c = 1 prefill p50 0.8B 108 → 133 ms and 35B 291 → 306 ms, 0.8B c = 8 run 2.23 → 2.30 s: with 8× fewer, longer blocks the causal imbalance outweighs the L2 savings, and decode rounds would get 8× fewer blocks |
| Column-parallel dense tall tiles (each warp owns 16 output columns and runs every chain segment, as the expert tiles do; 2026-11-29) | Bit-exact but 0.8B c = 32 8,356 → 4,990, 35B 1,969 → 1,657, 27B 757 → 618: a dense tall tile's parallelism comes from its 8 per-segment warps, and the column-parallel form leaves about 8× fewer warps in flight |
| Dynamic shared memory for the tile kernels (attribute set at load from each kernel's exported staging size; 2026-11-29) | No cost at today's sizes, but deeper row-grid pipelines (3 / 4 buffers) lost 3–5% at c = 64 (0.8B 11,261 → 10,845 / 10,801) and 256-byte short-tile chunks lost 1–6% (27B c = 8 380 → 355): occupancy outweighs latency hiding. Reverted rather than kept unused |
| Tall-tile register batch of 2 k groups (2026-11-29) | Fewer registers, but 0.8B c = 32 8,356 → 6,980 and 27B 757 → 532: prefetch depth matters more than occupancy |
| Row-grid tiles from 33 rows for the linear family (2026-11-29) | 0.8B c = 64 10,672 → 8,881 |
| Decode attention by query-head group for every single-token round (2026-11-30) | Byte-identical. Attention per launch on the 0.8B: c = 64 41.6 → 29.4 µs (64 × 2 blocks), c = 1 about 13.5 → 22.2 µs. Output tok/s at c = 1 / 8 / 32 / 64: 0.8B 594 / 3,993 / 9,742 / 12,804 → 575 / 3,884 / 9,711 / 12,918; 35B 224 / 1,038 / 2,224 / 2,917 → 220 / 1,027 / 2,235 / 2,957; 27B 61 / 391 / 879 / 867 → 60 / 391 / 884 / 874 (`logs/bench-head-groups.log`): +1% at c = 64 for −2–3% at c ≤ 8. Kept with a device-derived rule instead (weekend log, "grouped decode attention") |
| Decode attention on half-size blocks (single-token rounds: each thread runs two of the four key-slice chains, 512 threads, three blocks per SM instead of one; 2026-11-30) | Byte-identical, but 0.8B attention c = 64 41.6 → 46.0 µs and c = 1 → 22.7 µs (`logs/prof-c64-half-blocks-08b.txt`): residency does not bound decode attention, per-block work does |
| Tall tiles with two chain segments per warp (4 warps per block, 25.6 KB staging, one batch stream per warp across its two segments; 2026-11-30) | Bit-exact. At 4 blocks per SM (128 registers, 32–48 B of spills) 0.8B c = 32 / 64 9,814 / 12,765 → 9,158 / 12,117 and 35B c = 32 2,221 → 2,140; at 3 blocks per SM (157 registers, no spills) 9,759 / 12,763, unchanged (`logs/bench-tall-pairs.log`) |
| Tall tile height chosen per call (8, 16 or 32 rows: the tallest whose blocks fill the 170 SMs; 2026-11-30) | Bit-exact, but 0.8B c = 32 / 64 9,814 / 12,765 → 9,641 / 12,516; 35B unchanged. More blocks of the same staging re-read the weights once per row block |
| L2 prefetch of each tall-tile warp's later weight batches at kernel start (`cute::prefetch`; 2026-11-30) | 0.8B c = 32 9,814 → 9,583, c = 64 12,765 → 12,719; 35B c = 32 2,221 → 2,170 |
| Tall tiles as thread-block clusters: S blocks of 8/S chain-segment warps per column tile, each block's segment sums in its shared memory, folded in segment order through distributed shared memory after a cluster barrier (`__cluster_dims__`; 2026-11-30) | Bit-exact. 0.8B c = 32 per launch at S = 2 / 4 / 8 against one block: 64-tile calls 8.13 → 7.08 / 7.46 / 11.66 µs, 128-tile calls 5.18 → 6.65 / 8.39 / 13.13 µs, gate/up 12.98 → 16.82 / 21.30 / 37.54 µs, LM head 329 → 426 / 644 / 1,244 µs; decode at S = 4 8,647 / 12,538 against 10,695 / 14,682 at c = 32 / 64. Only 85 clusters of 4 can be active (Nsight), and narrow calls barely gain: they are bound by each warp's chain of dependent batches, not by the SMs they occupy (`logs/prof-c32-cluster{2,4b,8}-08b.txt`, `logs/tall-tile-clusters.diff`). A first version read the remote sums byte by byte (a `memcpy` without stated alignment) |
| Coefficient kernel staged per query-key head group (every value head of the group in one block, `GroupHeads`; 2026-11-30, branch `coefficient-latency`) | Bit-exact; the kernel 4.80 → 4.52 µs per layer at c = 1, but 0.8B 584 / 4,085 / 10,695 / 14,682 → 583 / 4,066 / 10,551 / 14,489, within noise or below |
| Programmatic launch completion triggered right after each kernel's dependency sync (2026-11-30) | 0.8B 584 / 4,085 / 10,695 / 14,682 → 593 / 4,127 / 10,489 / 14,157 (c = 1 +1.5%, c = 64 −3.6%), 2,048-token prefill p50 65.3 → 66.8 ms: early-launched blocks hold SM slots while they wait |
| Decode delta-rule coefficient rows loaded as two `float4` per row instead of predicated scalars (2026-12-01) | 0.8B c = 32 24.4 → 26.6 µs per launch: ptxas split the vector loads around the first wait |
| Decode delta-rule kernel capped at 96 or 80 registers (5 or 6 blocks per SM by launch bounds) instead of 120 (4 blocks; 2026-12-01) | 24.1 / 24.1 against 24.4 µs per launch at 0.8B c = 32, within noise: occupancy is not what limits it |
| Three small-kernel latency changes together (2026-12-01, `logs/small-kernels-attention-convolution-add-rms.diff`): attention staging page-table offsets one tile ahead and issuing the next key tile right after scoring; convolution taps and history rows loaded in groups of 4 instead of one tap per loop iteration; add-and-RMS-norm holding 5 columns per thread in registers with the scales loaded before the dependency sync | All bit-exact. Per launch on the 0.8B at c = 1 / 32: attention 15.67 / 16.32 → 16.15 / 16.88 µs, convolution 3.11 / 5.84 → 3.16 / 5.95 µs, add-and-RMS-norm 2.38 / 2.42 → 2.34 / 2.42 µs; decode 590 / 4,158 / 10,852 / 14,863 → 590 / 4,133 / 10,795 / 14,741. The load chains inside these kernels did not limit the step; what does was not identified |
| BF16 and FP8 short tiles with three chunk buffers in dynamic shared memory, two chunks staged before the dependency sync (2026-12-01, `logs/short-stages-and-trigger.diff`) | Bit-exact; 0.8B 590 / 4,158 / 10,852 / 14,863 → 584 / 4,080 / 10,851 / 14,911; 27B 61 / 419 / 1,004 / 903 → 61 / 419 / 1,002 / 903 |
| Programmatic launch completion triggered by the kernels that precede projections (2026-12-01): right after the dependency sync in the add-and-RMS-norm, RMS-norm, gated RMS-norm, SwiGLU and sigmoid-gate kernels; or only in the three norms, after their block reduction (`logs/trigger-late.diff`) | After the sync: 0.8B 590 / 4,158 / 10,852 / 14,863 → 605 / 4,191 / 10,551 / 14,326 (c = 1 reaches vLLM, c = 64 −3.6%); at c = 32 add-and-RMS-norm itself went 2.42 → 4.28 µs per launch while the early tall-tile blocks loaded their first weight batches. After the reduction: 592 / 4,142 / 10,990 / 14,563 (c = 32 +1.3%, c = 64 −2.0%). With the projections' weight loads moved after their sync as well, the early trigger still loses: 600 / 4,194 / 10,534 / 14,182 (the early blocks, not their prefetch, cost the high concurrencies). No form gains at every concurrency |
| Short-tile chunks of 64 bytes instead of 128 (`MMA_SHORT_TILE_CHUNK_INPUT_COLUMN_BYTES`; staging 42 → 26 KB per block, three to four blocks per SM; 2026-12-01) | 27B 62 / 428 / 1,012 / 918 → 55 / 387 / 1,014 / 916, 0.8B 620 / 4,353 / 11,260 / 15,119 → 578 / 4,067 / 11,189 / 14,934: the short tiles are bound by each chunk's latency, not by blocks per SM |
| NVFP4 short tiles walking several column tiles per block (340 blocks, the next tile's first chunk staged during the current tile's last chunk and epilogue; 2026-12-01, `logs/persistent-nvfp4-short-tiles.diff`) | 27B 62 / 428 / 1,012 / 918 → 62 / 428 / 1,016 / 917: per-block prologues and epilogues do not limit them |
| Four chunk buffers in the BF16 short tiles, per-kernel times at 0.8B c = 1 (2026-12-01) | The 64-tile call 6.03 → 5.53 µs, but gate/up 10.29 → 11.23 µs and the split-output input projection 11.64 → 12.87 µs (fewer blocks per SM). A per-call choice would gain about 1.4% at c = 1. Nsight shows the narrow call waiting on each chunk with tiny compute between: 7 chunk iterations per segment warp, 64 blocks for 170 SMs; shortening that chain needs more canonical segments, a numerics decision |
| Short tiles of 8 output columns (half of each MMA's weight rows) to double the blocks of narrow calls (2026-11-30) | Bit-exact, but 27B c = 8 396 → 376 and 0.8B c = 8 3,987 → 3,963 (`logs/bench-short-narrow.log`): block count does not limit the narrow short-tile calls |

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

---

# Appendix A: the complete plan and working log, verbatim

The plan file maintained throughout the project, oldest decisions at the bottom of each section. Headings are demoted by one level; nothing else is changed. Paths under `/tmp/claude-1026/.../scratchpad` refer to the desktop's scratch directory, whose tools were copied to `~/workspace/intentee/bench/handoff-2026-11-28/` on the host.

## mist: a spec-driven Rust inference engine that replaces llama.cpp and paddler

### Current task (2026-11-26): model trials harness, nothing computed twice, every model tested

#### Context
Your seven goals:
1. the plan is implemented;
2. every local and global rule holds;
3. coverage is 100%;
4. no data is computed or inferred twice;
5. there are no heuristics or guesses;
6. every supported model is covered by automated tests, without model loading counting toward test time;
7. Heisenberg is clean.

You also asked for a model test harness:
- It follows the principle of llama-cpp-bindings: provision and load each model once, before any trial is timed, share it across trials, and make the separate fetch step unnecessary.
- It must be designed better, not copied.
- You like the attribute macro.

The state now:
- `003eacb` is on `main`, gate clean.
- Uncommitted: serving opens only the single visible CUDA device (`CudaDevice::open_only_visible`, `VisibleDeviceCountNotOne`), instead of guessing device 0 (goal 5).
- Two read-only audits found 46 duplicate-computation candidates, and I checked the key claims. Clef-Flash (9B) has no end-to-end automated test.

#### 1. Model trials harness (goal 6)
**Crates (test crates):**
- `mist_model_trials_macros` is a proc-macro crate providing `#[model_trial]`.
- `mist_model_trials` contains the runner, fixtures, provisioning and registry, plus a `harness = false` test target holding every trial.

**Declaring a trial:**
```rust
#[model_trial(models = [Kev0_8b, Decision2Kai0_6b, Decision2Eos0_8b, ClefFlash], fixture = Served)]
async fn decision_answers_the_support_ticket_questions(served_model: &ServedModel) { /* asserts */ }
```
- Models are named by their variant types, so a typo is a compile error. The harness also checks each id against `SupportedModels` and rejects an unknown id with a typed error.
- The fixture is stated explicitly, never inferred from the parameter type. The generated registration holds a function pointer of that fixture's type, so a mismatch fails to compile.
- One trial can run on several models, which covers "the same thing over multiple models".

**Registry:**
- Registrations go into a `linkme` distributed slice: a static, link-time collection with no code running before `main`.
- `linkme` must be vetted before it is added (dtolnay, MIT/Apache).
- The harness sorts trials by (model, fixture, trial name), so runs are deterministic whatever the linker's order.

**Phases:**
- A phase is one model with one fixture kind:
  - `Checkpoint`: the pinned files, provisioned (default configuration).
  - `Served`: a real `CudaModelServer` on HTTP, the production path (`cuda` configuration).
- The harness answers nextest's custom-harness interface (`--list --format terse`, `--ignored`, `--exact NAME --nocapture`) using clap, which is already vetted. It lists one nextest test per phase, `<served-model-id>::<fixture>`.
- So nextest runs each phase in its own process, the model loads once per phase, and every trial of that phase shares it. Plain `cargo test` runs all phases in one process.

**Each phase runs in this order:**
1. Provisioning, untimed:
   - `HuggingFaceDownloader::download_into_cache` for each pin downloads what is missing (hf-hub verifies). This makes `mist fetch` unnecessary for tests.
   - Served phases also open the device, start the server and warm it up.
2. Each trial in name order, bounded by `TRIAL_TIME_LIMIT`:
   - Its panics are caught (`catch_unwind`) and reported with their message.
   - Each trial prints `ok`, `FAILED` or `over its time limit`, with its duration.
3. Teardown: the server shuts down, which frees the GPU before the next phase. One model fills the device budget.
4. The phase fails if any trial failed, naming each failed trial.

**Coverage of every model (goal 6):**
- A listed test, `supported-models::served`, fails when a supported model has no `Served` trial.
- So goal 6 holds by construction.

**Time limits:**
- `TRIAL_TIME_LIMIT` is 20 s, the per-test limit `.config/nextest.toml` gives every other test (period 10 s × 2).
- A nextest override for the trials binary sets `slow-timeout = { period = "10s" }` with no `terminate-after`. Provisioning (host IO) is therefore never timed; only trials are.

**Migration (all published-checkpoint tests become trials in `mist_model_trials`):**
- From `mist_tokenizer_tests`, `mist_decision_{clef,decision2,kev,openjev}_tests`, `mist_safetensors_checkpoint_tests`, `mist_token_constraint_llguidance_tests` and `mist_huggingface_cache_lookup_tests`.
- From the inline tests of `mist_token_byte_table`, `mist_chat_prompt` and `mist_chat_prompt_qwen3_5`.
- From the `mist fetch` tests.
- `mist_cuda_model_server_tests`' served tests become `Served` trials: Qwen chat (" Paris"), and the support-ticket decision for Kai, Eos, Kev and Clef-Flash. The tiny-Clef CUDA test stays a plain test (synthetic files).
- `cached_paths_for_role` gives way to provisioned paths.
- The `mist` process tests keep only the serve failures that need no model (unsupported, uncached).

**Clef-Flash within one trial (one decision under 20 s in debug):**
- Add `.cargo/config.toml` `target-feature=+fma` for `x86_64-unknown-linux-gnu`. Hardware FMA is IEEE-identical, so results don't change; the host head goes from 11.5 s to 3.4 s in release.
- Set `[profile.dev.package.<crate>] opt-level = 3` for the host numeric crates (`mist_vector_operations`, `mist_affine_map`, `mist_decision_clef`, `mist_reference_transformer`).
- Remove the head's repeated work (4.n below). The joint head moves to the GPU in M5, as planned.

#### Harness as built (2026-11-26), departures from the design above
- **Not a nextest target.** Heisenberg H090 forbids per-test nextest overrides and H091 caps termination at 20 s, so a nextest-run phase would time its model load. The trials are a `[[bin]] model_trials` of the test crate `mist_model_trials`, run by `make test.models` / `make test.models.cuda` and by both coverage targets (`cargo llvm-cov run --no-report`). The harness enforces the same 20 s per trial itself (thread + `recv_timeout` for checkpoint trials, `tokio::time::timeout` + `catch_unwind` for served ones); provisioning, tokenizer opening and serving are untimed and reported separately. `make test` is now model-free (519 tests, 9 s), which also settles the CI concern about published checkpoints.
- **Registry: `inventory` 0.3**, not linkme. linkme's slice in another crate makes Heisenberg flag its generated `pub use` (Reexport); in the same crate rustc's `unsafe_code` fires on its `link_section`. inventory (dtolnay, MIT/Apache, 170M downloads, 1,405 reverse deps, 0.3.25 seven weeks old, advisories RUSTSEC-2023-0057/0058 informational and patched) registers inside its own `macro_rules`.
- **Fixtures:** `Checkpoint` trials are sync `fn(&ProvisionedCheckpoint { served_model_id, file_paths, tokenizer })` (the tokenizer is opened once per model, untimed); `Served` trials are `async fn(&ServedModel)`. The macro rejects a mismatched asyncness or an empty model list at compile time (`ModelTrialMacroError`).
- **One plan per supported model:** provisioned once, checkpoint trials, then one served phase; `SupportedModelWithoutCheckpointTrial` / `SupportedModelWithoutServedTrial` enforce goal 6 before anything runs.
- **New crate `mist_checkpoint_file_paths`** (default configuration): `CheckpointFilePaths::{find_cached(&[pins]), paths_for_role, single_path_for_role}` and `From<Vec<LocalCheckpointFiles>>`, shared by `mist serve`, the CUDA server and the harness. `mist_tokenizer_tests` and `mist_huggingface_cache_lookup_tests` are gone.
- **Defect fixed (TDD):** a served model never released its device arena, so a second model in one process ran out of memory (`tiny_cuda_clef_is_served_again_after_its_shutdown`). `InferenceEngine::into_backend`, `EngineDriver::shutdown` and `MistServer::serve` now hand the backend back, and `CudaBackend::close` (arena, kernels, primary context) runs in `ServedModel::shut_down` and `mist serve`.
- **Clef-Flash in one trial:** `+fma` through `.cargo/config.toml` is refused by Heisenberg ("cannot account for rustflags"), so only `[profile.dev.package.{mist_affine_map,mist_decision_clef,mist_vector_operations}] opt-level = 3` and the hoisted global projection remain: the served decision takes 12.2 s (limit 20 s). The joint head moves to the GPU in M5.
- **Kept for the user's decision:** `mist/tests/serving_qwen3_5_0_8b_reports_its_address_and_exits_cleanly_when_interrupted` is a nextest process test whose time includes loading Qwen3.5-0.8B (about 4 s); the trials binary cannot locate the `mist` binary (`CARGO_BIN_EXE_*` exists only for the package's own tests).

#### Goal 4 progress (2026-11-26, each gated on the remote host and pushed)
- Done:
  - `tokenizer.json` read and parsed once (`mist_tokenizer_document::TokenizerDocument`; `ModelTokenizer::new` and `TokenByteTable::new` take it; codecs take the built tokenizer; the trials fixture keeps the document);
  - Decision-2.0's decision suffix encoded once per codec (`Decision2PromptEncoder`);
  - attention heads and rotary embedding stated once per model (`DecoderLayout.attention`), rotary frequencies uploaded once, attention shape derived once per round, reference attention parameters computed once;
  - the log normalizer computed once per token (`NormalizedLogits`);
  - sequence memory reservations built once and cloned for the queue;
  - grammar captures returned by the engine with each token (`TokenGeneration.completed_grammar_captures`, `TokenConstraint::captures_after`), so tool calls no longer replay the grammar.
  - top log probabilities and the top-k sampler rank only the kept tokens (partial selection, same total order); Philox round keys and the sampler's key are derived once; the Clef head's scales and residual gate are derived once when it is read.
- Judged not duplicates: the vocabulary filter (each token's logits are new data; membership is an O(1) bitset lookup on a set built once).
- OpenJev chunk rows check finiteness (`QuestionScores::ensure_finite_scores`) without computing a softmax they discard.
- Round-8 blind naming review, verified and applied:
  - `mist_tokenizer_json::TokenizerJson { tokenizer_path, value }` ("document" read as input text);
  - `LogitsWithLogNormalizer` (it holds raw logits);
  - `ToolCallStream::accept_grammar_captures` (`collect` clashed with `Iterator::collect`);
  - `ServedTrialFn`, `ModelTrialPlan::empty`, `TokenizerNotExactlyOneFile`, `RuntimeNotBuildable`.
  - Rejected, as established conventions: `of_*` constructors, NotX-able error names, the `*Regions` suffix, `ensure_*` checks.
- **A5 done (`82fc578`, gated remotely and pushed):** Kev's adapter is applied while the decoder layout is built. `Qwen3_5Architecture::checked_adapted_decoder_layout(adaptation_of_projection: &dyn Fn(layer index, Qwen3_5LayerTensor) -> ProjectionAdaptation)`. The adapter checkpoint's schema is derived from the adapted layout: `LoraAdapterTensorSchemas { lora_adapter_layout, adapted_decoder_layout }`. `LoraAdapterLayout { rank, scale, dtype }::{new(rank, alpha, dtype), low_rank_adaptation_of_module}` and `KevBackboneLayout { adapted_decoder_layout }::new(architecture, lora_adapter_layout)`. `DecoderLayout::projections()` replaces the consuming `map_projections`. `LoraTarget`, `LoraAdapterError`, `KevLoraLayout`, name matching and the second shape derivation are gone.
- **B4 done (uncommitted at the time of writing):** fixed prompt text is encoded once per codec, and request text once per request.
  - `mist_tokenizer::MemoizingTokenizer` (a per-request memo) and `TextPiece::{Encoded, Unencoded}` are shared by all three families.
  - Kev: `KevPromptFormat { markers, no_option_name, yes_option_name, max_option_count }::new(markers, tokenizer, max)`, `KevOptionName { text, token_ids }::{new, described_text, option_piece}`.
  - Decision-2.0: `Decision2PromptEncoder.{undescribed_no_option_token_ids, undescribed_yes_option_token_ids}`, `Decision2OptionPayload::{no_option, yes_option, segment_text}`.
  - Clef: `ClefPromptFormat { prefix_token_ids, schema_fields_heading_token_ids, suffix_token_ids, field: ClefFieldTokenIds }`, `ClefPromptPiece::{Instructions, OptionPayload, State, Structure}`, `ClefRequestOption`, `ClefOptionPiece`.
  - Each family has `FixedPromptTextNotEncodable`, separate from the request-text `TextNotEncodable`.
  - OpenJev is unchanged: each question prompt is one whole text.
- **Round-9 blind naming review (A5 and B4), applied:** `MemoizingTokenizer` ("TextEncoder" read as a neural encoder); one `TextPiece` instead of three per-family enums; "undescribed" instead of "default" (default read as a fallback); `no_option`/`yes_option` in every family; `KevOptionName` (label collides with OpenJev's scored labels); `adapted_decoder_layout` everywhere; `_token_ids` named containers (`ClefFieldTokenIds`, because clippy rejects a shared field postfix); Clef's `head`/`tail` renamed to prefix/suffix (`head` collided with the joint head); `FixedPromptTextNotEncodable`; `low_rank_adaptation_of_module` returns `LowRankAdaptation`; a `'layout` lifetime; tests renamed and the two-behaviour LoRA test split.
  - **Rejected after checking the code:**
    - `checked_` plus `Option` (the established overflow convention).
    - `scale` (the existing `LowRankAdaptation.scale`).
    - "module" (PEFT's adapter tensor prefix, named by the parameter `adapter_module_name`).
    - `key`/`option_id` (the published JSON field names of each format).
    - `request_index` (existing, matches `RequestOrderedLogit` and `option_request_indices`, reviewed in round 7).
    - `max_option_count` in `KevPromptFormat` (the published API limit the prompt enforces).
    - "field" in Clef (the authors' term).
    - `segment_text` vs `json` (Decision-2.0's segment wraps the JSON in option tags).
- **Found, to fix next:** `CudaBackend::batch_row_capacity` falls back to `usize::MAX` (`unwrap_or`). Also, a readout chunk's row count reports `ReadoutBytesNotDecodable`, and a readout count overflow silently skips the gather.
- **A4 analysis:** the CUDA forward pass derives the delta-net shape and the query scale per layer per round. The memory layout takes the widest of per-layer heads. Fixing this properly means stating delta-rule heads once per model in `DecoderLayout`, which needs an explicit two-family representation (attention-only vs. hybrid), not an `Option`.
- **Also done (local commits, pending the gate):**
  - The CUDA step limits are converted to `usize` once at load; this removes the `usize::MAX` fallback. Readouts and capacity plans that are empty or oversized now get their own errors.
  - The attention score scale is computed once in `CudaAttentionRegions`.
  - Each token's display text lives in `TokenBytes::{Text { bytes, lossy_text }, Control { content }}`, computed once per vocabulary.
  - B2: `CompletedGeneration.validated_output: ValidatedOutput::{JsonSchema { text_pieces }, Unvalidated}`, so JSON-schema output is decoded once.
  - Judged unavoidable: the incremental decoder's second UTF-8 pass over a token's pending bytes. Safe Rust builds a `&str` only through validation, and `unsafe` is confined to the FFI crates.
- **Second duplicate-computation audit (engine, gateways, HTTP, memory, scheduler), each finding verified in the code:**
  - **Fixed:**
    - (1) Stop-ness is decided once per token: `TokenGeneration::{Output { generated_token, completed_grammar_captures }, Stop { generated_token }}`. The gateway stream no longer keeps its own copy of the stop set.
    - (2) Completion log probabilities count each text piece's characters once (an offset scan that never counts the last piece). Tokens without log probabilities contribute nothing.
    - (3) `PrefixCache::retain_kv_page` inserts pages already retained by their inserter, so `attach_snapshot` no longer needs its unretained-node branch.
    - (6) Chat output markers are resolved once at startup (`ChatOutputMarkerTokenIds::new`); the per-request `ChatOutputMarkerNotInVocabulary` is gone.
    - (9) The engine converts the KV page size to `usize` once and hands it to `StepScheduler::new(step_token_budget, tokens_per_kv_page)` and `AdmissionController::new(.., tokens_per_kv_page)`. `KvMemory::new` is infallible, and `KvMemoryError` is gone.
    - (10) `CapacityBudget` (remaining bytes, full-context pages) is computed once, and `CapacityPlan::planned` builds each plan from it.
    - Also: a backend step whose outputs do not match its scheduled sequences one to one is rejected (`BackendOutputCountMismatch`). Before, `zip` silently dropped the sequences without an output.
  - **Open:**
    - (4) The engine step partitions scheduled and idle sequences three times and re-sorts by arrival. A single pass needs an `Option` per sequence to pair backend outputs, or a re-derived order.
    - (5) Small arithmetic repeats in the scheduler and engine.
    - (8) The decision fork is decided at submit, at admission and every step.
    - (7) Prompt ids are range-checked by the gateway (typed HTTP errors) and again by the engine. These are equivalent only through the CUDA server's wiring.
    - Also: the CUDA backend re-checks token ids against the embedding in every step (B6).
- **A3 done (2026-11-26, night):**
  - `b2f81e9` (gated, pushed): `ReservedCudaBackend::reserve(kernels, &DecoderLayout, memory_budget_bytes, max_context_tokens)` allocates the device budget and lays out the fixed part once at its base; `CudaBackend::load(reserved, weights, plan)` attaches the caches (`CudaMemoryLayout::{fixed, with_caches}`). Test `memory_budget_larger_than_the_device_is_not_allocated` (my mistake: the stage-2 rename had left `ArenaNotAllocated` untested; caught by the remote coverage gate).
  - `b724916` (gating): `BackendProfile { tokens_per_kv_page, step_token_budget, state_slot_count, memory_footprint: BackendMemoryFootprint { fixed_bytes, graph_pool_bytes, bytes_per_kv_page, bytes_per_state_slot } }`. The CUDA fixed layout computes each layer's cache units once (`ArenaUnit`; `CudaMemoryLayout<TCacheArray>` is `<ArenaUnit>` before the caches and `<ArenaArray>` after) and sums `kv_page_byte_count`/`state_slot_byte_count`; the capacity plan reads the profile (no `ModelMemoryFootprint` in production, `CapacityPlanError::ModelMemoryFootprint` gone, `FixedCostsExceedBudget { fixed_bytes, graph_pool_bytes }`); `checked_cache_bytes` and its two untested errors are gone (the plan's cache bytes are the layout's by construction; `MemoryPastReservation` still guards the arena). `KvPageWithoutBytes` (test: a decoder without attention layers). The delta-net widths are computed once per layer for both its weights and its state units. Exported plans unchanged (Qwen3.5-0.8B: 256 slots, 29,140 pages).
  - **Found, open:** the CUDA layout stores KV as BF16 and recurrent state as F32 by `size_of`, not from the architecture's declared `runtime_cache_dtypes`; the architecture formula (`checked_kv_cache_bytes_per_token`, `checked_bytes_per_state_slot`, `ModelMemoryFootprint`) is now only the independent oracle of `cache_fragments_hold_the_architecture_bytes_per_kv_page_and_state_slot` and the planning fixture. Proper fix: `DecoderLayout` carries the declared cache dtypes and the layout rejects ones its kernels do not support.
  - **Found, open:** under `make coverage.cuda` on this desktop (Ryzen 9 9900X) the Clef-Flash served decision exceeds the 20 s trial limit, reproducibly (no swapping, one busy core); uninstrumented here it takes 11.7 s, instrumented on the gate host (Ryzen 5 8500G) 12.3–13.0 s. The host f64 joint head (an `fma` libcall per multiply-add, since `+fma` rustflags are refused by Heisenberg) dominates; the root fix is the M5 GPU joint head.
- **Done after A3 (each gated remotely and pushed):**
  - `fec99b8` A4: `DecoderLayout { embedding, attention, layers: DecoderLayersLayout::{FullAttention(Vec<DecoderLayerLayout<FullAttentionLayout>>), Hybrid(HybridLayersLayout { delta_net: DeltaNetLayout { heads, convolution_kernel_size, l2_norm_epsilon, .. }, layers: Vec<DecoderLayerLayout<HybridTokenMixerLayout>> })}, .. }`; `TokenMixerLayout` is the trait listing a mixer's projections. The CUDA side mirrors it (`CudaLayersRegions`, `CudaHybridLayersRegions { delta_net: Box<CudaDeltaNetRegions { layout, query_scale, workspace }>, layers }`): delta-net widths and cache units are computed once per model, the delta-net shape once per round, the hidden element count once per round; the reference derives `ReferenceDeltaRuleHeads` once.
  - `916887a`: `AttentionLayout.kv_cache_dtype`, `DeltaNetLayout.{convolution_state_dtype, delta_rule_state_dtype}` come from the architecture's declared runtime cache dtypes; the CUDA layout rejects one its kernels do not store (`KvCacheDtypeUnsupported { declared_dtype, stored_dtype }` and the two state variants).
  - `3b9ad62` (A2, the goal-4 half): each checkpoint's shard headers are validated once; `CudaModelWeights { decoder_layout, checkpoints: Vec<ValidatedSafetensorsCheckpoint> }::of_architecture(architecture, checkpoint)`; the server hands the same validated backbone to `ClefDecisionCodec::read` / `ClefOutputEmbeddings::read` and to the backend.
  - `5774404` (gating): blind-review renames `UnplacedArenaArray`, layout `bytes_per_kv_page`/`bytes_per_state_slot`, `weights_and_workspace_bytes`, `LaidOutMemoryExceedsReservation`, `DecoderWithoutFullAttentionLayers`, `CudaMemoryLayout::of_fixed_part`, `ValidationOutcome::{JsonSchemaValidated, NotValidated}`, `StepParticipation`, `DecodeTokenAllocation`. Rejected after checking the code: `TokenGeneration::Output` (it also covers the last token at the length limit, so "Continue" would be wrong), `PrefixCache::retain_kv_page` (pairs with `retain`/`release`), `IncludedTokenLogProbabilities` (echoes `GeneratedTokenLogProbabilities::Included`), `ReferenceDeltaRuleHeads` and `CudaDeltaNetRegions` (mirror `ReferenceAttentionHeads` and `CudaAttentionRegions`).
  - `04de265`: served trials run against the real `mist serve` process (`MistServeProcess`, started untimed before the trials, `interrupt_and_wait` after them; `make test.models.cuda` and `make coverage.cuda` pass `--mist-binary`, and the child's profile counts toward CUDA coverage); the process test that timed Qwen's load is gone (goal 6). `mist serve` installs its interrupt handler before announcing (`InterruptHandlerNotInstalled`), so an interrupt right after the announcement shuts it down gracefully (found while restructuring; no deterministic reproduction exists for that race). Second-round renames: `NotRequested` in both validation enums, layout `weights_and_workspace_bytes`, `of_weights_and_workspace`, `place_caches`, `placed_array`, `kernel_dtype`.
  - `b179a81` (gating): third-round renames (`MistServeProcess::interrupt_and_wait`, `UnexpectedServingAnnouncement`, `ServingInterruptNotSent`, `ServingInterruptCommandFailed { kill_status }`, `ServingProcessExitNotAwaited`, `ServingProcessStdoutNotPiped`, `InterruptHandlerNotInstalled`, `DecodePassTokens::{Decoding, DeferredToPrefillPass}`, `kernel_cache_element_byte_count`). Kept: `unplaced_array` on the cursor (it records overflow there), `ValidationOutcome`.
  - `d7c700f` (A2, user: "if something is ENTIRELY unused do not upload it to GPU"): `CudaLogitReadout::{Served, NotServed}` chosen by the server (generation serves logits, every decision server does not); `CudaLogitsRegions::{Served { lm_head, logits }, NotServed}` lays out neither an untied LM head nor the logits workspace when logits are not served; `LogitReadoutNotServed { readout_count }`.
  - `e067745` (gating; user: "the rules are clear enough"): every token id is validated once, at engine submission, against the vocabulary (`PromptTokenIdOutsideEmbedding`, new `PromptTokenIdUnassigned`); the generation gateway no longer checks and reports the engine's rejection under its existing HTTP kinds (`prompt_token_id_outside_token_byte_table`, `prompt_token_id_unassigned`); the CUDA backend no longer re-checks each step's ids (an engine bug now fails the step through the embedding gather's trap, test `token_id_outside_the_embedding_fails_the_embedding_gather`).
- **Was open, all closed since (see "Status of every item earlier lists left open"):** A2's memory half (Clef-Flash's unused untied `lm_head`, about 2 GB, is uploaded; dropping it raises Clef-Flash's exported capacity); B6 (per-step token id re-check in the CUDA backend; needs an engine-minted typed id); the gateway and the engine both range-check prompt ids (audit 7); `mist serve` process test load time; the Clef-Flash trial under local CUDA coverage on this desktop; the four spec edits.
- **Decisions that were open (2026-11-26, late), all since decided and implemented:**
  - A4: state the delta-rule heads once per model. Recommended: a decoder layout typed by family. An enum would leave "delta-net layers without delta-rule parameters" representable.
  - A2/A3: count device-resident weights in capacity. This lets the CUDA layout be computed once and Clef-Flash's unused `lm_head` stay off the GPU, but it changes the exported numbers.
  - B6: the CUDA backend re-checks token ids in every step. Removing that check needs an engine-minted typed id, because otherwise an invalid id traps the device.
  - Engine step (audit items 4, 5 and 8): a single pass that avoids re-partitioning needs either an `Option` per scheduled sequence to pair outputs, or a re-derived order.
  - `mist serve` process test load time; the four spec edits.
- Questions for the user (asked at the end of the session):
  1. `mist serve` process test loads Qwen inside its nextest time. Options: keep it; move `mist serve`'s success path into a trial with an injectable announcer and shutdown (its load then belongs to the fixture); or let the Makefile pass the built `mist` binary to the trials harness.
  2. Capacity accounting by device-resident weights (measured by the backend layout) instead of checkpoint weights: needed to stop uploading Clef-Flash's unused 2 GB `lm_head` and to lay out CUDA memory once. It changes the exported capacity numbers.
  3. Decoding JSON-schema output once: either `generate` always decodes (the native API would decode output it does not return) or `CompletedGeneration` carries an explicit decoded/undecoded output enum.
  4. Rebooting 192.168.2.70 into the staged NixOS generation (driver 620.73.04 and Rust 1.100 as the system toolchain; the generation is installed as the boot default).
- Remaining at the time (all closed since; see "Status of every item earlier lists left open"):
  - A2: Clef-Flash's untied `lm_head` is still uploaded to the GPU although no logits are read, and its backbone headers are validated by the codec and again by the backend. Not uploading it needs the capacity plan to count device-resident weights (reported by the backend profile) instead of checkpoint weights.
  - ~~A3: the CUDA memory layout is computed four times during startup~~ (done: `b2f81e9`, `b724916`).
  - A4: delta-rule heads remain per layer, so the delta-net shape is derived per layer per round.
  - A5: Kev's adapter targets are still derived from schema shapes and matched to projections by tensor name.
  - B2: JSON-schema output is decoded for validation and again by the OpenAI layer.
  - B3: `ModelTokenizer::encode` normalizes twice and decodes to check coverage.
  - B4: Clef, Kev and OpenJev still encode constant prompt text per question.
  - B5: top log probabilities use a full sort instead of a partial selection.
  - B6–B8: page tables are uploaded per step, there are per-round CUDA constants, and some small repeats remain.

#### Status of the open items (2026-11-26, late night)
- **Harness orphan fixed (`7d3bb2b`).** A served trial over its time limit returned early through `?` and never interrupted the child `mist serve`, which kept about 29 GB of the GPU and made later CUDA tests fail with `ArenaNotAllocated` (I first misattributed this to another process). `served_trial_failures` now always calls `interrupt_and_wait`; when both the trials and the interrupt fail, `ServedTrialsAndInterruptFailed { trials_error, interrupt_error }` keeps both. Verified on a real over-time run: the GPU returned to 2,144 MiB afterwards. There is no fast deterministic reproduction: the trigger is a trial over 20 s, and the runtime-build failure cannot be provoked.
- **Clef-Flash under local CUDA coverage: measured, not fixable on the host without M5.**
  - The served decision passes on the gate host under coverage (15.9 s with the 20 s limit) and uninstrumented everywhere. On this desktop it runs past 20 s under coverage.
  - Cause, measured with a scratch binary (one 4096→1024 projection of 250 rows, the head's memory projection). It is one of about 4.2 G f64 multiply-adds per decision.
    - Uninstrumented: 1.72 s with one thread, 0.13 s with 24.
    - Under coverage instrumentation: 3.94 s with one thread, 10.9 s with 24.
  - The coverage counter in the inner loop makes each multiply-add increment one shared global, so the threads contend and parallelism makes it slower. `mul_add` is also a libm call, because Heisenberg refuses `+fma` rustflags.
  - The parallel projections were therefore dropped, not committed.
  - No safe host GEMM is available. `matrixmultiply` 0.3.11 (bluss, MIT/Apache, 177M downloads, released 2026-07-14) exposes only `unsafe fn dgemm`, and `unsafe` is confined to the FFI crates.
  - Root fix: the GPU joint head (M5). The backbone's hidden states are already on the device.
- **Spec edits:** the four texts in "History: zero heuristics", step 1, were denied by the permission classifier. The user has to apply them or allow edits to `.claude/rules/`.
- **Round-5 naming verdict applied (`79615c0`):** `mist_decision_engine_tests` became `mist_tiny_decision_engine`.
- **Goal 4, engine (`7121382`):** the decision fork (audit item 8) is decided once, at submission: `PlannedDecisionFork::{Forked { fork_kv_page_count }, Unforked }` travels in `PendingSequence::Decision`, gives the worst case its fork pages, and at admission `DecisionFork::carved_out_of(reserved_kv_pages, planned_fork)` takes the pages; `AdmittedDecision::forks` is gone. Each engine step is planned in one pass (audit item 4): scheduled sequences are collected while planning, and `StepParticipation` is no longer generic.
- **B3 judged:** mist normalizes a text once; the second normalization is inside `tokenizers`' `Tokenizer::encode`, whose `do_pre_tokenize`/`do_tokenize` are private (tokenizers 0.23.2, `src/tokenizer/mod.rs:762-805`). Avoiding it would mean reproducing the library's private pipeline. The decode is the inverse, used for the round-trip check.
- **Round-10 blind naming review, verified and applied (`2e02973`):** `PlannedDecisionFork::of_request`, `DecisionFork::carved_out_of(reserved_kv_pages, planned_fork)` (the preposition pointed at the wrong argument), `StepParticipation::NotScheduled` (a sequence left out by a full token budget is not idle), `TrialsErroredAndInterruptFailed` ("TrialsFailed" collided with `FailedTrial`), `ModelTrialPlan::run_trials_against`, crate `mist_tiny_decision_engine_fixture` (nothing marked it as test support). A second blind round confirmed these at 3–4. Kept after it: `of_request` (the `of_*` constructor convention), and "tiny" in the crate name (the project prefix for tiny synthetic-model fixtures, matching `TinyDecisionEngine`).

#### Third duplicate-computation audit (2026-11-27), each finding verified in the code
- **Fixed:**
  - `30a40ed`: the top-k/top-p maximum taken from its ranking (±0.0 ties give identical weights); the resumable prefix built once (no clone per snapshot node); LM head rows and dtype resolved by the layout (`CudaLmHeadRows`), readout row widths once at load (`CudaReadoutWidths`); Clef output-embedding rows decoded once per decision (entry memo); OpenJev question prompts (`OpenJevQuestionPrompt`) built once per decision and carried across rounds.
  - `4728a45`/`ca3c3cd`: each state slot's fragments resolved once at load (`CudaStateSlotRegions`), a sequence's slot once at planning, the slot byte count from the layout; kernels launched by their fixed position in the kernel list (`CudaKernel::position`, agreement test) instead of a search. My first attempt (a named-field table loaded with `?`) left per-kernel early returns uncovered; gate 18 caught it.
  - `d0c92d8`: pages per sequence stated once in `BackendProfile.max_kv_pages_per_sequence` (the CUDA backend sizes its page tables with it, the capacity plan reads it); `step_capacity` no longer discards a `TryFromIntError` through `.ok()` (`MaxKvPagesPerSequenceExceedsU32`, `MaxContextWithoutKvPages`).
  - `4424b47`: generated tool calls resolve their tool once, from the capture (`GeneratedToolCall { tool, arguments }::validated`; the unreachable `ToolCallOfUndeclaredTool` is gone); chat markers resolved once per vocabulary (`ChatMarkerTokenIds` of `ChatMarkerTokenId::{InVocabulary, NotInVocabulary}`), chat output markers derived from it at startup, a prompt using a missing marker still rejected per request (`MarkerNotInVocabulary { marker }`, new unit test).
  - `cae57d0`: the JSON-object output format compiled once by `GenerationGateway::new` (validator and grammar), copied per request (`TokenConstraint::independent_copy`, llguidance `Matcher::deep_clone`).
- **#9 decided by the user (2026-11-27): "do reorganize them to be optimal, yes". Design (in progress):**
  - **Soundness constraint:** the kernel API is safe Rust over unsafe launches. A launch may skip checks only when its arguments provably passed validation, and an identity check per launch would itself be a repeated inference.
  - **Launch schedule.** The CUDA forward pass becomes a launch schedule, built and validated once at load:
    - `mist_cuda_kernels::launch_schedule::LaunchSchedule`, built by `LaunchScheduleBuilder::new(capacity)` with one validated push per launch;
    - per round, `kernels.run_schedule(&schedule, RoundCounts)` checks the round's counts against the capacity once, then launches every entry with no checks.
    - Validation at capacity covers every smaller round, because each buffer requirement and grid size grows with the counts.
  - **Kernel argument structs:**
    - they own their regions (`CudaDeviceRegion` is Copy; no `'allocations` lifetime), so the schedule can store them;
    - their round-varying counts are generic, `TCount = NonZeroU32`; scheduled entries use `RoundCount::{TokenMultiple(n), Sequences, PageTableEntries, ReadoutRows}`, resolved against `RoundCounts`.
  - **Validation split:** each kernel splits into `validate_*` (the existing checks) and a private `launch_*`. The public checked API (`kernels.attend_heads(args)` …) stays for kernel tests and tools.
  - **Backend:**
    - `CudaForwardPass` turns into the schedule builder, run once at load and stored in `CudaBackend`;
    - per round the backend uploads metadata, then runs the schedule;
    - logits stay per chunk, checking only the chunk's rows against the capacity validated at load.
  - **Single source:** the schedule is derived once from the layout (immutable copies of region descriptors), as the single-source rule allows ("derive it").
  - **Also to fix on the way:** `RoundBatch::new` uses a tuple `zip` and discards a `TryFromIntError` with `.ok()`.
- **#9 implemented (`ea223a1`, gate 22 running).** As designed, with these refinements:
  - **Validation homes:**
    - each argument type validates itself (`AttendHeads::validate`, `LinearRows::validate_{linear_rows,logit_rows,f32_weight_logit_rows}`, `GatherEmbeddingRows::validate_gather_{,f32_}embedding_rows`);
    - `ElementPair` is shared by the element-wise kernels;
    - `BufferRequirement::ensure_held`;
    - the launch limits and kernel descriptors live in `crate::constants`, as Heisenberg H0xx PublicAssociatedConstant requires.
  - **Validated once at push time:** `LaunchScheduleBuilder::push` validates a launch at the capacity, and `finish` seals the schedule. `CudaForwardPass::new` followed by `into_launch_schedule` builds it.
  - **Backend:**
    - `CudaLaunchPlan { forward, readout_gather, logit_chunks }` is built at load;
    - per round: metadata upload, `forward.run`, the readout gather run, then `LogitChunks::launch_chunk` per chunk.
  - **Verification:**
    - all 609 CUDA tests and all 5 served-model trials pass unchanged;
    - eight new tests cover the guards: a launch invalid at capacity, the five counts above capacity, and the two logit-chunk bounds.
  - **Rule fix on the way:** `RoundBatch::new` used tuple `zip` and discarded a `TryFromIntError` with `.ok()`; it now reports `RoundSequenceCountExceedsU32`.
- **`ea223a1` gated (gate 22: EXIT 0, 3× "No errors found") and pushed.**
- **Round-12 blind naming review, verified and applied (`eb3266f`, gate 23 running):**
  - "schedule" collided with request scheduling: `LaunchSequence::replay`, `LaunchSequenceBuilder`, `KernelLaunch`, `CudaLaunchSequences` (field `CudaBackend.launch_sequences`), `CudaForwardPass::{into_launch_sequence, push_launch, push_launches}` with `round_capacity`;
  - `CountExpression::resolve` / `CountValues::ensure_within`, `RoundCount::TokensTimes`, `ChunkedLogitProjection::launch_chunk(kernels, first_input_row, row_count)` and `CudaLogitProjection`, `LogitWeightDtype`, `BinaryElementwiseBuffers { first_input, second_input, .. }`, `BufferRequirement::ensure_satisfied`;
  - errors `…PastStepCapacity`, `KernelLaunchInvalidAtStepCapacity`, `LogitChunkRowsPastChunkCapacity`; descriptor constants `*_KERNEL`;
  - rule fix on the way: the logit chunks are walked by a fold over their first input rows instead of a zipped tuple.
  - Kept: "capacity" in the builder (matches `CudaStepCapacity`), "Past" (the project's limit-check form), `LaidOut`/`NotLaidOut` (mirror `CudaLogitRegions`), `CountExpression::Counts` (matches `RoundCounts`/`ReadoutCounts`).
- **`eb3266f` gated (gate 23 clean) and pushed.**
- **Round-13 blind review, verified and applied (`99beb21`, gate 24 running):**
  - Defect, fixed with a failing test first: a readout gather's tokens past the step capacity were reported as `RoundTokensPastStepCapacity`; now `ReadoutTokensPastStepCapacity`.
  - "sequence" collided with request sequences (`RoundCount::Sequences`): `KernelLaunchList::launch_all` (also avoids CUDA-graph "replay"), `KernelLaunchListBuilder`, `CudaKernelLaunches` (field `kernel_launches`), `CudaForwardPassBuilder::{into_launch_list, push_launch, push_forward_pass, push_layer, push_layers, push_delta_rule}`.
  - The singular/plural pairs read as element/collection: `RoundCountExpression`, `ReadoutCountExpression`, `CountExpression::Values`, `TokensMultipliedBy`; one name `step_capacity`.
  - `BinaryElementwiseArguments` (it holds a count), `chunk_logits()` (one chunk's rows), `LogitInputColumnCountExceedsUsize`, `CudaLogitProjection::{Enabled, Disabled}` (mirrors `CudaLogitReadout`).
  - Rejected: "Past" → "Exceed" (the project's limit-check form: `…PastGridLimit`, `MemoryPastReservation`; "Exceeds" is kept for type-range overflow), renaming the kernel-family descriptor constants (named after kernels that passed round 10).
- **Round-14 blind review, verified and applied (`7c5759a`):** `PerRoundCounts`/`PerRoundCountExpression` (`RoundCounts` sat next to `StepPlan::round_count()`, the number of rounds); capacity variants and tests use "Exceed" (`RoundTokensExceedStepCapacity`, `…_exceeding_the_step_capacity_…`): my round-13 rejection was wrong, the workspace already uses "Exceed" for domain limits (`FixedCostsExceedBudget`, `StateSlotsExceedRemainingBudget`, `WorstCaseExceedsMaxKvPagesPerSequence`) and "PastStepCapacity" reads as "the previous step's capacity"; `CudaStepLaunches` (field `step_launches`), `ChunkedLogitProjection::logit_chunk`, the circular `push_forward_pass` inlined into `into_launch_list`. Kept: `into_launch_list` (the builder has no public push), `CudaLogitProjection::{Enabled, Disabled}` (a load-time choice mirroring `CudaLogitReadout`), `step_capacity` as `CudaStepCapacity` in the backend and `PerRoundCounts` in the kernel lists (one value at two layers).
- **Gate 24 (`99beb21`) was cut by a reboot of the gate host** at 09:36, an orderly shutdown requested by another session finishing a `/home` disk migration (`/root/disk-migration/finalize.sh home`); the workspace and the Hugging Face cache (`~/hf_home` → `/var/cache/mcharytoniuk/hf_home`) are intact. Gate 25 runs on `7c5759a`.
- **Round-15 blind review:** only two renames called necessary. Applied (`13025ca`): the readout gather's source count is `final_hidden_rows` (`ReadoutCountExpression::FinalHiddenRows`, `ReadoutFinalHiddenRowsExceedStepCapacity`), since "readout tokens" and "readout rows" read as one quantity. Rejected after checking the code: renaming `StepLimits`/`CudaStepCapacity` (`StepLimits` is the host-side set of limits every step is validated against, capacity plus cache sizes the forward builder needs for state and KV slots; `CudaStepCapacity` is the capacity alone in device u32 form; both derived once at load and immutable).
- **`7c5759a` gated (gate 25 clean) and pushed.** Round 16 confirmed the readout names; its conditional finding held (the readout gather runs every round, so "PerRound" vs "Readout" split along two axes): `ForwardPassCounts`, `ForwardPassCountExpression`, `ForwardPass{Tokens,Sequences,PageTableEntries}ExceedStepCapacity` (`271e511`, gate 26 running; round 17 confirming the whole set).
- **Round-17 blind review (fresh, broader), verified:** applied (`ec0d530`) trait `Counts` with `type Counts` (one term with the `*Counts` structs), `ReadoutGather*` and field `forward_pass` (count types named after the list they serve), `LogitProjectionWeightDtype`, `logit_chunk_region()`; and, flagged twice (rounds 15, 17) and confirmed in the code, `StepLimits` split by responsibility into `HostStepCapacity` (the step capacity in host indices) and `CudaCacheCounts { state_slots, kv_pages, key_value_slots }`, tokens per KV page one constant (`crate::constants::TOKENS_PER_KV_PAGE`), the vocabulary rows read from the embedding layout (single source); a token's page table index that does not fit usize is `PageTableIndexExceedsUsize` (a `.ok()` had folded it into `KvPageTableTooShort`). Rejected: `CudaLogitProjection::{Enabled, Disabled}` (the server's per-family choice, mirroring `CudaLogitReadout`), `LinearRows` (its rows are activation rows; round 10), `KernelLaunchInvalidAtStepCapacity` (validation also fails on grid and block limits), `sequences` vs "batch rows" (it counts sequences; the capacity is `batch_row_capacity`).
- **Discarded errors found while editing, fixed with failing tests first (`318f638`):** `CudaDeviceRegion::sub_region` folded an offset not fitting u64 and a range past the device address space into `SubRegionOutsideRegion` (now `SubRegionOffsetExceedsU64`, `SubRegionPastDeviceAddressSpace`); `RegionCopy::remainder_after` turned a sub-region failure into "no remainder", which would silently end a state copy early (now `pairing` returns `Result`, `RegionCopyRemainderNotCarved`, backend `StateCopyNotPaired`); the driver's `device_address` duplicated `sub_region`'s arithmetic (now `copy_{from,to}_device` use `sub_region`, `Copy{From,To}DeviceRangeOutsideRegion(CudaDeviceRegionError)`). Remaining `.ok()` uses are `checked_*` Option conventions, array conversions whose error is the input value, and senders to receivers a client dropped (judged in the whole-project audit).
- **Gate 26 (`271e511`) was cut by a second reboot of the gate host (09:51, recorded as a crash) while the other session ran `/root/disk-migration/finalize.sh var`.** The Hugging Face cache (under `/var/cache`) survived intact (25 GB, six repositories). Gate 27 runs on `ec0d530`.
- **One unexplained local CUDA test-run failure** (before `ec0d530` was committed; nextest kept no record); six later full runs passed. The desktop GPU is shared with the compositor and Discord while some tests reserve the 28 GiB budget; not confirmed as the cause.
- **Previously open (#9):** every kernel launch re-checks constant shapes (12 checks in 5 kernels) and constant buffers (weights, KV slots, states) against constant dimensions. Validating once requires typed, validated kernel geometries produced by the memory layout (kernel argument types in a pure crate shared by the layout and the kernels), touching all 17 kernel APIs, 16 launch sites and 21 kernel test files; copying regions into prepared launches would duplicate the layout's data.

#### Clef joint head on the GPU (user decision 2026-11-27: "GPU joint head now")
- **Why now:** gating is local-only (the user is changing 192.168.2.70). On this desktop, `make coverage.cuda` fails only because the Clef-Flash served trial runs past 20 s under instrumentation. That is the host f64 joint head: 4.2 G sequential fused multiply-adds per decision.
- **Where the cost is (measured from the code):** every multiply-add over all prompt tokens is a layer norm or an affine map of a token's final hidden state:
  - `hidden_norm` (LN, 4096) then `memory_projection` (4096→1024);
  - per evidence-routing layer (2), `memory_norm` (LN) then the key and value rows of `in_proj` (1024→1024 each);
  - per field-decoder layer (4), the cross-attention key and value rows of `in_proj` over the raw memory.
  - Everything else is per field or option (a few vectors).
- **Design: a model-declared readout program executed by the backend.**
  - New production crate `mist_readout_program`:
    - `ReadoutProgram { input_width, steps, outputs }::new` validates that each step reads an earlier plane, that widths agree, and that outputs exist (`ReadoutProgramError`);
    - `ReadoutStep::{LayerNorm(ReadoutLayerNorm { input, weight, bias, epsilon }), Affine(ReadoutAffine { input, weight, bias: ReadoutBias::{Rows, Zero} })}`;
    - `ReadoutTensorRows { tensor_name, first_row, row_count }` (a row range of a checkpoint tensor, so the key and value rows of a packed `in_proj` can be referenced);
    - plane 0 is the final hidden state, step i writes plane i + 1, and a readout vector is the concatenation of the output planes.
  - The f64 executor is a production crate shared by the reference backend. It uses the same `LayerNorm` and `AffineMap`, so reference results stay bit-identical to today's host head.
  - CUDA executes the program with kernels on the gathered readout rows, chunk by chunk:
    - `layer_norm_rows` (BF16 or F32 in, F32 out) and `affine_rows` (F32 in, BF16 weight rows, F32 bias, F32 out), each verified against f64 within derived rounding bounds;
    - program weights and plane workspace laid out at load and counted in the backend profile, so the capacity plan includes them.
  - Clef:
    - `ClefHeadLayout::readout_program()` declares the program;
    - the head checkpoint is validated once and shared;
    - `ClefJointHead` reads only the tensors and rows the host still needs (the query rows of `in_proj` via `read_spans`), and consumes the program's planes: the normalized hidden states plus key/value planes per layer.
  - The Backend trait does not change: the program is a load-time property of a backend, like `CudaLogitReadout`.
- **Refined (after commit B, `69a3862`, kernels done):**
  - **Crates:**
    - `mist_readout_program` (production) holds the IR, private fields, `new` validation and `plane_widths()`.
    - `mist_readout_program_reference` (test crate) holds `ReferenceReadoutProgram::{read(program, &ValidatedSafetensorsCheckpoint), execute(hidden_state)}`, built from `LayerNorm` and `AffineMap` sliced exactly as the head does today.
    - The reference backend gets `ReferenceHiddenStateReadout::{FinalHiddenStates, Program}`.
  - **Clef:**
    - `ClefHeadLayout::readout_program()`.
    - `ClefJointHead::read(&ValidatedSafetensorsCheckpoint, layout)` reads the host tensors only: the query rows of the routing and cross-attention `in_proj` via `read_spans`.
    - `MultiHeadAttention` attends to supplied keys and values. Decoder self-attention keeps its own key and value projections.
    - `question_logits` takes the per-token readout vectors (normalized hidden state, then key and value per routing layer, then per decoder layer).
  - **CUDA:**
    - The layout adds the program's weight uploads (BF16 rows; F32 norm weights and biases) and a plane workspace for one chunk of `batch_row_capacity` rows.
    - Per chunk: copy the chunk's readout rows into the fixed plane-0 workspace (`copy_within_device`), run one `KernelLaunchList` validated at the chunk capacity, then download the output planes.
    - An affine step reading plane 0 (BF16) is rejected at layout (`ReadoutAffineOfFinalHiddenStateUnsupported`).
  - **Wiring:** the head checkpoint is validated once by the server or fixture, then shared by the codec (host tensors) and the backend (program tensors).
- **Commits:**
  - A: IR, f64 executor, reference backend and Clef refactor, with the CUDA backend running the f64 executor on downloaded rows in the interim. Results are bit-identical.
  - B: the two CUDA kernels with bound tests.
  - C: the CUDA program layout and execution, replacing the interim path, plus capacity accounting.
  - Push A–C together after the local gate passes, including `coverage.cuda`.

- **Implemented (local commits, not yet pushed):**
  - `69a3862` kernels: `layer_norm_rows`, `f32_layer_norm_rows` and `affine_rows`, with bound tests.
  - `812e0f7` adds `mist_readout_program`, the reference executor, Clef on the program, the CUDA layout and per-chunk execution, and the server wiring. Notes:
    - The IR widths are `NonZeroU32` and `first_row` is `u32`, since the kernels count in u32; the host converts once.
    - Each chunk's readout rows are copied into the fixed plane-0 workspace, then one launch list validated at the chunk capacity runs.
    - An affine over the BF16 final hidden states is rejected when the backend builds its launches (`ReadoutAffineOfFinalHiddenStateUnsupported`, tested); the layout only checks the program's input width.
    - The tiny Clef head fixture is now BF16, like the published Clef-Flash head. The device path uploads BF16 affine weights, and any other dtype is the typed `WeightNotExactInBf16`.
    - The head checkpoint is validated once; `ClefJointHead::read`/`ClefDecisionCodec::read` take the program, which is computed once.
  - All 627 CUDA and 543 default tests pass, and clippy and Heisenberg are clean.
  - A slip I fixed: adding workspace members had re-resolved and upgraded unvetted third-party crates in `Cargo.lock`. I restored the committed lock and added only the new crates offline.
- **Outcome (2026-11-27, 11:5x): gated locally and pushed (`ec0d530..3fa6dc1`).**
  - Gate 30 on this desktop: `make fmt.check clippy clippy.cuda heisenberg.check test.models test.models.cuda test test.cuda coverage coverage.cuda`, EXIT 0, 3× "No errors found"; 543 default and 627 CUDA tests.
  - Clef-Flash served decision: 2.41 s uninstrumented (was 12.2 s), 3.55 s under CUDA coverage (was over the 20 s limit). The earlier gate-29 timeouts of the checkpoint trial were I/O contention from a 116 GB `mc` copy; with the copy finished it takes 1.65–2.74 s.
  - Round-19 renames (`1bf896c`) and round-20 renames (`3fa6dc1`): `CudaReadoutStepRegions.output_disposition`, `ClefReadoutPlanes.{evidence_routing_layer_keys_and_values, field_decoder_layer_keys_and_values}`. Round 20 found no necessary renames; kept: `FinalHiddenStates` (the program's input plane, named like the backend's readout), `MultiHeadAttention::attend(query_inputs, keys, values)`.
- **Status of every item earlier lists left open (checked in the code, 2026-11-27 midday):**
  - Closed: A2 memory half (`d7c700f`, `3b9ad62`); A3 (`b2f81e9`, `b724916`); A4 (`fec99b8`); A5 (`82fc578`); B2 (`ValidatedOutput`); B3 (judged: the second normalization is inside tokenizers' private pipeline); B4; B5 (partial selection); B6 token ids and audit 7 (`e067745`); audit items 4 and 8 (`7121382`); audit 5 `is_decoding` and `generated` (now `SequenceTokenCounts { prompt, known, cached }`); per-round CUDA constants (`30a40ed`, `4728a45`, `ea223a1`); the `mist serve` process test load time (`04de265`); Clef-Flash under local CUDA coverage (`3fa6dc1`, gate 30).
  - Fixed now (gate 31): a decision row's readout offsets were turned into suffix offsets with `saturating_sub` and back into row offsets every step; an offset inside the shareable region was silently clamped to the first suffix token (reproduced by `shared_prefix_ends_before_the_first_token_a_row_reads_out`). One `DecisionRowReadout { FinalHiddenStates { row_token_offsets }, LastTokenLogits }` in row coordinates, the shared prefix ends before the first token a row reads, the engine rejects an offset in the shared prefix (`DecisionRowReadoutOffsetInSharedPrefix`); audit 5's last repeat (the next cached token count, computed by the caller and again by `ResidentSequence::plan_step`) is one `StepTokenSpan` per step.
  - B6 page tables: done (`83e61b4`, gate 36, pushed).
  - Round 23 (blind, verified): `KvPageTableResidency::{NotResident, Resident}` (one axis), `make_assigned_kv_page_tables_resident` ("record" read as logging), pushed as `acd19c4` after gate 37. Kept: `kv_page_table_offset` (same unit as `token_page_table_offsets`), "NotCarved" (the project's verb: `ReadoutChunkNotCarved`, `RegionCopyRemainderNotCarved`).
  - Goal 5 sweep (production crates, every string-inspecting call): only test assertions, exact format tags (pickle `"storage"`, the SSE `data:` field in the test client), exact set lookups and the requested regular-expression grammar.
  - Goal 6 fix (`9315508`): the Clef-Flash checkpoint trial read the joint head and about 2 GB of output embeddings inside its timed body, so host IO counted toward the test (it timed out under a concurrent 200 GB copy). Clef prompts now render from `ClefPromptFormat::render_decision_rows(tokenizer, request)` like Kev and Decision-2.0; the trial (`clef_prompt_rendered_with_the_published_clef_flash_tokenizer_spans_every_question`, 3 ms) uses the provisioned tokenizer; the full codec read stays covered by the untimed served load and `tiny_clef_decision_engine`.
  - Round 22 (blind, verified): `kv_page_table_offset` (was "first entry", read as a page id), `NotAssigned` in both enums, `recurrent_state_fragments`, `kv_page_table_region` ("row" collided with batch and decision rows), `upload_assigned_kv_page_table`, `record_assigned_kv_page_tables`, test `kv_page_table_longer_than_max_kv_pages_per_sequence_is_rejected`. Kept: `resident_kv_page_tables` (mirrors `KvPageTableSource::Resident`), `shareable_prefix_length` (same unit as `shared_prefix_length` beside it), `next_cached_token_count` (existing commit field).
  - My mistake during B6: inserting a module line with sed detached `cuda_state_slot_regions` from its `#[cfg(feature = "cuda")]`, and I dismissed the language server's correct errors as configuration noise; gate 32 caught it.
  - Still with the user: the four spec edits (the permission classifier denied them twice). They are ready as `/tmp/claude-1026/-home-mcharytoniuk-workspace-intentee-mist/95b5d0ff-9ab9-4353-aa65-df0e5e2c2233/scratchpad/spec_edits.patch` (checked with `git apply --check`); the code already behaves as they state (CUDA pages are 64 tokens; the queue bound, verbatim chat text with added-token rejection and the no-heuristics rule are implemented and tested).
  - Re-checked in the code (2026-11-27, afternoon): B2 (JSON-schema output decoded once in `validate_output`, `decode_output` reuses its pieces), audit 7 (the gateway only maps the engine's prompt-id rejection), Clef head (`projected_global` once per round, output-embedding rows memoized per decision). Judged not a duplicate: the validator's `text_pieces.concat()` and the response's join are copies of one decoded text, as the earlier page-table copies would be without their repeated validation.
- **B6 page tables, design:** a sequence's KV page table is fixed from admission to its end, yet every step clones it into `ScheduledSequence`, the CUDA backend re-validates every page against the cache (`KvPageOutsideCache`, `KvPageTableLengthExceedsU32`) and uploads it again every round.
  - `mist_backend::KvPageTableSource::{Assigned { kv_pages }, Resident}` in `ScheduledSequence.kv_page_table_source`, mirroring `RecurrentStateSource`.
  - Engine: `ResidentSequence` sends `Assigned` on its first planned step and `Resident` after (an explicit residency enum, no second copy of the table).
  - Reference backend: page tables kept per state slot; `Resident` on a slot without one is `KvPageTableNotResident`.
  - CUDA: the workspace page-table region (batch rows × pages per sequence, unchanged size, so the capacity plan is unchanged) becomes one resident row per state slot; each slot's row and its first entry are resolved once at load with its fragments; an assigned table is validated once and uploaded once into its row; a host copy per slot computes KV write slots; per round only `token_page_table_offsets` (the slot's first entry) is uploaded. The per-round page-table count, its capacity check and `StepPageTableEntriesPastCapacity`/`ForwardPassPageTableEntriesExceedStepCapacity` disappear with the per-round table.
#### Closing audits (2026-11-27, afternoon) and the backlog they produced
User rule (2026-11-27): "pick solutions that are never ambiguous, that are always deterministic, treat any kind of ambiguity, guessing or heuristics as an issue". User decision: batch rows follow memory (a model's CUDA batch rows are the most state slots its budget holds beside one full-context request, at most 256; the workspace is laid out for that many rows; state slots equal batch rows).

Done before the backlog: spec edits applied (`d93e8c2`, user approved); blind review of all ~1,400 public names (two fixes: `reserve_sequence`/`release_sequence`/`SequenceReservationOutcome`, `TensorByteRange { offset, length }` with `read_ranges`, which also removed a tuple).

Backlog, each verified in the code (H = ambiguity/heuristic, D = duplicate computation):
- H1 batch rows follow memory (deterministic search over the real layout); `with_most_state_slots` lowering goes away.
- H2 the device must report the compute capability the kernels are built for and at least the profile's budget.
- H3 one pinned CUDA toolkit version: the build checks nvcc against it, the runtime compares the driver against the same constant.
- H4 Kev and Decision-2.0 heads: head width checked against the backbone at load, every readout vector's width checked at the codec boundary (no `zip` truncation).
- H5 the engine requires exactly the readout vectors it requested (typed error instead of `last()`/continue).
- H6 the stop token travels typed to the gateway instead of being dropped by position.
- H7 assigned token ids come from the tokenizer's declared vocabulary and added tokens, not from empty byte strings.
- H8 a tool parameter schema must declare exactly one JSON type.
- H9 one JSON Schema draft (2020-12) for validation; a schema declaring another draft is rejected.
- H10 a warm-up that fails does not report Ready.
- H11 every declared end-of-generation id is allowed when a grammar may end, not one picked of several.
- H12 llguidance tokenizes with the model's tokenizer, not an approximate one.
- Verified not issues (llguidance 1.9.1 source): H11 every registered end token is allowed (`tokenparser.rs:538-540`, `matcher.rs:193-196` returns the whole `eos_token_set`); H12 the approximate tokenizer is never reached (fast-forward tokens off by `InferenceCapabilities::default()`, non-canonical env disables forcing, mist never calls `process_prompt`/`compute_ff_tokens`).
- Goal 8 (user, 2026-11-27): no memory leaks or orphaned resources, even on failure. H13 the trials harness: `mist serve` is spawned through `setpriv --pdeathsig INT` from the harness's main thread, so any harness death interrupts it and it writes its coverage profile; the serving address is bound by `mist serve` itself (`127.0.0.1:0`) and read from its announcement, removing the reserve-then-rebind port race. Then a project-wide audit of failure paths for unreleased device memory, contexts, modules, threads, processes and files.
- D1 Clef field norm once per question. D2 withdrawn after gate 38: for a request without log probabilities every token is `Omitted`, so the builder yields no entries and its lazy offset scan never runs; nothing is computed, and the arm is the omitted-request path.
- D3 the KV-write kernel derives each token's slot from the resident page table, as attention does (no host slot computation).
- D4 snapshot page fragments resolved once per page at load; the snapshot size check once at load.
- D5 the readout program's input planes resolved and its returned width taken once, at layout.
- D6 attention and delta-net widths, rotated pairs and hidden row bytes derived once.
- D7 kernel launch shapes fixed when the launch list is built.
- D8 repeated integer conversions (fork pages/tokens, next cached count, vocabulary width, logit chunk rows, plan counts, OpenJev label ids).
Kept after verification (sources recorded above): Decision-2.0 temperature 1 and score bias per listed level count; OpenJev calibration, option and context limits; Clef empty-instruction substitution; step budget and batch rows from vLLM's defaults; the device identity by exact name; per-question prompt encodes (different strings); the encode round trip; tokenizers' internal normalization (vendored); per-request rendering of Clef option labels; component-boundary validation in the backend (it guards device memory).

#### 2. Duplicate computation (goal 4)
Accepted after checking the code; the fixes are grouped.

**A. Load once (startup):**
1. **Tokenizer:** `tokenizer.json` is read and parsed once. One parsed document feeds both `ModelTokenizer` and `TokenByteTable`, and the codec `read` constructors take the opened `ModelTokenizer`. `TokenByteTable` keeps llguidance's byte vector for the grammar factory instead of converting twice. The end-of-generation ids are checked once.
2. **Checkpoint headers:** shard headers are validated once (`ValidatedSafetensorsCheckpoint`), and the codec and the backend share them.
   - Clef reads `lm_head` once.
   - A decision codec declares its row readout. When no logits are read (Kev, Decision-2.0, Clef), an untied `lm_head` is not uploaded: `LmHeadLayout` gains that case, and the backend rejects logit readouts against it with a typed error.
   - The safetensors header is parsed in one stage (map visitor).
   - Each shard is opened once per upload pass.
   - One Hugging Face client serves every pin.
3. **Memory layout:**
   - The CUDA layout is computed once, with fixed regions at offsets.
   - `BackendProfile` carries what the layout measured: fixed bytes, bytes per KV page and bytes per state slot. `CapacityPlan` derives from the profile and the device budget alone, so `ModelMemoryFootprint`, the repeated consumed schema and `checked_cache_bytes` leave the CUDA path.
   - `load` takes the planned layout, adds the caches and rebases once. The profile, step capacity and pages per sequence are each computed once.
4. **Model-wide layouts:** `DecoderLayout` states the attention and delta-rule head layouts and the rotary layout once per kind. Rotary frequencies are uploaded once; static widths are fixed at load, and per-round shapes are computed once per round and kind.
5. **Kev:** targets are derived from the decoder layout's projections in one pass, so there is no second shape derivation and no name matching.
6. **Engine startup:** `SequenceMemoryReservations` is built once and cloned for the queue ledger, and the typed step limits are converted once.

**B. Serve once (runtime):**
1. **Grammar:** the engine hands the constraint's captures back with the generation (whole and streamed), so there is no grammar replay. Tool calls come from captures only, and captures are read from an offset rather than cloned.
2. **Output:** `generate` returns the decoded output once.
3. **Encoding:** `ModelTokenizer::encode` normalizes once (a tokenizer without a normalizer encodes the normalized text) and checks coverage through offsets, not by decoding. The tokenizers API must be checked first.
4. **Constant text is encoded once at construction:**
   - Decision-2.0's suffix and the "No"/"Yes" payloads; Clef's constant pieces; Kev's "no"/"yes"; OpenJev's tail.
   - Repeated option texts are memoized per request.
   - Chat marker ids are resolved at startup.
5. **Sampling:**
   - The log normalizer is computed once per token.
   - The vocabulary filter's index list is computed once.
   - Top-k uses partial selection with the same tie order (logit descending, then token id ascending).
   - The top-k/top-p sampler takes its maximum from the ranking.
6. **Page tables:** they stay resident per state slot on the device, uploaded at admission. Prompt ids are validated once, at admission, and carried as a typed id.
7. **CUDA backend:** per-round constants are computed at load, and state-slot fragments once per slot.
8. **Small repeats:**
   - Clef: the global projection and per-question constants are hoisted, and rows and field norms memoized.
   - Engine values from steps and commits are carried rather than recomputed.
   - HTTP: character counts and logprob strings.
   - OpenJev: options once, no discarded softmax.
   - The UTF-8 prefix is sliced instead of rescanned.

**Rejected:**
- Decision-2.0 and OpenJev prompt prefixes per question: each question's published prefix is a different string, so the inputs differ.
- JSON Schema re-validation of grammar output: the grammar and chat specs require it.
- The queue head's prefix walk: the cache changes between calls.

#### 3. Heuristics (goal 5)
- Device selection is done (uncommitted): exactly one visible device, chosen by `CUDA_VISIBLE_DEVICES`, and a typed error otherwise.
- The production sweep finds only exact typed lookups (ids, device names, tensor and archive keys) and numeric searches.

#### 4. Order and verification
1. Commit device selection after the gate.
2. Build the harness: vet `linkme`, add the two crates, migrate the tests, add the nextest override.
3. Clef performance (1.), then all five `Served` trials.
4. Duplicate-computation batches A and B, each preserving behaviour; the existing tests pass unchanged, with renamed APIs.
5. Blind naming review of this round's names.

Every step:
- `make fmt clippy clippy.cuda test test.cuda heisenberg.check coverage coverage.cuda` is clean;
- each verified step is committed and pushed to `main`, never force-pushed.

**End to end:**
- `cargo nextest run --features cuda -p mist_model_trials` runs one phase per model.
- Each phase loads its model once, prints per-trial durations that exclude loading, and passes. That includes Clef-Flash.
- A machine without the models downloads them on the first run, with no `mist fetch` step.

### History: zero heuristics (2026-11-25)

#### Context
You asked for:
- no string heuristics anywhere in mist;
- nothing that reproduces templates or Python specifics, or anything similar;
- "no heuristics of any kind" written down as a rule.

Your answers:
- message text that contains a control token is a hard error;
- the per-step token budget is my call;
- prefill splits on the backend's KV page size.

I swept every string-inspecting call in the workspace (`starts_with`, `ends_with`, `split`, `trim`, `find`, `contains`, and `==` or `!=` against string literals).

| Site | Verdict | Change |
|---|---|---|
| `mist_chat_prompt_qwen3_5/src/trim_python_whitespace.rs` | Reproduces Python's `str.strip` | Delete it. Content and reasoning are rendered verbatim |
| `chat_template.jinja` in the `Qwen3_5_0_8b` pin, plus `CheckpointFileRole::ChatTemplate` | Exists only for template parity | Remove both. Drop the `mist_chat_prompt_qwen3_5_tests` workspace member (the planned Jinja parity crate); minijinja is never added |
| `Qwen3_5Architecture::ignores_checkpoint_tensor`, which takes `name.split('.')` and matches the `mtp` / `model.visual` prefixes | String heuristic. It also breaks the models spec, which says ignored tensors are explicit "with the expected element format and shape" | Explicit ignored-tensor schema (step 4) |
| `SafetensorsShardHeader::read`, which filters `name != "__metadata__"` | String comparison | Typed header document (step 5) |
| `ModelTokenizer::encode` | Inconsistent. Text that spells a special token encodes as plain text, while text that spells a non-special added token (`<think>`, `<tool_call>`, …) becomes a control token | Reject any added-token id produced from text (step 2) |
| The lookup test's `local_path.ends_with("LICENSE")` | Loose suffix check | Exact equality with the downloader's result (step 6) |

**Kept, because each is an exact typed lookup and not a heuristic:**
- `SupportedModels::variant`, an exact served-model-id match;
- `ModelTokenizer::token_id`, an exact vocabulary lookup of a marker;
- `if name == "…"` exact expectations in tests;
- `split_at` on numeric slices in the oracle;
- tokenizers' `fancy-regex` feature, which runs the pre-tokenizer that the pinned `tokenizer.json` declares.

#### Steps
1. **Rules.** Specs are the project's rules.
   - `mist_strictness.md`, add: "Nothing is decided by a heuristic: structure comes only from typed fields, token ids and the declared formats of files; text is never matched, trimmed or rewritten to infer it, and no template engine's or other language's behaviour is reproduced."
   - `mist_chat.md`, add: "Message text is rendered verbatim; text that encodes to any added token of the vocabulary is rejected."
   - `mist_scheduling.md`: "multiples of 64" becomes "multiples of the backend's KV page size".
   - `mist_capacity.md`: apply the admission-queue wording approved earlier, whose edit permissions blocked: "Requests that do not fit wait in a first-in-first-out queue that holds at most one device's worth of worst-case reservations, in KV pages and state slots; a request that does not fit in it is rejected as over capacity."
2. **Tokenizer** (`mist_tokenizer/src/model_tokenizer.rs`).
   - Drop `set_encode_special_tokens(true)`.
   - In `open`, take the ids of every added token, special or not, from `Tokenizer::get_added_tokens_decoder`.
   - `encode` returns `TokenizerError::AddedTokenInText { token_id, token }` when its output contains one of them.
   - Tests: `special_token_text_inside_content_encodes_as_plain_text` becomes `special_token_text_inside_text_is_rejected` (`<|im_start|>`); add `non_special_added_token_text_inside_text_is_rejected` (`<think>` 248068).
3. **Chat prompt** (names already blind-reviewed once).
   - **`mist_chat_prompt`** (was `mist_chat_dialect`):
     - `ChatMessage::{System, User, Assistant { content, reasoning }, ToolResponse}`;
     - `ChatMarker::{MessageStart, MessageEnd, ThinkStart, ThinkEnd, ToolResponseStart, ToolResponseEnd}::token_text`;
     - `ChatPrompt::{push_marker, push_text, encode}`, which merges adjacent text so "\n\n" encodes as the model's single token;
     - `ChatPromptError::{MarkerNotInVocabulary, TextEncodingFailed}` (sources typed);
     - `ThinkingMode`.
   - **`mist_chat_prompt_qwen3_5`:**
     - `Qwen3_5ChatPromptRenderer::render_with_generation_prompt(messages, thinking_mode)`. It renders verbatim, and its structure depends only on message variants and positions:
       - ChatML turns;
       - reasoning is kept only in assistant turns after the last user message;
       - consecutive tool responses are grouped into one user turn;
       - the generation prompt has an empty think block when thinking is off.
     - Errors: `NoMessages`, `NoUserMessage`, `SystemMessageNotFirst { index }`, `ToolResponseWithoutPrecedingAssistant { index }`.
     - No string inspection at all.
   - **Tests.**
     - Inline in the renderer crate, using the cached Qwen3.5-0.8B tokenizer through `cached_qwen3_5_0_8b_paths_for_role`. Each one renders, encodes, decodes and compares with the exact expected ChatML text. That comparison is unambiguous because text can no longer produce a marker id.
     - Cases: one per thinking mode; a system message; historical reasoning dropped; tool responses (grouped, closed before the next assistant turn, closed at the end); one test per error variant.
     - In `mist_chat_prompt`: a marker encodes to its single id.
4. **Explicit ignored tensors.**
   - `ModelArchitecture::ignores_checkpoint_tensor(&str) -> bool` becomes `checked_ignored_tensor_schema() -> Option<TensorSchema>`.
   - `Qwen3_5Architecture` gains two dimension structs:
     - `Qwen3_5VisionEncoder { block_count, hidden_size, intermediate_size, input_channels, temporal_patch_size, patch_size, position_embedding_count, spatial_merge_size }`;
     - `Qwen3_5MultiTokenPrediction { layer_count }`.
   - The 0.8B states 12, 768, 3072, 3, 2, 16, 2304, 2 and 1. I checked these against the published header: 153 vision and 15 MTP tensors, all BF16; with the 320 required tensors that makes 488 in total.
   - `Qwen3_5TensorName` gains MTP and vision variants (layer, block, merger, patch embedding, position embedding). The MTP layer's entries come from the same builder as a full-attention decoder layer.
   - `ValidatedSafetensorsCheckpoint` validates ignored entries exactly like required ones (present, dtype, shape, byte range inside the shard) and doesn't keep them. It gets new variants `IgnoredTensorMissing { name }` and `IgnoredTensorSchemaArithmeticOverflow`.
   - The tiny fixture gets tiny vision dimensions, and `SyntheticSafetensorsShard::generate_contents` writes both required and ignored entries.
   - Tests:
     - `vision_and_multi_token_prediction_tensors_are_ignored` is rewritten to assert those same names appear in the ignored schema with their dtype and shape;
     - add `ignored_tensor_absent_from_every_shard_is_reported_missing` and `ignored_tensor_stored_in_another_shape_is_rejected`;
     - the existing published-header test then covers all 488 real tensors.
5. **Safetensors header.**
   - `SafetensorsShardHeader::read` deserializes a typed document: `__metadata__` is the format's optional string-to-string map, and the remaining keys are tensor entries, each still parsed with its name for `TensorEntryUnparsable`.
   - New test: `metadata_that_is_not_a_string_map_is_rejected`.
6. **Downloader and lookup.**
   - `HuggingFaceDownloader::download_into_cache` returns the `LocalCheckpointFiles` it resolved instead of dropping them.
   - `cached_pinned_file_resolves_to_its_local_path` asserts that the lookup result equals that value.
   - `mist fetch` behaves as before.
7. **Blind naming review** of every new name:
   - `checked_ignored_tensor_schema`;
   - the vision and MTP structs and name variants;
   - `IgnoredTensorMissing` and `AddedTokenInText`;
   - a second round on the chat crates.
8. **Scheduler decisions**, recorded for when it is built:
   - `BackendProfile` gains a per-step token budget that each backend states from its own kernel and graph-bucket limits;
   - prefill chunks are aligned to `tokens_per_kv_page`.

   **Future text features follow the same rule:**
   - tool declarations are serialized by serde_json, with no emulation of Python's `json.dumps`;
   - tool-call output is parsed by the same grammar that constrained it, never by string matching.

#### Verification
- `make fmt clippy test heisenberg.check coverage` are all clean.
- A final sweep of production code for string-inspection calls finds only the exact lookups listed as kept.

#### Outcome (2026-11-25)
- **Steps 2–6 are done.**
  - 104 tests pass, and fmt, clippy, `heisenberg.check` and `coverage-check` are clean.
  - The sweep finds only exact lookups.
- **Step 1 (specs) was denied again by the permission classifier.** The user has to apply the four spec texts above.
- **Departures from the plan:**
  - Real-tokenizer tests moved to the new test crate `mist_tokenizer_tests` (`cached_qwen3_5_0_8b_tokenizer`). Without that, the helper would have been duplicated between the tokenizer and chat crates.
  - `Qwen3_5ChatPromptRenderer` carries `thinking_mode` as a field, because clippy rejects the `unused_self` of a unit struct.
  - The ignored schema is validated after the required tensors, which keeps the existing error order.
  - The synthetic shard writes ignored tensors first.
  - `located_tensor_bytes_match_the_written_data` reads the embedding's range from its header entry.
  - New test: `architecture_whose_ignored_tensor_shapes_exceed_u64_is_rejected`.
  - `FiniteLogits::highest` was moved before `token_logits`, because Heisenberg's MethodOutOfOrder flagged it.
- **Round-2 blind naming review, verified and applied:**
  - required becomes consumed, matching the spec: `checked_consumed_tensor_schema`, `ConsumedTensorMissing`, `ConsumedTensorSchemaArithmeticOverflow`, `TensorNeitherConsumedNorIgnored`;
  - `TextNotTokenizable`, and the field `AddedTokenInText.token_text`;
  - `checked_merger_hidden_width` and `checked_query_key_value_projection_width`;
  - `Qwen3_5VisionEncoderTensor` / `Qwen3_5VisionEncoderBlockTensor`, with the name variants `VisionEncoder` / `VisionEncoderBlock`;
  - `ToolResponseNotDirectlyAfterAssistant`;
  - `TokenizerRoleNotExactlyOneFile`.
- **Rejected after checking the code:**
  - The claim that the tokenizer is found by file name. The pin role is typed.
  - The claim that marker, added token and vocabulary are one concept. They are three nested sets.
  - Adding "Weight" to MTP tensor names, which would break the layer-tensor convention.
  - Renaming `checked_*`, `cached_*` and `download_into_cache`, which passed earlier rounds.
- **Final state:** 104 tests; fmt, clippy, `heisenberg.check` and `coverage-check` are clean.

#### Prefix sharing design (user decision 2026-11-26: also cache prefixes after their requests finish)
- **Unit.** A full KV page of prompt or generated tokens is a node in a prefix tree, keyed by its parent node and the page's token ids. Partial pages are never shared.
- **Recurrent state.**
  - Hybrid models resume a prefix only from a snapshot of the recurrent state at a page boundary.
  - Snapshots are stored in pages of the KV pool, `ceil(bytes_per_state_slot / bytes_per_kv_page)` pages each; this keeps "the rest becomes whole KV pages" true.
  - They are taken every `snapshot_interval_pages` = the same ceiling, so snapshot memory is at most the KV memory of the prefix it serves.
  - Models without recurrent state need no snapshots; their interval is one page.
- **Backend interface.** Each `ScheduledSequence` carries:
  - `recurrent_state_source`: `Empty` at position 0, `StateSlot` to continue, or `Snapshot { kv_pages }` to resume a cached prefix;
  - `recurrent_state_snapshots`: `{ position, kv_pages }` entries to save as the chunk passes those positions. Chunked GDN prefill computes these states anyway.
- **Admission.**
  - Worst-case pages = KV pages for prompt plus maximum output, minus the full pages shared from the cache, plus snapshot pages for each snapshot boundary in the prompt. Deterministic per request and cache state.
  - Free pages = unreserved pages plus cached pages no admitted request references.
  - Evictable pages are reclaimed least-recently-used first, only when a reservation needs them.
  - The queue bound stays one device's worth, counted without sharing.
- **Engine.**
  - On admission, match the longest cached prefix that ends at a snapshot, reference its pages, start `cached` at the matched tokens, and resume from the snapshot.
  - As prefill completes full pages and snapshot boundaries, register them in the tree.
  - On finish, drop the references; the pages stay cached until evicted.
- **Spec wording to propose to the user:**
  - capacity: admission counts the shared full pages once and treats unreferenced cached pages as free;
  - scheduling: unreferenced cached prefixes are evicted least-recently-used first, only to admit requests.
- **Steps:**
  1. backend interface plus reference backend;
  2. prefix tree with LRU (pure, unit-tested);
  3. reservations and admission accounting;
  4. engine integration with a test that shared and unshared prompts generate identical tokens and that the second request computes fewer tokens.

#### Done 2026-11-26 (every check clean, 159 tests)
- **Prefix sharing.**
  - Crates: `mist_prefix_cache` (a page tree, retain and release, LRU leaf eviction) and `mist_kv_memory` (`KvMemory::{reserve_sequence, cache_filled_kv_page, cache_state_snapshot, release, try_reserve_state_snapshot_pages}`).
  - The admission controller now reserves on `KvMemory`.
  - The engine resumes from snapshots and registers filled pages. Snapshots only use spare pages, so they never reduce admission capacity.
  - The backend interface carries `RecurrentStateSource::{Zeroed, Resident, Snapshot}` and `recurrent_state_snapshot_saves`.
  - Engine tests check that output is identical with and without the cache, and that fewer tokens are computed.
- **Grammars.**
  - Interface crate `mist_token_constraint`: `OutputGrammar::{Lark, JsonSchema, RegularExpression}`, plus `TokenConstraint` with an associated error type.
  - `mist_token_constraint_llguidance` (llguidance 1.9, vetted):
    - token bytes come from the pinned `tokenizer.json` through llguidance's own extraction;
    - every added token is marked special, so text never produces control tokens;
    - masks are computed with `compute_mask_or_eos`.
  - The engine is generic over the constraint type, and `FiniteLogits::retaining` drops disallowed tokens.
  - Stop tokens are never fed to the grammar.
  - Per-request failures surface as `GenerationEvent::GenerationFailed { failure: Sampling | TokenConstraint }`.
- **Done afterwards** (189 tests, every check clean):
  - `mist_output_validator_json_schema` (jsonschema 0.61.2, default features off, the newest release at least two weeks old);
  - `mist_token_byte_table` (`TokenBytes::{Text, Control, Unassigned}` from the pinned `tokenizer.json`);
  - `mist_incremental_text_decoder` (exact UTF-8 streaming; control tokens reported by id);
  - log probabilities: `FiniteLogits::{log_normalizer, log_probabilities, top_log_probabilities}`; samplers return the sampled `TokenLogit`; `LogProbabilityRequest` and `GeneratedTokenLogProbabilities` in events;
  - `mist_engine_driver`, with tests in `mist_engine_driver_tests`:
    - a dedicated engine thread with warmup and readiness;
    - async `submit` streaming events, and `occupancy`;
    - `shutdown(self)` finishes generations in flight; the type rules out submissions after it;
  - `EngineOccupancy`, `KvMemoryOccupancy`, and `Backend: Debug`;
  - `TokenConstraintCompiler` trait, implemented by the llguidance factory.
- **Still open, in this order:**
  1. ~~JSON Schema output validation~~ (done);
  2. HTTP API (axum 0.8 and tokio 1.54, vetted): native and OpenAI, streaming, log probabilities, health, capacity and occupancy, metrics; reject a grammar combined with tools, and a grammar combined with thinking;
  3. tool calls in Qwen's XML format, using grammar captures;
  4. decision models;
  5. CUDA and M4–M10.
- **Done 2026-11-26: native HTTP API** (209 tests; fmt, clippy, `heisenberg.check`, `coverage-check` clean).
  - `mist_http_native`: `NativeApi { engine_driver, capacity_plan, token_constraint_compiler, token_byte_table }::into_router()` with `/v1/{capacity,generate,health,metrics,occupancy}`; strict request types; `NativeApiError` (generic over backend, compiler error, constraint error) with `{"error": {"kind", "message"}}` bodies; 400 request errors, 422 undecodable or schema-violating output, 429 queue over capacity, 500 generation failure, 503 engine unavailable or stopped mid-generation.
  - **Defect fixed:** an out-of-vocabulary prompt token id made the backend step fail and stopped the whole engine. `Backend::vocabulary_size()` now exists and `GenerationEngine::submit` rejects such prompts with `PromptTokenIdOutsideVocabulary`.
  - **Defect fixed:** the reference backend accepted a zeroed-state sequence on a slot outside its profile and silently created the slot; it now rejects every state source on such a slot.
  - **Events reshaped:** `GenerationEvent::{TokenGenerated { generated_token: GeneratedToken }, Ended { outcome: GenerationOutcome::{Failed, Finished} }}`. The driver's `GenerationSubscription` is a token stream plus a one-shot outcome, so a generation cut by an engine stop is a typed `RecvError`, never a silently closed stream.
  - **Driver loop:** serving and warmup share `step_and_route_events`; the serve loop is `iter::from_fn(serve_next_turn).collect()`.
  - **Engine-failure tests** now use a real backend whose profile holds no state slots while the plan has two (`TinyEngineDriverParts::without_backend_state_slots`). `failing_backend_step_stops_the_engine` was removed: its only trigger was the vocabulary defect, and a post-warmup failure has no deterministic real trigger on the reference backend; the shared step path is covered by the warmup failure.
  - **Known composition gap:** the engine does not compare the capacity plan's state slots with the backend profile's (the tests rely on that mismatch as their failure trigger).
  - `IncrementalTextDecoder::push_text_token_id` with `ControlTokenInText`.
- **Done 2026-11-26: OpenAI-compatible API** (248 tests; every check clean).
  - **`mist_generation_gateway`**, shared by both APIs: `GenerationGateway::{generate, stream, decoded_output}`, `GenerationSpecification`, `TokenSampling`, `OutputFormat`, `GenerationStream::{next_token, finish_reason}`.
    - Prompt ids are rejected when the byte table has no token for them (`PromptTokenIdNotInVocabulary`, `PromptTokenIdUnassigned`).
    - Streaming output generated under a JSON Schema is rejected (`JsonSchemaOutputNotStreamable`), because the spec validates it before it is returned.
  - **`mist_http_openai`**: `/v1/completions` (token-id prompts) and `/v1/chat/completions`, whole and streamed (SSE through `futures-util` 0.3.34, vetted: rust-lang, MIT/Apache, about 1.19 billion downloads, advisories patched since 0.3.7).
    - Strict requests. `temperature` is required. A zero temperature is greedy and takes no `top_p`/`top_k`/`seed`; a positive one needs all three (`top_k` is a mist extension).
    - Chat takes a required `thinking` (`enabled`/`disabled`). `response_format` (`text`, `json_object`, strict `json_schema`) is rejected together with thinking.
    - Completion log probabilities name tokens `token_id:N`. Chat log probabilities carry exact `bytes`.
    - Reasoning and content are split by the think-end token id (`mist_chat_output::ChatOutputSplitter`). Any other control token in the output is a typed 422.
  - **Chat interface:** `ChatPromptRenderer` trait in `mist_chat_prompt`, implemented by the unit struct `Qwen3_5ChatPromptRenderer`; `ChatMarker::token_id`.
  - **`TokenByteTable::token_bytes`** is the single id-to-bytes lookup, used by the decoder and the gateway.
  - **Shared test fixtures:**
    - `mist_generation_gateway_tests` holds the tiny byte-level `tokenizer.json`. The tokenizer and the byte table both load from it, and it contains the ChatML markers.
    - `mist_http_test_client` provides JSON and SSE response readers.
    - `tiny_long_context_capacity_plan` serves chat prompts.
  - **Measured fixtures:** the probe values used by the tests (prompt ids and seeds) come from the deterministic tiny model.
- **Done afterwards** (251 tests; every check clean):
  - **Vocabulary mask.** `GenerationEngine::new(backend, plan, vocabulary_token_ids)` samples only ids the vocabulary assigns; `TokenByteTable::vocabulary_token_ids()` derives the set. Embedding padding is never sampled. The tiny vocabulary moved to `mist_token_byte_table_tests`.
  - **Engine.** The sampling path carries `GeneratedToken` instead of a tuple.
  - **Blind-review renames, verified:**
    - `EngineStoppedDuringGeneration`;
    - the model check is split from sampling conversion;
    - wire types are paired whole and chunk (`OpenAiCompletion`/`OpenAiCompletionChunk`, `OpenAiChatCompletion`/`OpenAiChatCompletionChunk`, plus `OpenAiTokenUsage`);
    - `into_finish_reason`, `if_requested`, `decode_output`, `JsonSchemaStrictFlagFalse`;
    - one term for an id outside the table (`…OutsideTokenByteTable`).
  - **Rejected after checking the code:**
    - `TokenIdExceedsUsize { token_id }`: the conversion cannot fail on supported 64-bit targets, so the closure would be an unreachable region.
    - `_token_count` usage fields: clippy rejects the shared postfix, so the struct is renamed instead.
- **Done: server lifecycle** (254 tests; every check clean).
  - **Driver split.** The driver is split into its owner, `EngineDriver::{start, client, shutdown}`, and a cloneable `EngineClient::{submit, occupancy, readiness, until_ready, request_shutdown}`.
    - Shutdown is an engine command that closes the command channel.
    - The engine then handles the commands already sent, finishes every generation in flight, and exits.
    - Later submissions are rejected as `EngineStopped`.
  - **`mist_server`.** `MistServer { engine_driver, router }::serve(listener, shutdown_signal)`. Axum's graceful shutdown lets in-flight HTTP exchanges finish, then the engine shutdown is joined. Typed `MistServerError`.
  - **Tests.** `mist_server_tests` uses a real socket through the hyper client (pinned to 1.12.0, two weeks old; hyper-util 0.1.21; both vetted).
  - **Still pending.** `mist serve <model> <address>` needs a production backend, which is CUDA (M4); the reference backend is the test oracle.
- **Tool calls design** (chat spec plus grammar spec; Qwen3.5 template read from its published `chat_template.jinja`):
  - **Format, from the template.**
    - Declarations go in the system turn: `# Tools … <tools>` + `\n` + JSON per tool + `\n</tools>` + the fixed instruction text + optionally `\n\n` + the system content.
    - Calls in assistant turns: `<tool_call>\n<function=NAME>\n` + per argument `<parameter=NAME>\nVALUE\n</parameter>\n` + `</function>\n</tool_call>`.
    - mist serializes tool JSON and non-string argument values with serde_json; nothing emulates `tojson` or Python's `str()`.
  - **Grammar.**
    - The tool call grammar is generated as llguidance Lark from each tool's parameters schema:
      - free reasoning up to `<\/think>` when thinking is on;
      - then free content text;
      - then zero or more `<tool_call>` blocks, each with a function alternative per tool;
      - parameters in schema order, required ones mandatory;
      - string values as lazy text up to `\n</parameter>`, and other values as `%json` of the property schema.
    - Every value is a named `[capture]`.
    - A request with tools and a response format is rejected (grammar spec).
  - **Parsing.** By the same grammar, never by string matching: the gateway replays the generated tokens through a fresh constraint and reads its captures (`TokenConstraint::captures`). Each call's arguments object is then validated again against the tool's schema (jsonschema).
  - **Validation of declarations.** Duplicate names, or schemas that do not compile, are rejected before generation.
  - **Response.** `message.tool_calls[{id, type: function, function: {name, arguments}}]` and `finish_reason: tool_calls`. Streaming sends each complete call as one delta when its `</tool_call>` arrives.
  - **Crates.**
    - `mist_tool_call`: declarations and calls, validated declarations.
    - `mist_tool_call_format_qwen_xml`: grammar and capture parsing.
    - The renderer renders tools and assistant calls.
    - `ChatMarker` gains `ToolCallStart` and `ToolCallEnd`.
  - **Tests.**
    - Grammar and capture parsing with llguidance over a byte-level vocabulary, with no model involved.
    - End to end with a byte-level tiny tokenizer plus a tiny model with enough embedding rows, so that the tool system prompt can be encoded. A seeded generation is measured to call a tool.
- **Done: tool calls** (284 tests; every check clean).
  - **`mist_tool_call`.** `ValidatedToolDeclarations::{new, tools, validate_call}`. It rejects an empty list, duplicate names, names outside `[A-Za-z0-9_-]{1,64}`, non-object schemas and schemas that do not compile. Parameters keep their declaration order (`preserve_order`).
  - **`mist_tool_call_format_qwen_xml`.** `QwenXmlToolCallGrammar::{new, tool_calls}`.
    - It emits llguidance Lark: optional reasoning, then content, then `<tool_call>` blocks.
    - Each function is captured; text values are `[capture, stop="\n</parameter>\n"]`, and other values are `%json` of the property schema.
    - Calls are parsed from grammar captures only.
  - **Constraint layer.** `TokenConstraint::captures()` returns `GrammarCapture { name, value }`. The gateway gained `grammar_replay` / `grammar_captures`, which replay the generated tokens.
  - **Chat model.** `ChatMarker::{ToolCallStart, ToolCallEnd}` and `ChatMessage::Assistant.tool_calls`. `ChatPromptRenderer` takes tool declarations. The Qwen renderer writes the template's tools system turn and assistant calls, with the markers encoded as their tokens; it is verified against the real Qwen3.5 tokenizer.
  - **Splitter.** It recognizes tool-call sections.
  - **OpenAI layer.**
    - `tools`, the assistant `tool_calls`, and the `tool` role.
    - Responses carry `tool_calls` and `finish_reason: tool_calls`; streaming sends one complete call per delta.
    - Errors for tools with a response format, rejected declarations, generated calls that the schema rejects or that cannot be parsed, and a call made without declared tools.
  - **Defect fixed.** `ModelTokenizer::encode` silently dropped characters with no token (the tokenizers BPE without `unk`). Encoding now round-trips exactly against the tokenizer's own normalizer and returns `TextNotRepresentable` otherwise.
  - **Fixtures.**
    - A byte-level tiny tokenizer: 256 bytes plus 9 markers, with 272 embedding rows, so 7 padding ids.
    - A one-layer byte-level tiny model: `load_synthetic_shard(architecture)`.
    - `TinyEngineDriverParts::load_byte_level`.
    - The tiny vocabulary gained `<tool_call>` and `</tool_call>` at ids 10 and 11.
    - Seeds 38 and 251 are measured.
- **Round-3 blind naming review, verified and applied** (285 tests; every check clean):
  - `ToolError` (one enum for declaration and call validation by `ValidatedToolDeclarations`), `ToolDeclarationsEmpty`, `ToolNameMalformed`;
  - `EngineShutdownTaskAborted`;
  - `GeneratedToolCallWithoutDeclaredTools`;
  - `QwenXmlToolCallFormat`, `UnknownCaptureName`, `replay_grammar_captures`;
  - `ToolDeclaration.parameters_schema`, `TextNormalizationFailed`;
  - one "byte-level" term in fixtures, `ByteLevelSpecialToken`;
  - `streamed_tool_call_deltas`, `parsed_tool_calls`, `ToolCallStream`, `tool_calling_output_format`;
  - `AssistantToolCallArgumentsNotJson` split from `AssistantToolCallArgumentsNotAnObject`, with a test;
  - `DeclaredTools { validated_tool_declarations, tool_call_format }`, shared by `ToolCalling` and `ToolCallStream`.
  - **Rejected:** `ControlTokenIn*` for every splitter variant (clippy `enum_variant_names`); offsets in `TextNotRepresentable` (the text already identifies the input).
- **Open, next:**
  - Decision models.
  - CUDA and M4–M10.

#### Decision models design (2026-11-26)
- **Sources, read from the published files:**
  - Kev: `jaredpalmer/kev` `kev/model.py` and `kev/api.py`; the `jaredpalmer/kev-0.8b` snapshot `788ddbdd` holds `adapter_model.safetensors` (372 F32 LoRA tensors, rank 16, alpha 32, over the attention, DeltaNet and MLP projections) and `head.pt` (pointer head `q`/`k` Linear 1024→256 with biases, F32, plus `temperature` 2.3510958125672174).
  - The base is `Qwen/Qwen3.5-0.8B-Base@dc7cdfe2`, with the same 488-tensor layout as Qwen3.5-0.8B.
- **Kev scoring on a hybrid backbone:**
  - Each question is one causal row: `<|fim_prefix|>` state, then `<|fim_middle|>` instructions, then per option `<|box_start|>` text `<|box_end|>`, then `<|fim_suffix|>`.
  - Logit_k = (K·h(box_end_k) + b_k)·(Q·h(fim_suffix) + b_q) / √256 / T, softmaxed per question. h is the backbone's final normalized hidden state.
  - Options: noul is [`no`, `yes`]; choice is `key` or `key: description`; score is the level texts.
- **Not reproduced (no heuristics):**
  - the Python `render` of JSON states, so mist decision inputs are text;
  - the `<|x|>` → `<¦x¦>` rewrite, so text that encodes to an added token is rejected, as for chat.
- **Engine: one sequence per decision request, with branches run one after another in its state slot.**
  - The shared prefix (the state) is prefilled once. When it has two or more branches, a recurrent-state snapshot is saved at the prefix end into pages reserved with the request.
  - Each branch starts at the prefix end: the first continues the resident state, and later branches resume from the snapshot. Branch tokens overwrite the pages from the prefix end on.
  - Only pages wholly inside the prefix are registered in the prefix cache.
  - Worst case = pages for prefix + longest branch, plus the snapshot pages; one state slot.
- **Backend:** `SequenceOutputRequest::{Nothing, LastNewTokenLogits, EveryNewTokenLogits, FinalHiddenStates { new_token_offsets }}` with `SequenceOutputRows`. The reference model exposes `final_hidden_states`.
- **Steps:**
  - D1 backend output request plus reference hidden states;
  - D2 engine branch requests;
  - D3 strict torch-pickle converter crate;
  - D4 LoRA adapter merge;
  - D5 Kev model crate (pins, prompt, pointer head);
  - D6 decision protocol, gateway, driver and native `/v1/decide`;
  - then Decision-2.0 (Eos, then the Qwen3 architecture for Kai), OpenJev and Clef (synthetic checkpoints).
- **Done D1–D3** (346 tests; fmt, clippy, `heisenberg.check`, coverage-check clean):
  - D1: `SequenceOutputRequest::{Nothing, LastNewTokenLogits, EveryNewTokenLogits, FinalHiddenStates { new_token_offsets }}`, `SequenceOutputRows`; `Qwen3_5ReferenceModel::{final_hidden_states, logits_of_final_hidden_state}`; reference backend rejects offsets past the step (`NewTokenOffsetOutsideNewTokens`).
  - D2:
    - `GenerationEngine::submit_decision_rows(DecisionRowsRequest { shared_prefix_token_ids, first_row, later_rows })` with `DecisionRow { token_ids, readout: DecisionRowReadout::{FinalHiddenStates { row_token_offsets }, LastTokenLogits} }`, emitting `GenerationEvent::DecisionRowsRead { decision_id, row_outputs }`.
    - Sequence bookkeeping is shared in `ResidentSequence`; `AdmittedSequence::{DecisionRows, Generation}`.
    - Fork snapshot pages are carved from the request's own reservation.
    - The prefix cache never matches a whole prefix (it leaves the last token), so rows always resume from the snapshot saved at the prefix end.
    - The driver has `EngineClient::submit_decision_rows`; occupancy and metrics report `admitted_decisions`.
  - D3: `mist_torch_checkpoint`:
    - `TorchCheckpoint::read(path, archive_name)` over a strict stored-zip reader;
    - a pickle machine with protocol 2 only, the opcodes PyTorch emits, and the globals `collections.OrderedDict`, `torch._utils._rebuild_tensor_v2` and `torch.FloatStorage`;
    - contiguous, little-endian float tensors, decoded to f64.
  - Test crate `mist_torch_checkpoint_tests` (`PickleBytes`, `StoredZipBytes`, `WrittenTorchArchive`); every error variant has its test.
  - **Known limitation:** a backend without recurrent state would get an empty fork snapshot page list; revisit with the Qwen3 architecture (Decision-2.0 Kai).
- **D4 in progress:**
  - **Done:** the `CheckpointTensorSchemas` trait (in `mist_tensor_schema`) is split out of `ModelArchitecture` (now its supertrait). Safetensors validation and the synthetic shard generator take `&dyn CheckpointTensorSchemas`.
  - **Done:** `mist_lora_adapter`: `LoraAdapter { rank: NonZeroU16, alpha, dtype, targets: Vec<LoraTarget { adapter_module_name, base_tensor_name, input_width, output_width }> }`. Its consumed schema is `lora_A [rank, in]` plus `lora_B [out, rank]`; `merge(base, adapter)` computes W += alpha/rank · B·A with mul_add. 7 tests.
  - **Next:** `Qwen3_5LayerTensor::{module_path, parameter_name}`, with `checkpoint_suffix` composed from them, so Kev's `base_model.model.layers.{i}.{module_path}` is built structurally. Then `Qwen3_5ReferenceModel::load_with_lora_adapter(architecture, shards, adapter, adapter_shards)`.
- **D4 done** (356 tests, every check clean): `Qwen3_5LayerTensor::{module_path, parameter_name}`; `Qwen3_5ReferenceModel::load_with_lora_adapter`, with tests for alpha-0 identity, the adapter's effect, and a missing base tensor.
- **D5 done** (every check clean):
  - `mist_decision`, `mist_decision_kev` and `mist_model_variant_kev_0_8b` (`Kev0_8b` with fields `served_model_id`, `base_checkpoint_pin`, `kev_checkpoint_pin`, `architecture`, `adapter_layout`, `pointer_head_layout` and `max_option_count`).
  - `CheckpointFileRole::{DecisionHead, LoraAdapterShard}`; `PickleValue::BuiltOrderedDict { entries, state }`; `cached_paths_for_role(pin, role)`.
  - 28 tests in `mist_decision_kev_tests`, which reads the real Kev-0.8B files:
    - the markers are 248060, 248061, 248049, 248050 and 248062;
    - the adapter is 372 tensors and validates against the derived layout;
    - the head temperature is bit-exact 2.3510958125672174;
    - the base checkpoint is 320 consumed tensors.
  - The end-to-end isolation property holds on the reference engine.
  - A round-4 blind naming review of the D1–D5 names is running.
- **Round-4 blind naming review, verified and applied** (394 tests, every check clean):
  - **Crate.** `mist_generation_engine` is now `mist_inference_engine`: `InferenceEngine`, `InferenceEngineError`, `EngineEvent::DecisionRowsCompleted { decision_id, row_readout_vectors }`.
  - **Backend.** `SequenceReadout` (field `readout`) and `SequenceReadoutVectors { vectors }`.
  - **New crate `mist_decision_rows`**, which removes the dependency cycle in which the Kev crates pulled the engine in: `DecisionRowsRequest`, `DecisionRow { suffix_token_ids, readout }`, `DecisionRowReadout { FinalHiddenStates { suffix_token_offsets }, LastTokenLogits }`, `DecisionRowReadoutVectors { vectors }`.
  - **Engine internals.** `SequenceStepCommit`, `rewind_to`, `ResidentSequenceStep`, `SequenceAdvance`, `AdmittedDecision`, `AdmittedSequence::Decision`, `DecisionRowReadoutOffsetsNotStrictlyIncreasing`.
  - **Torch reader:**
    - `record_directory`, `OrderedDictWithState`, `PickleStackValueUnexpected`;
    - `ZipEntryDataOutsideFile`, `Zip64Unsupported`;
    - `UncompressedZipArchive`, `UncompressedZipBytes` and `UncompressedZipEntry`;
    - `Unpickler`, `PickleOpcodeReader`.
  - **LoRA.** `LoraAdapterLayout::merge_into`, with `LoraTarget { input_features, output_features }`; `Qwen3_5LayerTensor::module_path_in_layer`.
  - **Decision protocol.** `QuestionScores { question_name, option_scores }`, `QuestionScoresInvalid`.
  - **Kev:**
    - `KevPromptFormat::render_decision_rows`;
    - `KevPointerHead` and `KevPointerHeadLayout { hidden_dimension, .. }`;
    - `KevLoraLayout` (field `lora_layout`), `LoraTargetsNotDerivable`;
    - `KevDecisionCodec::question_scores`;
    - `DecisionPointVectorMissing { readout_vector_count }`.
  - **Capacity plan tests moved** to `mist_serving_capacity_plan_tests/tests`, sharing `planning_backend_profile`; they now include Kev-0.8B (1,152 pages per sequence = 73,728 tokens).
  - **Also done:** `ModelVariant::checkpoint_pins()` (Qwen keeps `Qwen3_5_0_8b::checkpoint_pin()`); Kev-0.8B is in `SupportedModels`, so `mist fetch kev-0.8b` works.
  - **Rejected after checking the code:**
    - `checked_*` on `CheckpointTensorSchemas`: the established checked-overflow convention.
    - Renaming `DecisionRequest.state` and `instructions`: spec and published-API terms.
    - Making the first row non-special: it does compute the prefix.
    - `KvPagesPerStateSnapshotExceedsUsize`: it is the size of a snapshot in pages, not an interval.
    - Replacing `PickleOpcodeNotAllowed`: it already exists as `PickleOpcodeUnsupported`.
    - `BaseWeightsShard`: the instruct models' shards are not base weights.
- **D6 progress** (394 tests, every check clean):
  - **Step 1 done, by splitting the crate.** One error enum per crate meant splitting rather than adding a second enum.
    - New `mist_engine_client`: `EngineClient`, `EngineCommand`, `EngineReadiness`, `GenerationReceiver`, `GenerationSender`, `EngineClientError { EngineStopped(RecvError), SubmissionRejected(InferenceEngineError) }`.
    - `mist_engine_driver` keeps `EngineDriver`, `EngineLoop` and `EngineDriverError { InferenceFailed, ThreadPanicked, ThreadNotSpawnable }`.
    - The generation gateway's `EngineStoppedBeforeSubmission` now wraps `RecvError`.
  - **Step 2 done:** `InferenceEngineError::rejects_over_capacity()`.
  - **Step 3 done:** the `mist_decision::DecisionCodec` trait, implemented by `KevDecisionCodec`.
  - **Step 4 done** (403 tests, every check clean):
    - `mist_decision_gateway::DecisionGateway { engine_client, tokenizer, decision_codec }::decide`, with `DecisionGatewayError::{DecisionNotRenderable, EngineStoppedDuringDecision, QuestionScoresNotComputable, SubmissionFailed(EngineClientError)}` and `kind`/`status_code` (6 unit tests).
    - Test crate `mist_decision_gateway_tests`, with `TinyKevDecisionGateway::start()` (a `TinyKev` engine behind a real `EngineDriver`). Its three tests: the gateway scores exactly as the engine path does; a request without questions is not renderable; a decision longer than one sequence is rejected as `RequestCanNeverStart`.
  - **Step 5 done** (406 tests, every check clean):
    - `mist_http_native::native_error_response::NativeErrorResponse { status_code, kind, message }` is shared with `NativeApiError`.
    - **Crate `mist_http_native_decision`:**
      - `NativeDecisionApi { decision_gateway }::into_router()` serves `POST /v1/decide`;
      - strict wire types `NativeDecisionRequest`, `NativeDecisionQuestion`, `NativeQuestionKind::{Choice, Score, YesOrNo}`, `NativeChoiceOption`, `NativeOptionDescription::{Absent, Text(String)}`;
      - `NativeDecisionResponse { question_scores }` (`QuestionScores` and `OptionScore` derive `Serialize`);
      - `NativeDecisionApiError::{DecisionFailed, RequestBodyRejected}`, which delegates kind and status to the gateway.
    - **Tests** (`mist_http_native_decision_tests`, with `tiny_kev_native_decision_router`): every question kind scores as the engine path; an unknown field gets 400 `request_body_rejected`; a request without questions gets 400 `decision_not_renderable`.
  - **Remaining for D6:**
    - **Done (407 tests, every check clean): the native API split.**
      - `NativeStatusApi { engine_client, capacity_plan }` and `NativeStatusApiError` live in `mist_http_native`; `NativeGenerationApi` and `NativeGenerationApiError` in `mist_http_native_generation`.
      - The test fixtures `tiny_native_router` (status plus generation) and `tiny_kev_native_decision_router` (status plus decide) merge the routers, with a new decision-node readiness test.
      - **Fixed:** `mist_http_test_client` parses JSON with serde_json `float_roundtrip`. The default parser was one ulp off for a decision score.
    - **Split `NativeApi`**, decided (one error enum per crate):
      - `mist_http_native` keeps `NativeStatusApi { engine_client, capacity_plan }` (`/v1/capacity`, `/v1/health`, `/v1/metrics`, `/v1/occupancy`), `NativeStatusApiError { OccupancyNotReported }`, `NativeErrorResponse` and `NativeReadinessReport`.
      - New `mist_http_native_generation`: `NativeGenerationApi { generation_gateway }` (`/v1/generate`), `NativeGenerationApiError { Generation, RequestBodyRejected }`, and the generation wire types.
      - Test routers merge the status router with the generation or decision router.
    - **Warmup, done.** `mist_engine_driver::EngineWarmup::{DecisionRows, Generation}`; the tiny Kev gateway warms up on decision rows (407 tests, every check clean).
    - **`mist serve`** composition stays blocked on a production backend (M4 CUDA).
- **Decision-2.0 Eos findings (2026-11-26):**
  - **Repository.** `vllm-sr/Decision-2.0-Eos-0.8B@52cad37ef21f598302fe964cbfa164739cb965d5` (Apache-2.0). Files: `backbone/model.safetensors`, `decision_head.safetensors`, `decision_config.json`, `tokenizer.json` (same SHA-256 as Kev's, 06b95093…e523), `config.json`, plus reference code `decision2/_vendor/dev2model/{decision_model,data,calibration,score_bias,infer}.py` and `modeling_decision2.py`. The text files are downloaded to the scratchpad `decision2_eos_download/`, read through `read_remote_safetensors_header.py` (HTTP range).
  - **Backbone.** 320 text-model tensors named `embed_tokens.weight`, `layers.N.*` and `norm.weight`, without the `model.language_model.` prefix, with no vision or MTP tensors and no `lm_head`. Linear projections are BF16; embedding, norms, conv1d, `A_log` and `dt_bias` are F32. Same dimensions as Qwen3.5-0.8B (base_revision 2fc06364 of Qwen3.5-0.8B).
  - **Head** (`decision_head.safetensors`, all F32):
    - `candidate_norm.{weight,bias}` [1024], `query_norm.{weight,bias}` [1024] (LayerNorm);
    - `key.weight` [256,1024], `query.weight` [256,1024] (no bias);
    - `candidate_mlp.{weight [256,1024], bias [256]}`, `query_mlp.weight` [256,1024];
    - `scalar.weight` [1,256].
  - **`decision_config.json`:** `prompt_version` "decision2-segmented-options-global-query-v1", `head_dim` 256, `max_options` 255.
  - **Architecture work this needs, in `Qwen3_5Architecture`:**
    - a checkpoint layout enum `{ConditionalGeneration { vision_encoder, multi_token_prediction }, TextModel}` that decides tensor names and ignored tensors;
    - per-category checkpoint dtypes (embedding, projections, norms, gated norm, convolution, `A_log`, `dt_bias`).
  - **Then** a `mist_decision_decision2` family crate (prompt and bilinear head) and the `mist_model_variant_decision2_eos_0_8b` model crate.
  - **Architecture refactor, exact design:**
    - **Layout enum.** New `Qwen3_5CheckpointLayout::{ConditionalGeneration { vision_encoder, multi_token_prediction, ignored_tensor_dtype }, TextModel}` replaces the `vision_encoder` and `multi_token_prediction` fields of `Qwen3_5Architecture` (the new field is `checkpoint_layout`). It exposes the language-model name prefix (`model.language_model.` or empty).
    - **Names.** `Qwen3_5TensorName` loses its `Display` impl in favour of `checkpoint_name(self, &Qwen3_5CheckpointLayout) -> String`. Callers to update: the schema builders, the reference model's `take`, `KevLoraLayout`, and tests.
    - **Ignored schema.** Vision and MTP for `ConditionalGeneration`; empty for `TextModel`.
    - **Dtypes.** `Qwen3_5CheckpointWeightDtypes { embedding, projections, norms, convolution, linear_attention_a_log, linear_attention_dt_bias, linear_attention_gated_norm }`.
      - Qwen3.5-0.8B: A_log and the gated norm are F32; everything else, including vision and MTP, is BF16.
      - Eos: projections are BF16; everything else is F32.
  - **Architecture refactor done** (409 tests, every check clean):
    - `Qwen3_5CheckpointLayout::{ConditionalGeneration { vision_encoder, multi_token_prediction, ignored_tensor_dtype }, TextModel}`;
    - `Qwen3_5TensorName::checkpoint_name(layout)`;
    - `Qwen3_5CheckpointWeightDtypes { embedding, projections, norms, convolution, linear_attention_a_log, linear_attention_dt_bias, linear_attention_gated_norm }::layer_tensor_dtype`;
    - `Qwen3_5_0_8b::{vision_encoder, multi_token_prediction}()`; `tiny_qwen3_5_vision_encoder()`;
    - tests for text-model naming and for its empty ignored schema.
  - **Eos specification**, verified against `decision2/_vendor/dev2model/decision_model.py:56-94, 226-252`, `data.py:37-44`, `infer.py:95-137` and `config.json`:
    - **One causal row per question,** with positions from 0. Tokens are encode(prefix), then encode of each option, then encode(suffix), each encoded separately without special tokens:
      - prefix: `"Context:\n{state}\n\nTask type: {choice|noul|score}\nQuestion:\n{instructions}\nOptions:"`;
      - each option: `"\n<option>\n" + {"description":<desc or null>,"key":"<key>"} + "\n</option>"`, the JSON being compact with sorted keys (description first), `ensure_ascii` false; serde_json produces identical bytes for string values;
      - suffix: `"\n\nSelect the single option best supported by the context and instructions.\nDecision:"`.
    - **Readout:** the last token of each option, then the last token of the suffix.
    - **Options per kind:**
      - score: keys "0".."K-1", descriptions = level texts, 2..10 levels;
      - noul: keys false and true, descriptions defaulting to "No" and "Yes";
      - choice: 2..255 options, a description may be null.
    - Empty instructions are rejected.
    - **Shared prefix:** the longest common token prefix of the rows, capped so every row keeps at least one token. This is exact under causal attention.
    - **Head:**
      - c = LN(h_opt) and q = LN(h_q), affine LayerNorm with eps 1e-5;
      - s = (W_key c)·(W_query q)/√256 + w_scalar·GELU_erf(W_cand c + b_cand + W_qmlp q).
    - **Probabilities:** softmax at T = 1. `config.json` has `"calibration": null` and the manifest states "raw probabilities (temperature 1; no calibration file)". **Interpretation to report to the user:** the checkpoint declares T = 1 for every type through its null calibration, so it is stated in code as temperature 1. The spec's "no declared temperature is rejected" does not fire because the declaration is explicit.
    - **Max context** 16,384 tokens (`max_input_tokens`).
  - **Vetted:** `libm` 0.2.16 (rust-lang/compiler-builtins, owner rust-lang-owner, MIT, about 626 million downloads, no RustSec advisories) supplies `erf` for the exact GELU; `f64::erf` is unstable on 1.100.
  - **Code written, clippy clean, tests NOT yet written:**
    - `mist_affine_map::AffineMap` extracted from Kev, which now uses it, with 1 test.
    - `mist_decision_decision2`:
      - `Decision2PromptFormat { min_options, max_choice_options, max_score_levels }::render_decision_rows`, with the shared prefix capped at each row's prompt-prefix token count;
      - `Decision2HeadLayout { hidden_dimension: NonZeroU16, head_dimension: NonZeroU16, layer_norm_epsilon, dtype }` (implements `CheckpointTensorSchemas`; 10 tensors in sorted order);
      - `Decision2Head::{read(shard_paths, layout), option_scores}` (exact-erf GELU via `libm`);
      - `Decision2DecisionCodec { prompt_format, head, temperature }` implements `DecisionCodec`;
      - `Decision2Error`.
  - **Next:**
    1. `mist_decision_decision2_tests`:
       - exact rows for each kind, including the "No"/"Yes" defaults, a null description and a `"` inside a key;
       - errors: empty instructions, option count out of range for choice and score, invalid request, text not encodable;
       - exact head scores on a hand-built head shard;
       - head errors; readout-count mismatch; non-finite scores;
       - end to end on the tiny engine: a question gets the same answer alone as with other questions.
    2. `mist_model_variant_decision2_eos_0_8b`:
       - pin `vllm-sr/Decision-2.0-Eos-0.8B@52cad37ef21f598302fe964cbfa164739cb965d5`: `backbone/model.safetensors` (WeightsShard), `decision_head.safetensors` (DecisionHead), `tokenizer.json` (Tokenizer);
       - architecture: the 0.8B one with the TextModel layout and Eos dtypes;
       - max context 16,384; temperature 1; prompt limits 2/255/10; head 1024/256, eps 1e-5, F32;
       - add it to `SupportedModels`; real-file tests after `mist fetch`.
- **Decision-2.0 Eos done** (427 tests; fmt, clippy, `heisenberg.check`, coverage-check clean):
  - `mist_decision_decision2_tests`, 15 tests:
    - exact rows for every kind (a null description, a `"` in a key);
    - absent yes/no descriptions render exactly as explicit "No"/"Yes";
    - every prompt error;
    - exact head scores [4.0, 1.0] on a hand-built shard;
    - a head that cannot be loaded; a readout without a decision point; a readout-count mismatch; a non-finite hidden state;
    - a question answers the same alone and asked second;
    - the published backbone (320 tensors) and head (10 tensors) validate against the crate's layouts.
  - `mist_decision_tests` (fixture crate): `QuestionIsolationRequests { alone, asked_second }`, shared by the Kev and Decision-2.0 isolation tests (Heisenberg DuplicatedFunctionBody).
  - `mist_model_variant_decision2_eos_0_8b::decision2_eos0_8b::Decision2Eos0_8b { served_model_id: "decision-2.0-eos-0.8b", checkpoint_pin, architecture (TextModel layout; projections BF16, every other weight F32), prompt_format (2/255/10), head_layout (1024/256, eps 1e-5, F32), temperature: 1.0 }`, with max context 16,384. It is in `SupportedModels`, and `mist fetch decision-2.0-eos-0.8b` has a test (files nested in repository directories).
  - Capacity on the RTX 5090: 27,043 KV pages, 256 per sequence. Computed independently from the published header's 2,014,342,400 weight bytes with the formula that reproduces Kev's 27,691.
  - Eos ships no `score_bias.json`, and `config.json` and `MODEL_MANIFEST.json` have `"calibration": null` ("raw probabilities (temperature 1; no calibration file)"), so it has no score bias and T = 1.
  - **Open for CUDA (M4):** the capacity plan counts the backbone weights only. Decision heads (Kev's pointer head, Eos's 4,212,736-byte head) are scored on the host today; if a head moves to the device, its bytes join the plan.
- **Round-5 blind naming review (D6 and Decision-2.0), verified and applied** (427 tests, every check clean):
  - `InferenceEngine::submit_generation` and `EngineClient::submit_generation`, mirroring `submit_decision_rows` and `EngineWarmup::Generation`;
  - `InferenceEngineError::is_over_capacity`;
  - `EngineDriverError::InferenceEngineFailed`;
  - `NativeGenerationApiError::GenerationFailed`, mirroring `DecisionFailed`;
  - `Decision2Head::option_logits`. It returns values before temperature, while `KevPointerHead::option_scores` already divides by its temperature, so the two are different quantities;
  - `HeadTensorBytesNotDecodable` and `TensorBytesNotDecodable` (the NotX-able convention);
  - `TinyKev::decide` and `TinyDecision2::decide`, which run the engine end to end like `DecisionGateway::decide`;
  - `TinyEngineDriverParts::into_engine`;
  - `decision_rows_request` and `question_row_of_segments` in `Decision2PromptFormat`.
  - **Rejected after checking the code:**
    - `read` → `load`: `read` is the reader convention (`KevPointerHead::read`, `TorchCheckpoint::read`).
    - `*Layout` → `*Architecture`: Layout is the established term (`KevPointerHeadLayout`, `LoraAdapterLayout`, `Qwen3_5CheckpointLayout`).
    - `DecisionPointVectorMissing`: it names which vector is missing (round 4).
    - width → dimension: width is the project's word for vector lengths.
    - `TinyDecision2.engine`: it is an `InferenceEngine`.
    - `QuestionRow`: a whole row before the prefix split, not a `DecisionRow`.
    - `InstructionsEmpty`: the question's instructions field.
    - `QuestionScoresInvalid` and `DecisionRequestInvalid`: these wrap `DecisionError` (round 4).
    - `NativeChoiceOption`: only choice questions use it.
- **Decision-2.0 Kai-0.6B findings** (`vllm-sr/Decision-2.0-Kai-0.6B@cc7f30cda9e7c7b28c5f71ef33f01e09385f1c4b`, Apache-2.0):
  - **Prompt and head match Eos:** `data.py` has the same SHA-256, `decision_model.py`'s `segments`/`encode`/`CandidateHead` are the same, and the head variant is "shared".
  - **Backbone:** `Qwen3Model`, 310 tensors with no prefix. Embedding F32 [151936, 1024]; norms F32; projections BF16. 28 layers, all full attention; 16 query heads and 8 key-value heads of dimension 128; intermediate 3,072; RoPE theta 1e6 over the full head; RMSNorm eps 1e-6 (standard `w·x`, not zero-centred); q_norm and k_norm over the head dimension; tied embeddings; no output gate.
  - **Context and calibration:** `max_input_tokens` 8,192; `"calibration": null`, so T = 1.
  - **`score_bias.json`** (`dev2-score-bias-v1`): offsets only for 5-level score questions, [0.039188, 0.203049, 0.079362, -0.15162, -0.169979]. They are added to the logits before temperature and softmax; every other level count, choice and noul are unchanged (`score_bias.py` `apply`).
  - **Files to pin:** `backbone/model.safetensors`, `decision_head.safetensors`, `score_bias.json`, `tokenizer.json`.
- **Kai plan:**
  - **K1. Reference backend, KV emulation.** It reads prefix tokens through `kv_page_table` from emulated KV cells. Every restored recurrent state (state slot or snapshot pages) must hold exactly the KV prefix's token history: each state page stores a history, and zero pages hold no state, so nothing is special-cased. This fixes the known limitation that snapshots of a model without recurrent state would collide on an empty page list. The backend becomes generic over a `ReferenceModel` trait (new test crate `mist_reference_model`).
  - **K2.** Shared f64 operators are extracted from `mist_reference_model_qwen3_5` into a test crate.
  - **K3.** The `mist_model_architecture_qwen3` crate and its test crate with a tiny fixture.
  - **K4.** `mist_reference_model_qwen3`.
  - **K5.** `Decision2ScoreBias` read strictly from `score_bias.json` (new `CheckpointFileRole::ScoreBias`), applied by the codec before temperature.
  - **K6.** `mist_model_variant_decision2_kai_0_6b`: pins, `SupportedModels`, fetch, real-file tests, the capacity plan, and a tiny Qwen3 Decision-2.0 isolation test.
- **Kai done** (454 tests; fmt, clippy, `heisenberg.check`, coverage-check clean):
  - **`LocatedTensor::read_values`** (`SafetensorsCheckpointError::TensorBytesNotDecodable`) is the one f64 decoder of a validated tensor. `Decision2Head` uses it, so `Decision2Error::HeadTensorBytesNotDecodable` is gone.
  - **`mist_reference_transformer`** (test crate): the shared f64 operators and a concrete `ReferenceTransformer { embed_tokens, lm_head, layers, norm }` (`carries_recurrent_state`, `final_hidden_states`, `logits_of_final_hidden_state`, `logits_per_position`).
    - `TokenMixer::{FullAttention, GatedDeltaNet, GatedFullAttention}` over a shared `GroupedQueryAttention`.
    - One `RmsNorm`; Qwen3.5's zero-centred norms load as `1 + w`, which is bit-identical. `GatedRmsNorm { norm }`.
    - `ReferenceTensorValues::{read, read_synthetic_shard, take, take_matrix}`; `ReferenceTransformerError`.
  - **Model loaders:** `Qwen3_5ReferenceModel { transformer }` (now only a loader) and the new `mist_reference_model_qwen3::Qwen3ReferenceModel { transformer }`.
  - **`mist_model_architecture_qwen3`:** `Qwen3Architecture { hidden_size, intermediate_size, embedding_rows, layer_count, rms_norm_epsilon, attention: Qwen3Attention, checkpoint_weight_dtypes, kv_cache_dtype }`, `Qwen3TensorName::checkpoint_name`, `Qwen3LayerTensor::checkpoint_suffix`. No recurrent state (0 bytes per state slot).
  - **Test fixtures:** `mist_model_architecture_qwen3_tests` (`tiny_qwen3_architecture`, `tiny_byte_level_qwen3_architecture`, derived from Kai).
  - **Reference backend, KV-cell emulation:**
    - Pages are one store, each holding KV cells or a recurrent-state history. Prefix tokens are read through the page table.
    - Every restored state slot or snapshot page must hold the KV prefix's history; zero state pages hold no state. A model with recurrent state may not resume from zero pages.
    - New errors: `KvCellNotWritten`, `KvPageHoldsRecurrentState`, `KvPageTableTooShort`, `ResidentStateDoesNotMatchKvPrefix`, `SnapshotWithoutStatePages`, `StatePageDoesNotMatchKvPrefix`, `StatePageHoldsKvCells`, `StatePageNotSaved`, `ZeroedStateAfterKvPrefix`.
    - The reproduction test `snapshots_without_state_pages_resume_the_prefix_their_kv_pages_hold` failed first, as TDD requires.
    - Every engine test passes under the emulation, so the engine's page tables and snapshots are verified.
  - **`Decision2ScoreBias { level_offsets }::{read(path, &prompt_format), biased_logits}`:**
    - Strict `dev2-score-bias-v1` parsing: `deny_unknown_fields`, a typed format tag, and `fit`/`model_sha256` explicitly ignored, because the pin binds the file to its checkpoint.
    - Offsets are collected as raw entries, so a duplicated key is a typed error and not a silent overwrite.
    - Errors: `ScoreBiasFileUnreadable`, `ScoreBiasFileUnparsable`, `ScoreBiasLevelCountDuplicated`, `ScoreBiasLevelCountNotCanonical`, `ScoreBiasLevelCountOutOfRange` (the score levels the format renders), `ScoreBiasOffsetCountMismatch`.
    - The codec applies the offsets to score questions only, before temperature. serde_json uses `float_roundtrip`, so the values are correctly rounded.
  - **`Decision2PromptFormat::default()`** holds the published limits 2/255/10 (`infer.py`: score 2..10, choice and noul 2..255; noul defaults "No"/"Yes").
  - **Other new pieces:**
    - `CheckpointFileRole::ScoreBias`.
    - `mist_written_temporary_file::WrittenTemporaryFile`, shared by `WrittenShard` and `WrittenTorchArchive`, removing their duplicated writers.
    - `mist_decision_decision2_tests::explicit_decision2_head`.
    - `TinyEngineDriverParts { transformer, .. }::load_byte_level_qwen3` with `tiny_byte_level_stateless_capacity_plan`.
    - `TinyDecision2::load_qwen3_backbone`.
  - **`mist_model_variant_decision2_kai_0_6b::Decision2Kai0_6b`** (`decision-2.0-kai-0.6b`, max context 8,192, T = 1). It is in `SupportedModels`, has a fetch test, and passes real-file tests: 310 backbone tensors, 10 head tensors, and score bias {5: [...]} read exactly.
  - **Capacity on the RTX 5090:** 7,340,032 B per page, 3,671 pages, 128 per sequence, 0 pages per state snapshot. Computed independently from the published header's 1,503,395,840 weight bytes.
- **Independent end-to-end check** (run outside the test suite as a release scratch binary at `scratchpad/kai_end_to_end_check`): the published Kai-0.6B goes through mist's f64 Qwen3 oracle, the Decision-2.0 prompt, the head and the score bias on the README quickstart. Results: route = returns (0.962), receipt = true (0.916), urgency = Today (0.639), all the expected answers.
- **OpenJev done** (486 tests; every check clean). Source: `openjev/openjev@b4a89f5884f3482a5e894b2e7ff01db8ea033726`, CC-BY-NC-4.0, base Qwen3.8-27B. `OpenJev-1.1` (2026-11-24) is newer, but it was published less than two weeks before this pin.
  - **Repository and checks:**
    - `DecisionRowsRequest::sharing_common_prefix(first, later)` with `WholeDecisionRow { token_ids, readout: WholeDecisionRowReadout::{FinalHiddenStates { token_offsets }, LastTokenLogits}, shareable_token_count }`, shared by Decision-2.0 and OpenJev.
    - `mist_engine_driver_tests::TinyDecisionEngine<TDecisionCodec> { engine, decision_codec, tokenizer }::decide` plus `TinyDecisionEngineError`. It replaces the duplicated `TinyKev`/`TinyDecision2` decide loops: `tiny_kev_decision_engine()`, `tiny_decision2_engine(engine_parts)` and `TinyEngineDriverParts::byte_level(transformer, plan)`.
    - The published `tokenizer.json` is identical to Kev's (SHA-256 06b95093…e523).
  - **`mist_decision_openjev`:**
    - `OpenJevDecisionCodec::new(tokenizer, calibration)` implements `DecisionCodec`.
    - `OpenJevLabel { letter, token_id }::every_label`: A–Z then a–z; each must encode to exactly one token, and all must differ.
    - `OpenJevCalibration { readout_temperature 0.85, yes_or_no_slope 1.829074, yes_or_no_bias 0, yes_probability_margin 1e-4 }::default`. These are the served values from the published serve command (`README.md:157-160`, `serve/SERVE.md:43-51`), plus the clamp from `shim.py:241`.
    - `OpenJevError`.
  - **Prompt and scoring** (as `shim.py:132,145-146`):
    - One chat prompt per question, rendered by `Qwen3_5ChatPromptRenderer` with one user message and thinking off.
    - Content: `"State:\n{state}\n\nQuestion: {instructions}\nOptions:\n[L] {key}: {description}…\n\nAnswer with the letter of the best option only."`
    - Score questions append `" Rate along the ordered levels below (lowest first)."`. Yes/no is rendered as [yes, no], with "The statement is true."/"The statement is false." for an absent or empty description.
    - The readout is the last-token logits of the label ids divided by 0.85 (softmax). Yes/no: clamp p_yes to [1e-4, 1 − 1e-4], then logit / 1.829074 + 0, output as [no 0, yes z].
    - Limits: choice 1..52, score 2..52.
  - **Tests** (`mist_decision_openjev_tests`, 16):
    - exact rows for every kind;
    - the published letters are single tokens;
    - a label that encodes to two tokens (Replace normalizer), labels that encode to the same token (Lowercase), and a label that cannot be encoded;
    - range, encoding and request errors;
    - exact choice scores and the clamped yes calibration;
    - a non-finite logit fails its question;
    - readout errors;
    - isolation on the tiny engine.
  - **Not reproduced, and to report:**
    - More than 52 options. The published helper runs chunks of at most 52 and then a pass over the winners. That needs a second engine round trip, i.e. a two-stage `DecisionCodec`, so mist rejects such questions for now with `OptionCountOutOfRange`.
    - Object states and instructions rendered with Python `json.dumps`/`repr`. mist decision inputs are text.
  - **The 27B checkpoint** (54.7 GB BF16) does not fit the RTX 5090 budget, so the OpenJev model crate waits for NVFP4 (M5).
- **Clef done** (486 tests; every check clean). Sources: `Cloudflare/clef@171287b2571042abec9e7b99752aee58216b0ed0` (Qwen3.8-27B) and `Cloudflare/clef-flash@22b75507981345858dd152fbd9a6f8c0c4068b0a` (Qwen3.5-9B), Apache-2.0; `joint_schema_model.py` is identical in both.
  - **Trait change:** `DecisionCodec` gained `type DecisionLayout: Send`. `render_decision_rows` returns `RenderedDecision { rows_request, layout }` and `question_scores` takes `&layout`, so Clef's spans reach scoring as typed data. Kev, Decision-2.0 and OpenJev use `()`.
  - **`mist_vector_operations`** (production): `dot_product`, `exact_gelu`, `LayerNorm`, `softmax`, `sigmoid`, `elementwise_sum`, `unit_vector`. These replace copies in Decision-2.0, Kev, `QuestionScores` and the reference transformer, with bit-identical results.
  - **`WrittenShard::write_explicit`** (moved from the Decision-2.0 tests) encodes explicit values in each tensor's dtype.
  - **`mist_decision_clef`:**
    - `ClefHeadLayout` (122 tensors) is checked against the published clef-flash head header (all BF16, including the 0-d scalars). It is named through `ClefHeadTensor`, `ClefEvidenceLayerTensor`, `ClefDecoderLayerTensor`, `ClefAffineParameter` and `ClefAttentionParameter`.
    - `ClefJointHead::{read, question_logits}`, built from `MultiHeadAttention`, `EvidenceRoutingLayer`, `FieldDecoderLayer` and `ClefFeedforward`.
    - `ClefOutputEmbeddings::{read, row}`: the `lm_head` rows kept as raw bytes and decoded per token.
    - `ClefDecisionCodec::new(tokenizer, head, output_embeddings)` with `ClefDecisionLayout { token_ids, questions: Vec<ClefQuestionLayout { kind, question_span, option_spans, option_request_indices }> }`.
    - **Prompt** (J:103-196): markers by id and every text segment encoded separately. State, then schema fields: instructions, or the question name when empty, form the question span; each option is `{"description"?,"option_id"}` in sorted-key compact JSON and forms an option span. Choice options are sorted by key, noul is [true, false] with the published defaults, and score is "0".."K-1".
    - **Readout:** one row with the final hidden states of every token.
    - **Head math:** as J:344-459, including the evidence routing, field initialization, four pre-norm decoder layers, prior + sigmoid(gate)·(joint scale·cosine + residual), exp(min(scale, ln 100)), and the torch defaults for LayerNorm eps 1e-5, normalize eps 1e-12 and cosine eps 1e-8.
    - **Scores:** a softmax per question at T = 1; Clef declares no temperature. Results are returned in request order.
  - **Tests** (`mist_decision_clef_tests`, 14, plus 2 attention unit tests):
    - exact prompt tokens and decoded spans;
    - an exact prior path: the head is zero except `hidden_norm`, and the `lm_head` rows encode token parity, for yes/no and score questions;
    - choice order invariance on the tiny engine;
    - joint dependence;
    - every reachable error.
  - **Deviations to report:**
    - Clef declares no temperature, so mist uses the softmax of the logits (T = 1).
    - Marker text is built structurally. The reference tokenizes marker strings; mist rejects marker text in user input, as it does for chat.
    - State longer than the context is rejected, not truncated.
- **Clef-Flash done** (491 tests; every check clean):
  - `Qwen3_5CheckpointLayout::ConditionalGenerationWithoutMultiTokenPrediction { vision_encoder, ignored_tensor_dtype }`.
  - **`mist_model_variant_clef_flash::ClefFlash`** (`clef-flash`, pin `Cloudflare/clef-flash@22b75507…`: 4 weight shards, `joint_head.safetensors`, `tokenizer.json`).
    - Architecture: Qwen3.5-9B with every tensor in BF16, an untied `lm_head`, vision 27×1152 and no MTP.
    - Head layout: 4096/1024/2/4/16/4096, BF16.
    - Max context 16,384.
    - It is in `SupportedModels`, and `mist fetch clef-flash` has a test.
  - **Real-file tests:** 427 consumed backbone tensors (plus 333 ignored vision tensors) and 122 head tensors.
  - **Capacity on the RTX 5090:** the weights are 17,907,606,528 B, summed from the published headers. 189 state slots leave 280 pages for one 256-page sequence; 190 leave 255 and are rejected.
- **Multi-stage decisions and codec-owned tokenizers, done** (495 tests; every check clean):
  - `DecisionCodec { type DecisionLayout: Send; type Error; render_decision_rows(&self, request) -> RenderedDecision<DecisionLayout>; advance(&self, request, &layout, row_readout_vectors) -> DecisionProgress<DecisionLayout> }` with `DecisionProgress::{Completed { question_scores }, Continued { rendered_decision }}`. Every codec owns its `ModelTokenizer`; the gateway and `TinyDecisionEngine` no longer carry one.
  - `DecisionGateway::decide` and `TinyDecisionEngine::decide` loop render, submit, advance until `Completed`; the gateway's round trip is the combinator `decision_round`.
  - OpenJev scores more than 52 options as the published helper does: near-equal chunks (`chunk_count = n.div_ceil(52)`, `chunk_size = n.div_ceil(chunk_count)`), each chunk prompted as a question of its own options, then one row of the chunk winners; an option's score is the winners-row score of its chunk winner plus its own scaled logit minus the winner's. Questions already scored in an earlier round travel in `OpenJevDecisionLayout.scored_questions`, and results stay in request order. `OptionCountBelowMinimum` replaces `OptionCountOutOfRange`.
  - Tests: chunk prompts, winners prompt, exact two-round composition, a whole question unaffected by a chunked one asked first (tiny engine), and `decision_gateway_continues_until_the_codec_completes` (gateway `Continued` path through the driver).
  - `TinyKevDecisionGateway` became `TinyDecisionGateway<TDecisionCodec>::start(tiny_decision_engine)`; `tiny_kev_native_decision_router` has its own `TinyKevNativeDecisionRouterError`.
- **Round-6 blind naming review, verified and applied:** `ClefHeadLayout.{evidence_routing_layer_count, field_decoder_layer_count, attention_head_count}`, `ClefEvidenceRoutingLayerTensor`, `ClefFieldDecoderLayerTensor`, `ClefHeadTensor::{EvidenceRoutingLayer, FieldDecoderLayer}`, `ClefHeadTensorValues::{evidence_routing_layer, field_decoder_layer}`, `ClefQuestionKindEmbeddings`, `WidthNotDivisibleByAttentionHeadCount`, `l2_normalized`, `readout_temperature` (Kev head, Decision-2.0 codec and model crates), `min_yes_or_no_probability`, `Decision2ScoreBiasEntries`/`Decision2ScoreBiasEntry`, `ZeroedStateWithNonEmptyKvPrefix`, `ExplicitTensor`, `TinyEngineDriverParts::for_byte_level_transformer`, `byte_level_tokenizer_with_normalizer`, `DecodedClefQuestionLayout`, `request_with_every_question_kind`.
  - **Rejected after checking the code:** Qwen3 `embedding_rows`/`query_heads`/`key_value_heads`/`hidden_size` (they mirror `Qwen3_5Architecture` and `Qwen3_5FullAttention`, reviewed earlier); `ClefHeadLayout` → `*Architecture` and `width` → `model_width` (the head-layout convention and the published `width`; `hidden_dimension` means the backbone's width in every head layout); `Qwen3TensorName` (parallels `Qwen3_5TensorName`); `StatePageNotSaved` (the backend interface verb is save, `recurrent_state_snapshot_saves`); `ResidentStateDoesNotMatchKvPrefix` (named after `RecurrentStateSource::Resident`); `Dev2ScoreBiasV1` (the on-disk tag `dev2-score-bias-v1`); `load` → `read` (round 5).
- **Clef-Flash fetch confirmed (2026-11-26):** all six pinned files of `Cloudflare/clef-flash@22b75507…` are in the shared cache (4 weight shards, `joint_head.safetensors`, `tokenizer.json`; 18 GB, no partial downloads). Real-file tests pass: backbone 427 consumed tensors, head 122 tensors, `mist fetch clef-flash` retrieves every shard, capacity 189 state slots fit and 190 do not. Full gate clean (495 tests; fmt, clippy, `heisenberg.check`, coverage-check).
- **Round-7 blind naming review (multi-stage decisions), verified and applied:**
  - `DecisionCodec::PendingRound` (was `DecisionLayout`; for Clef it is token spans, for OpenJev row purposes plus questions settled in earlier rounds, so "layout" was wrong and clashed with `*HeadLayout`), parameter `pending_round`, `RenderedRound { rows_request, pending_round }`, `DecisionProgress::Continued { next_round }`, `OpenJevPendingRound`, `ClefPendingRound`, `ClefQuestionSpans`, `DecodedClefQuestionSpans`, `pending_round_of`.
  - OpenJev: `first_round_rows` (one word, "round", as `decision_round`), `scores_relative_to_winner`, `OpenJevRowOutcome::{QuestionScored, ChunkScored}`, `ChunkWinners { chunk_scores }`, `OpenJevError::RowsEmpty` (subject first; an internal invariant the types do not encode).
  - Fixtures follow the NotX-able convention: `DriverNotStartable`, `GatewayNotStartable`.
  - Tests: `clef_question_spans_cover_the_instructions_and_options_of_every_question`, `chunked_question_scores_compose_each_option_with_its_chunk_winner`.
  - **Rejected after checking the code:** "answer"/"asked first" in `question_answer_does_not_depend_on_a_chunked_question_asked_first` (matches the sibling isolation tests and `QuestionIsolationRequests.asked_second`); `hidden_dimension` → `hidden_width` (the backbone width in every head layout); "field" → "question" in Clef (the authors' term: `fields`, `field_norm`, "Decide every field jointly"); `whole_question_scores` (handles only whole-question rows; winners rows go through `composed_scores`); `OpenJevChunkScores` → `OpenJevScoredChunk` (optional; the field `chunk_scores` already matches the type).
  - OpenJev chunking re-checked against `helper/shim.py:203-217`: p(i) ∝ p_final(c)·p_chunk(i)/p_chunk(w) equals mist's softmax of z_final[c] + (z_i − z_w); the winner is the first maximum; letters restart per chunk; the winners row shows the original options.
- **Whole-project rules audit (2026-11-26), 500 tests, every check clean:**
  - Clean: no comments, no `#[allow]`/`#[expect]`, no `sleep`, no mocks, no error discarded with `|_|` (each such closure drops an `Ok` value or a replaced map entry), no banned word, no `anyhow`; `.PHONY` above each phony target; MAJOR.MINOR Cargo pins with the lock file; actions pinned by SHA; separate CI jobs.
  - Fixed, each with a failing test first:
    - `OpenAiApiError::AssistantMessageWithoutContentOrToolCalls`: an assistant message with neither was silently rendered as an empty turn (OpenAI requires content unless tool calls are given; the strictness spec says a missing field is an error).
    - `tool_call_id` was accepted and ignored. Qwen's ChatML links tool responses to calls by position, so mist now requires the tool messages after an assistant message to answer its tool calls in order, exactly once: `ToolMessageAnswersAnotherToolCall { tool_call_id, awaited_tool_call_id }`, `ToolMessageWithoutAwaitedToolCall { tool_call_id }`, `ToolCallsNotAnswered { tool_call_ids }`. The check runs after per-message conversion, so earlier validations keep their order.
    - `Decision2Error::ScoreBiasLevelCountNotNumeric { level_count_key, source: ParseIntError }` split from `ScoreBiasLevelCountNotCanonical`, which had swallowed the parse error.
    - Metrics: `GaugeMetric { metric_name, value }` (Display) replaces a tuple array and an infallible `writeln!(…).ok()`; the exposition test pins the identical text.
  - Kept, with reasons: published prompt defaults (Decision-2.0 "No"/"Yes", Clef and OpenJev descriptions) reproduce each model's format; `checked_*` conversions return `None` on overflow by convention; the engine loop and SSE senders ignore a receiver the client dropped, because the spec requires every admitted request to complete; absent OpenAI `reasoning_content`/`tool_calls` mean exactly what the template renders for them.
  - Still blocked: the four spec edits (strictness, chat, scheduling page size, capacity queue wording) were denied by the permission classifier; they need the user to apply them or to allow edits to `.claude/rules/`.
- **M4 readiness:** RTX 5090 (compute capability 12.0), driver 620.73.04, CUDA 13.2 (nvcc V13.2.86) on this host.
- **M4.1 design: CUDA driver FFI crate (2026-11-26).**
  - **Why our own FFI, not cudarc:** Heisenberg H016 allows `unsafe` only in a crate that itself declares foreign functions, so calling cudarc's `unsafe` launch API from mist code would violate it; the plan already fixed "kernels called through our own narrow C ABI" and "`unsafe` only in the FFI crate". cudarc was vetted (0.19.10, MIT/Apache, 12.7M downloads, used by candle) but is not added.
  - **Crate `mist_cuda_driver`** (feature `cuda`; every module behind `cfg(feature = "cuda")`, so the default configuration and CI build it empty): `extern "C"` declarations of the driver API it uses (`cuInit`, `cuDriverGetVersion`, `cuDeviceGet`, `cuDeviceGetName`, `cuDeviceGetAttribute`, `cuDeviceTotalMem_v2`, `cuDevicePrimaryCtxRetain`, `cuDevicePrimaryCtxRelease_v2`, `cuCtxSetCurrent`, `cuMemAlloc_v2`, `cuMemFree_v2`), each in the module that calls it.
    - `CudaStatus { code }::ensure_success(code)`: the one conversion of every driver result; its failure branch is covered by real failures (an ordinal past the device count, an allocation larger than the device).
    - `CudaDevice::open(ordinal)` (init, device, primary context made current), `properties()` → `CudaDeviceProperties { name, compute_capability: CudaComputeCapability { major, minor }, total_memory_bytes, driver_version }`, `close(self)`.
    - `DeviceMemoryArena::reserve(&CudaDevice, byte_count)` and `release(self)`: the startup reservation the stability spec requires; explicit release instead of `Drop`, so a failing free is a typed error.
    - One `CudaDriverError`, a tuple variant per driver call wrapping its `CudaStatus`.
  - **Lints:** the crate keeps every workspace lint except `unsafe_code` in its own `[lints]` table (cargo cannot override one inherited lint). This is the plan's FFI exception; no `allow` is written (H025).
  - **Linking:** `build.rs` adds `$CUDA_PATH/lib/stubs` to the link search path when the toolkit is present; the real driver is loaded at run time from `LD_LIBRARY_PATH`.
  - **Configuration:** Heisenberg configuration `cuda` (`features = ["cuda"]`); Makefile targets `clippy.cuda`, `test.cuda`, `heisenberg.check.cuda`, `coverage.cuda`; CI keeps running only the default configuration.
  - **Tests (this RTX 5090):** the device reports its name and compute capability 12.0; an ordinal past the device count fails with `CUDA_ERROR_INVALID_DEVICE` (101); an allocation larger than the device fails with `CUDA_ERROR_OUT_OF_MEMORY` (2); the RTX 5090 budget (28 GiB) is reserved and released.
  - **Next (M4.2):** a supported-devices catalogue that maps detected properties to a `DeviceProfile` and refuses others; the minimum driver version is stated with the first kernels (the CUDA version they are compiled with).
- **M4.1 done (2026-11-26):** `mist_cuda_driver` (now `mist_cuda_driver_api`) as designed above. Gate: `make fmt clippy clippy.cuda test test.cuda heisenberg.check coverage coverage.cuda` all clean; default 500 tests, cuda 504 tests (4 on the RTX 5090); `heisenberg.check` analyses both configurations in one run (121 rules evaluated; a single-configuration run leaves 10 rules unevaluated); coverage-check clean in each configuration (`cuda_device.rs` 118/118 regions, `build.rs` included).
  - Heisenberg H090 `ResultErrorNotAnError` moved the status conversion into `CudaDevice::driver_result(code, failure)`; `CudaStatus { code }` is plain data inside each error variant.
  - Makefile: `HEISENBERG_WORKSPACE_ARGUMENTS`, `clippy.cuda`, `test.cuda`, `coverage.cuda` (export `target/llvm-cov-cuda.json`). CI still runs only the default configuration, where the crate compiles empty and its build script emits nothing without `CUDA_PATH`.
  - Rule note for the user: the crate's own `[lints]` table repeats every workspace lint except `unsafe_code`, because cargo cannot override one inherited lint; this is the plan's FFI exception and Heisenberg H016 permits `unsafe` exactly there.
  - Also: the RTX 5090 budget's grounding moved from a doc comment (forbidden by the no-comments rule) into this plan.
- **M4.2 done (2026-11-26): supported devices.** `DeviceProfile::device_name()` (the exact name the driver reports; `Rtx5090` is "NVIDIA GeForce RTX 5090"); `mist_supported_devices::SupportedDevices::profile(device_name) -> Result<&dyn DeviceProfile, SupportedDevicesError::UnsupportedDevice { device_name, supported_device_names }>`, an exact identity lookup like `SupportedModels::variant`. Tests: the RTX 5090 name selects its profile; another name is unsupported; the GPU test asserts the detected name equals `Rtx5090.device_name()`. Gate clean in both configurations (502 default / 506 cuda tests).
  - **Next (M4.3):** the startup composition that opens the device, refuses an unsupported one, plans capacity from its profile and reserves the arena; then the first kernels (nvcc → cubin in `OUT_DIR`, loaded with `cuModuleLoadData`), each verified against the f64 reference model on tiny synthetic checkpoints, with the minimum driver version stated by the CUDA version the kernels are built with.
- **Round-8 blind naming review (CUDA crate), verified and applied** (gate clean in both configurations; 502 default / 507 cuda tests):
  - crate `mist_cuda_driver` → `mist_cuda_driver_api` ("driver" already names `mist_engine_driver`);
  - one vocabulary, the wrapped calls' own (`cuMemAlloc`/`cuMemFree`): `allocate_memory`, `free_memory`, `CudaDeviceAllocation`, `DeviceMemoryNotAllocated`, `DeviceMemoryNotFreed`, tests `memory_larger_than_the_device_is_not_allocated` and `device_budget_is_allocated_and_freed`. "reserve/release" are CUDA VMM terms (`cuMemAddressReserve`, `cuMemRelease`) and "arena" promises sub-allocation this type does not do;
  - `make_current`, `PrimaryContextNotMadeCurrent`;
  - `driver_cuda_version: CudaVersion { major, minor }` with `CudaVersion::from_driver_encoding` (cuda.h: "(1000 * major + 10 * minor). For example, CUDA 9.2 would be represented by 9020", unit-tested on that example), `DriverCudaVersionNotQueried`: the value is the CUDA version the driver supports, not the display-driver release.
  - **Rejected:** removing `DeviceNameCapacityExceedsCInt` (a compile-time conversion needs an `as` cast that clippy denies; the typed conversion leaves no uncovered region).
- **M4.3a done:** `CudaDevice::{copy_to_device, copy_from_device}(allocation, byte_offset, bytes)` (`cuMemcpyHtoD_v2`/`cuMemcpyDtoH_v2`), bounds-checked before any driver call (`CopyToDeviceOutsideAllocation`/`CopyFromDeviceOutsideAllocation { byte_offset, byte_count, allocation_byte_count }`), `DeviceMemoryNotWritten`/`DeviceMemoryNotRead`. GPU tests: bytes written at an offset read back there; reads and writes past the allocation are rejected. Gate clean (502 default / 510 cuda).
- **M4.3b design: kernel build.** Heisenberg forbids negated cfgs (H021) and measures build scripts, so a build script cannot compile kernels only when the `cuda` feature is on (one branch would always be unexecuted, and the default configuration would need a negated `main`). Heisenberg's out_dirs setting exists for "a build script that cannot run on every host", which points to the intended model: the kernel crate's build script always runs nvcc (branch-free, fully covered), and only the Rust code that loads and launches kernels (linking libcuda) is gated by `cuda`. Consequences: Linux builds, CI included, need the CUDA toolkit (nvcc only; no GPU), and hosts without it analyse through a declared out_dir.
  - `mist_cuda_build` (the plan's build library): `NvccCubinCompilation { source_path, cubin_path, gpu_architecture }::compile()` runs `nvcc --cubin --gpu-architecture=sm_120 --Werror all-warnings`, with typed errors (`NvccNotRunnable`, `NvccFailed { status }`), tested with a valid and an invalid source.
  - `mist_cuda_kernels` (an FFI crate like `mist_cuda_driver_api`): `build.rs` compiles `kernels/*.cu` into `OUT_DIR`; behind `cuda`, the cubins are embedded, loaded with `cuModuleLoadData` and launched through typed wrappers, so each kernel's signature lives next to its source.
  - First kernel: gathering embedding rows by token id, verified bit for bit against the rows of a synthetic BF16 checkpoint.
- **M4.3b done (2026-11-26): first kernel.** Gate clean in both configurations (504 default / 515 cuda tests; 121 Heisenberg rules; coverage-check clean in each).
  - `CudaStatus::result_of(code, failure) -> Result<(), TError>`: the one driver-result conversion, generic over the caller's error (H090 forbids `CudaStatus` itself as `Err`), shared by both FFI crates.
  - `mist_cuda_build`: `NvccCubinCompilation { source_path, cubin_path, gpu_architecture: CudaGpuArchitecture::Sm120 }::compile()` (`nvcc --cubin --gpu-architecture=sm_120 --Werror all-warnings`), `CudaBuildError::{NvccFailed { source_path, status }, NvccNotRunnable}`; tests: a valid source compiles to a cubin, a source with a warning (#177-D) fails.
  - `mist_cuda_kernels`: `build/main.rs` (own `KernelBuildScriptError::{KernelNotCompiled, OutDirNotSet}`, H086 forbids issuing the library's error) always compiles `kernels/gather_embedding_rows.cu`; behind `cuda`, `CudaKernels::{load, gather_embedding_rows, unload}` embeds the cubin, loads it with `cuModuleLoadData` and launches through the typed `GatherEmbeddingRows` arguments, checking every buffer's size first (`GatherEmbeddingRowsBufferTooSmall`/`…ByteCountOverflow { buffer: GatherEmbeddingRowsBuffer }`).
  - The kernel copies one row per block, one warp per block, and `__trap()`s on a token id past the embedding rows; measured on the RTX 5090, the launch then fails with 719 (`CUDA_ERROR_LAUNCH_FAILED`). GPU tests: rows gathered by token id match exactly; an output buffer one byte short is rejected; an out-of-range token id fails the kernel.
  - CI: a local composite action `install-nvcc` (NVIDIA's ubuntu2404 repository, keyring checked by SHA-256 `d2a6b11c…6dba`, every package pinned, `cuda-nvcc-13-2=13.2.86-1`, matching this host's V13.2.86) runs before `make clippy` and `make test`; runners pinned to `ubuntu-24.04` instead of the floating `ubuntu-latest`.
- **Round-9 blind naming review (kernel build), verified and applied** (gate clean in both configurations, 504 default / 515 cuda tests):
  - `CudaBuildError::SourceNotCompiled { source_path, status }` (subject plus NotXed, matching `KernelNotCompiled` and the test name);
  - `checked_byte_count` (the overflow-checked convention);
  - each launch and module error names its kernel: `GatherEmbeddingRowsModuleNotLoaded`, `…ModuleNotUnloaded`, `…NotLaunched`, `…NotCompleted` (one module per .cu file);
  - `GatherEmbeddingRows.row_element_count: NonZeroU32` (the unit next to byte counts was unclear, and a zero-width launch is now unrepresentable);
  - block size: `THREADS_PER_WARP` named a hardware fact the kernel does not rely on; the launch now uses one thread per row element up to `MAX_THREADS_PER_BLOCK` = 1024, CUDA's documented per-block limit, with the kernel's stride loop covering wider rows;
  - design fix: `CudaKernels<'device>` borrows the device it was loaded on, so its handles cannot be launched in another context (`gather_embedding_rows(&self, arguments)`, `unload(self)`).
  - Kept: `result_of`, `mist_cuda_build`, `NvccCubinCompilation::compile`, `CudaKernels`, `GatherEmbeddingRowsBuffer`, `install-nvcc` (it installs the compiler and its dependency closure, not the toolkit). The trap stays a last-resort assertion: prompt token ids are validated against the vocabulary at submission, and nextest isolates each test in its own process, so the sticky launch failure cannot leak between tests.
- **M4.3c done (2026-11-26): RMSNorm kernel.** Gate clean in both configurations (505 default / 518 cuda tests).
  - `rms_norm_rows` (BF16 rows in and out, F32 weight, F32 epsilon): one block per row in whole warps (`min(width, 1024)` rounded up to 32; the reduction uses full-warp shuffles), f32 `__fmaf_rn` sum of squares, warp xor-butterfly then cross-warp sum, and every later operation an explicit `__f*_rn` intrinsic, so nothing is contracted and the result is deterministic and batch-invariant.
  - `CudaKernels` now loads every kernel through one path: `LoadedKernel { module, function, failures: KernelFailures }`, where `KernelFailures` holds that kernel's tuple-variant error constructors, so launch and unload code is shared without losing which kernel failed; `KernelBuffer` names every argument buffer for the one size check (`KernelBufferTooSmall`/`KernelBufferByteCountOverflow`).
  - Verification (`mist_cuda_kernels_tests`, a test crate because it uses the f64 reference): `RoundingErrorBound { rounding_count }::bf16_result_relative_to_f64_reference()` = (γ32 + u_bf16 + γ32·u_bf16 + γ64)/(1 − γ64) with γ_k = k·u/(1 − k·u) (Higham, Lemma 3.1), u = machine epsilon / 2 for f32 and f64, u_bf16 = 2⁻⁸; RMSNorm makes n + 6 roundings per output on both sides (fma sum of squares, mean, epsilon, square root, reciprocal, two products). Tests: three rows of width 1500 (block 1024 plus the stride loop and a partial last warp) match the reference within the bound element by element; a row is bit-identical alone and among other rows.
  - Rules audit, continued: two tuple accumulators removed: `Philox4x32_10::block` now folds the counter over `iter::successors` round keys (Random123 known answers unchanged), and the reference `inverse_root_mean_square` computes sum and count separately (same values).
- **M4.3d done (2026-11-26): linear projection kernel (correctness baseline).** Gate clean in both configurations (505 default / 521 cuda tests).
  - `linear_rows` (BF16 rows times the checkpoint's [output, input] BF16 weight, transposed; f32 `__fmaf_rn` accumulation in ascending input order; one thread per output element; rows on grid x, output-column blocks on grid y). Deterministic and batch-invariant by construction; it is the correctness baseline the CUTLASS kernel must later meet within the same bounds.
  - `LaunchShape { block_count_x, block_count_y, threads_per_block }`; `LinearRowsOutputColumnBlocksPastGridLimit { output_column_block_count, grid_block_count_limit }` guards CUDA's documented grid-y limit of 65,535 blocks (test: 65,535 × 1024 + 1 columns need 65,536 blocks and are rejected before launch).
  - `RoundingErrorBound::bf16_dot_product_tolerance(reference, Σ|aᵢbᵢ|)` = u_bf16·|r| + (1 + u_bf16)(γ32 + γ64)·S/(1 − γ64) (Higham's dot-product bound γ_K·Σ|aᵢbᵢ| on both sides, then the BF16 rounding). Tests: 3 × 1500 → 1100 (two column blocks, one partial) within the bound element by element; a row bit-identical alone and among other rows.
  - Test fixtures: `KernelCaseDevice { device }::{allocated, uploaded, downloaded_bf16}` shared by the RMSNorm and linear cases; `CudaKernelsTestsError::{DimensionExceedsUsize, InputRowsNotBf16, OutputByteCountOverflow, OutputRowsNotBf16, …}`.
- **Round-10 blind naming review (RMSNorm, linear, test bounds), verified and applied** (gate clean in both configurations, 505 default / 521 cuda tests):
  - one axis vocabulary: `column_count` (gather, RMSNorm), `input_column_count`/`output_column_count` (linear), matching `row_count` and the existing "column" in `LinearRowsOutputColumnBlocksPastGridLimit { output_column_block_count, max_grid_block_count_y }`;
  - `RmsNormRows.scale` (the effective multiplier, e.g. a precomputed 1 + w for Qwen3.5), `KernelBufferArgument` (it tags an argument, not memory) with `RmsNormRowsScale`, `KernelBufferRequiredByteCountOverflow`, `KernelErrorVariants`/`error_variants` (constructors, not failures that happened);
  - bounds: `rounded_operation_count` (the same count applies to the f32 kernel and the f64 reference, so no precision prefix), `bf16_result_relative_tolerance()`, `bf16_dot_product_absolute_tolerance(reference_value, sum_of_absolute_products)`; `sums_of_absolute_products` removes the |Σ| vs Σ|·| ambiguity the bound depends on;
  - test fixtures: `KernelCaseDeviceMemory`, `kernel_output_rows`; `DeviceMemoryNotUsable` split into `DeviceMemoryNotAllocated`/`NotWritten`/`NotRead`; decode failures named after their cause, `EncodedOperandByteCountNotBf16Multiple` and `DownloadedByteCountNotBf16Multiple`;
  - parallel test names: `rms_norm_rows_output_is_identical_for_a_row_alone_and_among_other_rows`, `linear_rows_output_is_identical_for_a_row_alone_and_among_other_rows`, `linear_rows_output_column_blocks_past_the_grid_limit_are_rejected`.
  - Kept: the `GatherEmbeddingRowsEmbeddingRows` stutter (mechanical rule), `LaunchShape`, `THREADS_PER_WARP`, `MAX_THREADS_PER_BLOCK` (a cap the launch sizes are clamped to), `linear_rows` (to be revisited when FP8/NVFP4 projections arrive). The LM head fits the grid limit: a 248,320-column vocabulary needs 243 column blocks.
- **M4.3e done (2026-11-26): rotary position embedding kernel.** Gate clean in both configurations (506 default / 525 cuda tests).
  - `mist_rotary_inverse_frequencies::RotaryInverseFrequencies { values }::new(base, rotated_dimensions_per_head)`: the production home of base^(−2i/d); the reference `RotaryPositionEmbedding::new` now takes its frequencies from it (no second copy of the formula).
  - `rotate_heads` (in place on BF16 heads [token, head, column]; one block per token × head on grid x × y, one thread per rotated pair; half-split pairs i and i + d/2 as in the reference; columns past the rotated ones are untouched). Angles, `sincos` and the rotation run in f64 with explicit `__d*_rn` in the reference's order, then `__double2bfloat16` (round to nearest even, per cuda_bf16.h). f64 was chosen because an f32 table needs an f64→f32 `as` cast that clippy denies, and f32 angles lose about 10⁻³ rad at long positions; the f64 work is a few operations per pair.
  - Guards: `RotateHeadsHeadCountPastGridLimit`, `RotateHeadsRotatedPairsPastBlockLimit` (the documented 65,535 and 1,024 limits), `RotateHeadsRotatedColumnsPastHead` (tested: 32 pairs need 64 columns, a 63-column head is rejected).
  - Verification: the dot-product bound with 4 rounded operations per term (product, sum and the trig error, `sincos` documented within 2 ulp), where each |cos| and |sin| factor gets an absolute allowance of 2u·|angle| because both sides round the angle and |d cos/dθ| ≤ 1 (the relative bound alone would fail near zeros of cos or sin). Tests: 3 tokens at positions 0, 7 and 16,000 × 2 heads × 256 columns, 32 rotated pairs, base 10⁷, within the bound element by element; a token bit-identical alone and among other tokens.
- **M4.3f done (2026-11-26): element-wise kernels.** Gate clean in both configurations (506 default / 527 cuda tests).
  - Decision: the residual stream stays BF16 (as Hugging Face and vLLM run Qwen3.5; it halves residual bandwidth and matches the BF16 rows every kernel already takes).
  - `add_elements` (residual add: f64 sum of the two BF16 operands, which is exact for any exponent gap that can change the rounding, then one `__double2bfloat16`) and `swiglu_elements` (f32 sigmoid in its overflow-safe form, 1/(1 + e^(−x)) for x ≥ 0 and e^x/(1 + e^x) below, `expf` documented within 2 ulp, then the explicitly rounded products). One thread per element, 1,024 per block.
  - `CudaKernel` (crate-private enum: `cubin`, `function_name`, `error_variants` per kernel) replaced per-kernel constants and keeps `CudaKernels::load` within clippy's function size as kernels are added.
  - Tests (shared `ElementPairCase` taking the launch as a closure): 2,500 elements (three blocks, the last partial) within the relative bound against f64 a + b (1 rounded operation) and against the reference `silu(gate) · up` (6: `expf` counted as 2, the add, the divide and two products), gate in [−8, 8].
- **M4.3g done (2026-11-26): paged attention baseline.** Gate clean in both configurations (506 default / 530 cuda tests).
  - Reference: the private per-query attention became `ScaledDotProductAttention { scale, head_dimension }::attend` (used by `GroupedQueryAttention` and by the kernel tests; behaviour unchanged).
  - `write_key_value_slots` scatters each token's keys and values into its slot (slot = page × tokens_per_page + offset, computed by the host from the page table; a slot past the cache traps).
  - `attend_heads`: causal grouped-query attention over paged slots; one block per token × query head, one thread per head dimension (whole warps, ≤ 1,024); each token reads its keys through its page-table offset and position, and query head h uses key-value head h / (query heads per key-value head), as the reference does. Correctness baseline only (production attention is FlashInfer, per the plan): everything in f64 (exact BF16 products, fixed-order block sum, online softmax with `exp`, one final `__double2bfloat16`), so its error is essentially the BF16 rounding; it is slow by design. Page-table or slot lookups past their buffers trap.
  - Arguments grouped by responsibility: `KeyValueSlots { key_slots, value_slots, slot_count, tokens_per_page, key_value_head_count, head_dimension }` (the cache and its layout), `TokenKeyRanges { page_table, page_table_entry_count, token_page_table_offsets, token_positions }` (where each token's keys are), composed by `AttendHeads` and `WriteKeyValueSlots`. Host guards: head dimension within the block limit and whole warps, query heads within the grid limit and divisible by key-value heads. `checked_byte_count` takes any number of dimensions.
  - Tolerance: the dot-product form with n = D + 3K + 4 + 2R rounded operations (score sum, three per key in the online softmax, the scaling and final divide, and the rounding of score differences up to the score range R), applied to Σₖ pₖ|vₖ| from the reference's own `attend` over absolute values; because the kernel runs in f64, the f32 γₙ term in the helper is a strict over-estimate of its error. Tests: 3 tokens of two sequences whose pages are out of order ([5, 1, 3] and [0, 4]), 4 query heads over 2 key-value heads, dimension 64, within the bound element by element; a token bit-identical alone and among other tokens; written slots hold exactly the new keys and values and the other slots stay zero.
- **M4.3h done (2026-11-26): gated delta rule kernel.** Gate clean in both configurations (506 default / 532 cuda tests).
  - Reference: `delta_rule_decay_factor(a_log, dt_bias, decay_input)` extracted from `GatedDeltaNet` (shared by the reference and the kernel tests); `GatedDeltaRuleHeadState::column_norms()` for the tests' bound.
  - `gated_delta_rule_heads`: one block per sequence × value head, one thread per state column (no cross-thread reductions, deterministic); tokens of a sequence in order; decay exp(−exp(A_log)·softplus(a + dt_bias)) with PyTorch's softplus threshold of 20, β = σ(b), then S ← decay·S, δ = β(v − Sᵀk), S ← k·δ + S, output Sᵀq, all in f64 in exactly the reference's operation order (`__fma_rn` for its `mul_add`); the state is stored as the architecture's declared F32 after every token (`runtime_cache_dtypes.delta_rule_state`), the output rounded once to BF16. Each sequence's token range and state slot are checked on the device (traps).
  - Arguments by responsibility: `DeltaRuleTokenInputs`, `DeltaRuleGateParameters { a_logs, dt_biases }` (f64, decoded exactly from the checkpoint), `DeltaRuleSequences { token_starts, token_counts, state_slots }`, `DeltaRuleStates { states, state_slot_count, value_head_count, query_key_head_count, key_dimension, value_dimension }`; buffer checks read as a list of `BufferRequirement`s.
  - Bound: with ‖k‖₂ ≈ 1 and β ≤ 1 each column's update decay·(I − βkkᵀ)Sⱼ + βk vⱼ is a contraction, so per token the F32 storage rounding adds at most u₃₂·‖Sⱼ‖₂ to that column's error and earlier errors never grow; the test accumulates eₜ = eₜ₋₁ + u₃₂(‖Sⱼ,ₜ‖₂ + eₜ₋₁) + γ64ₙ(‖Sⱼ,ₜ₋₁‖₂ + ‖k‖(|vⱼ| + ‖Sⱼ,ₜ₋₁‖‖k‖)) with n = 2·dk + 16 (the kernel's and the reference's f64 operations and transcendental differences), and allows u_bf16·|r| + (1 + u_bf16)·‖q‖₂·(eₜ + γ64ₙ‖Sⱼ,ₜ‖₂).
  - Tests: two sequences with interleaved state slots, 2 value heads over 1 query-key head, dimension 32, normalized keys, within the bound element by element; a sequence split across two launches gives bit-identical outputs to one launch (the property chunked prefill relies on).
  - Test fixtures written flat with `?` (test libraries are outside Heisenberg's coverage rule); a deeply nested closure chain had made clippy run for over ten minutes. `Bf16Rounding::rounded_values` removed a duplicated function body.
- **M4.3i done (2026-11-26): the remaining layer kernels.** Gate clean in both configurations (506 default / 537 cuda tests).
  - Shared device code: `kernels/reductions.cuh` (`mist::warp_sum`, `mist::block_sum` for f32 and f64 with explicit rounding) and `kernels/activations.cuh` (`mist::sigmoid`, overflow-safe); `rms_norm_rows`, `attend_heads` and `swiglu_elements` now include them (same reduction order, so their results are unchanged).
  - `causal_convolve_channels`: depthwise causal convolution fused with SiLU, in f64 in the reference's order (tap FMAs oldest input first, x·1/(1 + e^(−x))); one thread per channel and one block row per sequence; the per-slot state holds the previous kernel_size − 1 raw BF16 inputs (exact in the declared F32) and is shifted in place in an order that never overwrites a value still to be read. `StateSlotSequences` (renamed from `DeltaRuleSequences`) now serves both the convolution and the delta rule; `ConvolutionStates { states, state_slot_count, channel_count, kernel_size }`.
  - `l2_normalize_rows` (f64: 1/√(Σx² + ε), times x, times scale, as the reference), `gated_rms_norm_rows` (f32 RMSNorm, times scale, times silu(gate)), `sigmoid_gate_elements` (value·σ(gate), the attention output gate).
  - `CudaKernels` now loads `CudaKernel::all()` into a list and launches by identity (`KernelNotLoaded { kernel }` if absent); the nested load chain had made type checking run for over ten minutes. `KernelErrorVariants::of(kernel)` breaks the module cycle between the kernel list and the error. The three element-wise kernels share one private launcher, `element_pair`.
  - Tests: convolution within u_bf16·|r| + (1 + u_bf16)(γ32 + γ64)(1.1·Σ|w||x| + |r|) over K + 6 rounded operations (1.1 bounds SiLU's slope, whose maximum is about 1.0998), and bit-identical when a sequence is split across launches including launches shorter than the history window; L2 normalisation, gated RMSNorm (width 1,500) and the sigmoid gate within their relative bounds.
- **M4.3j done (2026-11-26): device regions and the logits path.** Gate clean in both configurations (540 cuda tests).
  - `CudaDeviceRegion { device_pointer, byte_count }::sub_region(byte_offset, byte_count)` (`SubRegionOutsideRegion`); `CudaDeviceAllocation { region }` derefs to it; copies and every kernel argument take `&CudaDeviceRegion`, so one startup allocation can be carved into weight, KV, state and workspace regions.
  - `kernels/linear_dot.cuh` (`mist::linear_dot`, the f32 `__fmaf_rn` dot product in ascending input order) is shared by `linear_rows` (BF16 output) and the new `logit_rows` (F32 output, no BF16 rounding, for the LM head).
  - Rust: one private `project_rows(ProjectionKernel { kernel, output_element_bytes, input_rows_argument, weight_argument, output_rows_argument }, LinearRows)` launches both; the grid guard is `ProjectionOutputColumnBlocksPastGridLimit { kernel, .. }`, so errors still name their kernel.
  - Tests: `KernelCaseDeviceMemory::downloaded(allocation, dtype)` decodes by dtype; `LinearRowsCase::kernel_output_rows(memory, output_dtype, launch)` is shared by the linear and logit tests; `RoundingErrorBound::f32_dot_product_absolute_tolerance(Σ|ab|)` = (γ32 + γ64)·S/(1 − γ64), and the BF16 bound is now u_bf16·|r| + (1 + u_bf16)·that. `logit_rows_match_the_reference_within_their_rounding_bound` (3 × 1500 → 1100) passes.
- **M4.4 design: the CUDA backend (2026-11-26).**
  - **One mapping from checkpoint to decoder.** New production crate `mist_decoder_layout`: `DecoderLayout { embedding, layers, final_norm, lm_head }` with `DecoderLayerLayout { input_norm, token_mixer, post_attention_norm, mlp }`, `TokenMixerLayout::{FullAttention, GatedFullAttention, GatedDeltaNet}`, `ProjectionLayout { tensor_name, input_width, output_width }`, `RmsNormLayout { weight_tensor_name, weight_form: RmsNormWeightForm::{Scale, ZeroCentered}, epsilon }`, `LmHeadLayout::{TiedToEmbedding, Untied}`. `Qwen3_5Architecture` and `Qwen3Architecture` build it (`checked_decoder_layout`); the reference transformer is built from it (`ReferenceTransformer::from_decoder_layout`), replacing the two hand-written loaders' mappings, and the CUDA loader reads the same layout.
  - **Layouts the kernels need, by weight slicing (no kernel changes):** the gated attention's `q_proj` interleaves [query, gate] rows per head, so the loader uploads the query rows of every head, then the gate rows, and runs two projections; `in_proj_qkv` and `conv1d` are cut into their q, k and v row and channel ranges, each convolved with its own state region, so q and k rows are contiguous for `l2_normalize_rows` and the delta rule. Each output element is the same dot product, so numerics are unchanged.
  - **Memory:** one allocation at startup, carved into weights, KV pages, state slots (convolution and delta-rule), the step workspace and the step's host-to-device staging; serving allocates nothing.
  - **Verification:** exact properties first (a sequence's outputs bit-identical alone and batched, across chunked prefill and across snapshot resume), then agreement with the reference backend on tiny synthetic checkpoints.
- **M4.4 progress (2026-11-26):**
  - Done: `mist_decoder_layout` (+ `checked_layout_dimensions`, `RmsNormWeightForm::scales` generic over f32/f64), `Qwen3_5Architecture::checked_decoder_layout` / `Qwen3Architecture::checked_decoder_layout` (head grouping validated; tests for uneven query and value heads), `ReferenceTransformer::from_decoder_layout` (the two reference loaders shrink to one call; all 511 tests, including measured fixtures, unchanged, so the reference is bit-identical), `Qwen3_5LinearAttention::l2_norm_epsilon()` (1e-6, HF `l2norm`), `Dtype::decode_to_f32` as the one decoder with `decode_to_f64` its exact widening.
  - Done: `CudaDevice::{copy_within_device, zero_memory}` (`cuMemcpyDtoD_v2`, `cuMemsetD8_v2`, GPU-tested); `CudaKernels` owns its `CudaDevice` (`device()`, `unload` returns it) and both are `Send`, because the engine runs its backend on its own thread and every call makes the primary context current first.
  - Done: `mist_cuda_memory_layout` (pure, default configuration): `CudaFixedMemoryLayout` (weights as `WeightUpload { region, source: WeightUploadSource::{TensorRows, NormScales, RotaryInverseFrequencies} }`, the gated `q_proj` split into interleaved query/gate row ranges, `in_proj_qkv` and `conv1d` split into q/k/v ranges, derived f32 norm scales and f64 convolution/`A_log`/`dt_bias`/inverse frequencies, the step workspace for the token budget and batch rows), `CudaCacheMemoryLayout` (per-layer KV unit arrays and recurrent-state unit arrays, `checked_kv_page_fragments`, `checked_state_slot_fragments`), `RegionCopy::pairing` for snapshot copies, `ArenaCursor` that keeps its first failure so no `?` path is left uncovered. Tests: the fragments of a KV page and a state slot hold exactly `checked_kv_cache_bytes_per_token × 64` and `checked_bytes_per_state_slot`, so the arena matches the capacity plan byte for byte.
  - Done: `CapacityPlan::with_most_state_slots` (the backend's batch rows cut to the most that leave one full-context sequence; `NoStateSlotBesideFullContextSequence`): Clef-Flash 189 of 256, stateless Kai keeps 256.
  - **CUDA profile, grounded:** 64-token KV pages (the plan's page size); step token budget 2048 and at most 256 batch rows, which are vLLM v0.34.0's `vllm serve` defaults on a GPU under 70 GiB (`vllm/engine/arg_utils.py:3034-3043`, read from the tag), so "at least vLLM with default settings" compares like with like; graph pool 0 until CUDA graphs exist; workspace = fixed layout bytes − checkpoint weight bytes, so the plan's fixed costs equal the arena's fixed part exactly.
  - **Interpretation to report:** the state-slot count is min(256, the most that fit beside one full-context sequence), read as "one state slot per batch row" with the backend's batch rows limited by memory.
  - **Done after that:**
    - RMSNorm kernels take an f64 epsilon rounded on the device with `__double2float_rn`; `ModelArchitecture::checked_decoder_layout`.
    - `mist_cuda_device_region` (pure): `CudaDeviceRegion` and `sub_region` (`CudaDeviceRegionError::SubRegionOutsideRegion`) moved out of the driver crate, so the memory layout is computed directly in device addresses: `CudaMemoryLayout::new(decoder_layout, step_capacity, cache_capacity, base_device_pointer)` lays out the fixed part (weights, derived parameters, workspace) from the base and the caches after it in one traversal (a first pass measures the fixed size), and every `CudaLayerRegions` pairs its regions with its layout data (`CudaRmsNormRegions { layout, scale }`, `CudaMlpRegions`, `CudaTokenMixerRegions::{FullAttention, GatedDeltaNet, GatedFullAttention} { layout, weights, cache, .. }`), so the step program never matches two enums against each other. CUDA allocations are 256-byte aligned, so the layout at base 0 (profile) and at the arena's base (load) are byte-identical; load checks it (`ArenaLayoutDependsOnItsDevicePointer`).
    - `mist_backend_cuda` (feature `cuda`): `CudaBackend::{backend_profile(architecture, max_context_tokens), load(kernels, architecture, weight_shard_paths, capacity_plan), unload}` and `Backend`. Load validates the checkpoint, uploads each `WeightUpload` exactly (`WeightNotExactInBf16` for weights BF16 cannot hold, e.g. the F32 embeddings of Kai and Eos, which need an F32 gather and logit path), checks the cache bytes against the plan (`CacheLayoutDisagreesWithCapacityPlan`). A step is planned on the host (`StepPlan`/`PlannedSequence`: state slots, pages, token ids, positions, KV slots, snapshot offsets and readouts validated with typed errors), split into rounds at snapshot saves (the kernels are split-invariant), and run by `CudaForwardPass` (metadata upload, embedding gather, per layer RMSNorm → gated attention (query/gate split, q/k norm, rotary, KV write, paged attention, sigmoid gate) or gated DeltaNet (q/k/v/z/b/a projections, three convolutions, L2 norms, delta rule, gated norm) → residual → RMSNorm → SwiGLU MLP → residual, final norm); readouts gather rows, logits run `logit_rows` in chunks of the batch rows. Recurrent state: `Zeroed` zeroes the slot's fragments, `Snapshot` and saves copy between slot and page fragments with `RegionCopy::pairing`.
    - `mist_backend_cuda_tests` (GPU, 18 tests): bit-identical logits alone vs batched, across a prefill split over steps (gated and ungated attention), and across snapshot resume into another slot; logits equal the device's own final hidden states times the tied embedding or untied `lm_head` rows within the f32 dot-product bound; typed rejections for every step validation, a weight not exact in BF16 and a plan larger than the device. Test fixtures use head dimension 32 (`attend_heads` runs whole warps; real models use 128 and 256).
    - Observed, not yet asserted: prefill logits of the tiny synthetic Qwen3.5 agree with the f64 reference to about 1% (e.g. 1.3274 vs 1.3115), consistent with BF16 activations. **Next verification step:** a rigorous end-to-end bound by midpoint-radius (interval) propagation through the reference, with the device's BF16 storage points and each kernel's proven bound as radii, so the agreement test needs no invented tolerance.
  - Done after that (22 GPU tests): the Qwen3.5-0.8B CUDA plan on the RTX 5090 (256 state slots, 29,140 KV pages of 64 tokens, workspace 471,134,016 B), unload returning kernels that load another backend, a snapshot saved before a step's new tokens, the backend's reported rows and profile. Independent check (release scratch binary `scratchpad/cuda_paris_check`): the CUDA backend continues "The capital of France is" with " Paris.\nThe" on the published Qwen3.5-0.8B, as the f64 reference does; load 3.3 s, about 115 ms per step with the synchronizing baseline kernels.
  - **`mist serve` design (M4.5):** generation models first. The model crate states its end-of-generation token texts (Qwen3.5-0.8B: `<|im_end|>`, the published tokenizer's `eos_token`, id 248046, and `<|endoftext|>`, `text_config.eos_token_id`, id 248044, read from the files at the pinned commit); the composition resolves them by exact vocabulary lookup. Startup: open device 0, refuse an unsupported device or a driver older than the CUDA version the kernels are built with (13.2), `CudaBackend::backend_profile` → `CapacityPlan::with_most_state_slots` → `CudaBackend::load` → `InferenceEngine` → `EngineDriver` with a one-token warmup → native status and generation APIs plus the OpenAI API → `MistServer::serve` until Ctrl-C. Decision models follow with their gateways.
  - **M4.5 done (2026-11-26): `mist serve <model> <address>` on the CUDA backend** for generation models.
    - `GenerationModelVariant::end_of_generation_token_texts` (Qwen3.5-0.8B: `<|im_end|>`, `<|endoftext|>`; real-file test: they are the published ids 248046 and 248044); `SupportedModels` holds `SupportedModel::{Generation, Decision}` with `generation_variant` (`NotAGenerationModel`).
    - `Dtype::exact_bf16_bytes` (BF16: the bytes themselves; F32: the high halves when every low half is zero), so BF16 checkpoints upload as byte copies and the debug-build load of Qwen3.5-0.8B fits a test.
    - `mist_cuda_serving_device::CudaServingDevice::open(&SupportedDevices)`: device 0, refuses an unsupported device and a driver whose CUDA version is older than 13.2 (the toolkit the kernels are compiled with), loads the kernels. `CudaDevice` and loaded kernel handles are `Send + Sync` (the HTTP layers require a `Sync` backend; the driver API is thread-safe and every call makes the primary context current).
    - `mist_cuda_generation_server::CudaGenerationServer { variant, device_profile, checkpoint_files }::start(kernels)`: vocabulary and end tokens, `backend_profile` → `CapacityPlan::with_most_state_slots` → `CudaBackend::load` → token byte table → grammar compiler → `InferenceEngine` → `EngineDriver` with a one-token warmup → native status and generation APIs and the OpenAI API, refusing an engine that does not become ready.
    - `mist serve` (feature `cuda`): resolves the cached pinned files, opens the device, installs its interrupt handler and prints `mist loads <model>`, loads, prints `mist serves <model> at <address>` once listening, serves until Ctrl-C, then finishes in-flight work and exits 0. An interrupt received while loading shuts it down as soon as loading finishes.
    - Verified by hand on the release build: `/v1/health` ready, `/v1/capacity` = the CUDA plan, a chat completion answers " Paris" (finish `stop`), streaming delivers token chunks. Binary tests (cuda, real model): the debug `mist serve qwen3.5-0.8b` answers the chat completion and exits 0 on SIGINT (4 s); serving a decision model and an uncached model exit with failure.
  - **Done after M4.5 (all pushed to `main`):**
    - Tests that need tokio and serde_json live in the test crate `mist_cuda_generation_server_tests` (Heisenberg H046: a production package must not declare an outside test library; the remedy is a test crate, not avoiding the library). It serves the real Qwen3.5-0.8B in-process and checks the " Paris" chat completion and a shutdown; `mist/tests` keeps only process-level checks (serving line and exit 0 on SIGINT, refused decision and uncached models).
    - `SafetensorsDtype` (typed `Dtype::safetensors_dtype`); `EmbeddingLayout.dtype`; `DeviceWeightFormat::{Bf16, F32, F64}::of_checkpoint_dtype` keeps an F32 embedding in F32; kernels `gather_f32_embedding_rows` (exact round-to-nearest-even into the BF16 residual stream, tested bit for bit on ties) and `f32_weight_logit_rows` (`linear_dot` templated on the weight type; tested within the f32 dot-product bound); the backend selects them from the embedding dtype (tied LM heads follow the embedding).
    - Kernel launch errors name their kernel (`KernelNotLaunched { kernel, status }` and the four others) instead of five variants per kernel; `CudaStatus::is_success`.
    - Independent check (release scratch `scratchpad/cuda_kai_check`): Decision-2.0 Kai-0.6B loads on CUDA (plan: 256 slots, 3,853 pages of 64 tokens) and its final hidden state of a 13-token text is within 0.76% (relative norm) of the f64 reference, cosine 0.99998.
    - CI: every job of the first pushes fails within 3 s with no runner assigned and no steps (an account-level block, e.g. Actions billing); annotations are not readable with the available token. Reported to the user.
  - **Next:** decision models in `mist serve` (gateway per family); the midpoint-radius end-to-end bound; performance (asynchronous launches, CUDA graphs, tensor-core GEMMs, FlashInfer attention) and `mist_bench` against vLLM.
  - **Done 2026-11-26 (`f0d65a0`): Decision-2.0 and Clef served by `mist serve`.**
    - `mist_cuda_generation_server` became `mist_cuda_model_server`: `CudaModelServer { supported_model, device_profile, checkpoint_file_paths }` dispatches by family; `LoadedCudaEngine::{load, start}` and `ReadyCudaEngine` are shared by `CudaGenerationServer` and the generic `CudaDecisionServer<TDecisionCodec>` (status + `/v1/decide`; warmup = one decision row of the lowest assigned token id, `TokenByteTable::lowest_vocabulary_token_id`). `CheckpointFilePaths::find_cached(variant)` resolves pinned files; tests pass synthetic paths.
    - Family traits `Decision2ModelVariant` and `ClefModelVariant`; `SupportedModel::{Clef, Decision, Decision2, Generation}` (`Decision` holds Kev until its CUDA path exists; serving it is `DecisionFamilyNotServable`). Codec assembly lives in the family crates: `Decision2DecisionCodec::read`, `ClefDecisionCodec::read`; `Decision2ScoreBias::read(&[paths])` reads every pinned score-bias file (none for Eos).
    - `DeviceProfile` and `ModelVariant` are `Send` (immutable descriptions).
    - Load speed: `LocatedTensor::read_spans` reads only the selected row spans in one pass (`FileByteRange::read_consecutive`); `Dtype::exact_bf16_bytes`/`exact_f32_bytes` take ownership and copy nothing when the device format is the checkpoint's. Eos backend load 13.1 s -> 2.0 s (debug).
    - Linear kernels (`linear_rows`, `logit_rows`, `f32_weight_logit_rows`): one warp per output column, coalesced weight reads, lane-strided f32 FMA then the fixed xor-butterfly warp sum; rows stay independent, so batch and split invariance hold and each term passes fewer roundings than before (existing bounds still apply). Clef-Flash 249-token step 1.0 s (release); it was ~20 s.
    - HTTP error bodies carry the whole cause chain (`mist_error_chain_message::error_chain_message`), so a rejected request says why (e.g. "the worst case of the sequence needs 7 KV pages, above the 3 KV pages of one sequence").
    - Tests: Kai and Eos served on CUDA answer the support-ticket questions (returns / yes / Today; Kai matches the f64 reference: 0.962/0.914/0.642 vs 0.962/0.916/0.639); a tiny synthetic Clef served on CUDA scores choice options identically in either order; published codec reads (Kai bias, Eos none, Clef-Flash spans); span reads; `mist serve` of an unsupported model fails.
    - Clef-Flash (9B) verified by hand: served on CUDA it answers returns 0.986, receipt yes 0.965. Not in the suite: an 18 GB debug load plus the host f64 joint head (11.5 s release; 3.4 s with hardware FMA, same results) exceed the 20 s trial limit on this shared host.
  - **Done 2026-11-26 (`003eacb`): Kev served by `mist serve` on CUDA.**
    - Decoder layout: `ProjectionLayout.adaptation: ProjectionAdaptation::{LowRank(Box<LowRankAdaptation { down_tensor_name, up_tensor_name, rank, scale }>), Unadapted}`; `DecoderLayout::map_projections`. `LoraAdapterLayout::adapted_decoder_layout` (errors `TargetShapeMismatch`, `TargetWithoutProjection`) replaces the name-keyed `merge_into`; the reference applies the update per projection (`DenseMatrix::low_rank_updated`, same arithmetic, so every reference result is bit-identical).
    - CUDA: base weights stay BF16; `CudaProjectionWeights<PIECE_COUNT> { pieces, adaptation: CudaProjectionAdaptation::{LowRank(Box<CudaLowRankUpdate { down, up_pieces, rank, scale }>), Unadapted} }`, so a split tensor (DeltaNet q/k/v, gated query/gate) uploads its down factor once and computes its down projection once per step (`f32_weight_logit_rows` into the F32 workspace `low_rank_rows`), then the fused `low_rank_updated_linear_rows` adds `scale · t·Bᵀ` to the base dot product with one f32 FMA before the single BF16 rounding (kernel bound test: base 1,500 terms, update 16 terms, the FMA and the BF16 rounding). The gate of gated attention is now projected together with the query, which also removed a second computation of the attention shape.
    - `CudaModelWeights { architecture, decoder_layout, checkpoints: Vec<CudaWeightCheckpoint { tensor_schemas, shard_paths }> }` (`of_architecture`); the backend validates every checkpoint and rejects names repeated across them; `CheckpointTensorSchemas: Sync`.
    - Kev family: `KevModelVariant`, `KevDecisionCodec::read`, `KevBackboneLayout::of_variant`; `SupportedModel::Kev`; the generic `Decision` arm and `DecisionFamilyNotServable` are gone, with the obsolete process test.
    - Verified: Kev-0.8B served on CUDA answers returns / yes / Today (test, 8 s debug); against the merged-LoRA f64 reference: route 0.9815 vs 0.9816, receipt yes 0.8693 vs 0.8691, urgency Today 0.569 vs 0.574.
  - **Now:** goal 4, no data computed or inferred twice (audit of startup and runtime paths), then the Clef joint head performance, parallel pinned weight upload, and the blind naming review.
  - (Earlier next-step note:) `mist serve` composition with the CUDA backend; F32 embedding gather and logits for Kai/Eos; the midpoint-radius verification; performance work (M4 optimizations 1 and 3).
  - (Superseded design note:) the gated `mist_backend_cuda` (load: validate the checkpoint, upload each `WeightUpload` exactly, refusing weights not exact in BF16; step: rounds split at snapshot saves, metadata upload, the layer program, readouts by gathered rows and chunked F32 logits).
- **Remaining for the CUDA backend:** the backend composition (`Backend` over these kernels with per-layer weight and KV regions inside one arena, which needs sub-allocation views), its `BackendProfile`, end-to-end comparison with the reference backend on tiny synthetic checkpoints, then `mist serve`.
- **Next:** the Qwen3.5 forward kernels one by one (RMSNorm, linear projections, rotary embedding, attention, Gated DeltaNet), each verified against the f64 reference on tiny synthetic checkpoints with error bounds derived from the floating-point error analysis of its reduction order; then the CUDA `Backend` implementation, the CUDA `BackendProfile`, and `mist serve`.
- **Open issue found during M4 (needs the user's decision):** the real-checkpoint tests (Qwen3.5-0.8B, Kev-0.8B, Decision-2.0, Clef-Flash: more than 20 GB) read the local Hugging Face cache, and `make test` is what CI runs, so a GitHub runner without those files (and without the disk for them) would fail. Recommended: a `published_checkpoints` Heisenberg configuration and feature for those tests, run on hosts that hold the cache, with CI staying on synthetic checkpoints as the plan intends.
- **Next:**
  - a "no MTP" conditional-generation layout for Qwen3.5;
  - `mist_model_variant_clef_flash` (9B BF16 fits the RTX 5090), with real-file tests after `mist fetch`;
  - the OpenJev 27B and Clef 27B model crates after NVFP4 (M5);
  - then M4 CUDA.
- **After D6:**
  - Decision-2.0 Eos (Qwen3.5 backbone, bilinear head; download vllm-sr/Decision-2.0-Eos-0.8B); then the Qwen3 architecture, reference model and Kai-0.6B.
  - OpenJev (label logits, via `DecisionRowReadout::LastTokenLogits`) and Clef (joint head) on synthetic checkpoints.
  - Then M4 CUDA.
- **D6 design, decided** (implement in this order; every step gated by `make fmt clippy test heisenberg.check coverage`):
  1. **Submission errors.** `mist_engine_driver::EngineSubmissionError<TBackend> { EngineStopped(RecvError), Rejected(InferenceEngineError) }` is returned by `EngineClient::{submit, submit_decision_rows}`. The generation gateway maps these two variants only, dropping its impossible `EngineDriverError` arms. Update the driver tests.
  2. **Over-capacity rule.** `InferenceEngineError::rejects_over_capacity()` (queue over capacity in KV pages or state slots) is used by both gateways for 429.
  3. **Codec trait.** `mist_decision::DecisionCodec { type Error; render_decision_rows(&ModelTokenizer, &DecisionRequest) -> Result<DecisionRowsRequest>; question_scores(&DecisionRequest, &[DecisionRowReadoutVectors]) -> Result<Vec<QuestionScores>> }`; `KevDecisionCodec` implements it.
  4. **Gateway.** `mist_decision_gateway::DecisionGateway { engine_client, tokenizer, decision_codec }::decide(&DecisionRequest)`, with `DecisionGatewayError::{DecisionNotRenderable (400), SubmissionRejected (429 if over capacity, else 400), EngineStoppedBeforeSubmission (503), EngineStoppedDuringDecision (503), QuestionScoresNotComputable (500)}` plus `kind()`/`status_code()`.
  5. **Native `/v1/decide`** (deny_unknown_fields; explicit enums instead of optional fields): request `{ state, questions: [{ name, instructions, kind: { choice: { options: [{ key, description: "absent" | { text } }] } } | { score: { levels } } | { yes_or_no: { no_description, yes_description } } }] }`; response `{ question_scores: [{ question_name, option_scores: [{ score, probability }] }] }`.
  6. **Tests** through a tiny Kev engine driver (synthetic base, adapter and head; byte-level tokenizer); the server composes the decision router for a decision model.
- **Next, D6.** `ModelVariant` gains a list of pins (`checkpoint_pins`); a decision gateway; native `/v1/decide`; the server composes a decision model; `mist fetch kev-0.8b`.
- (D5 working notes follow.)
  - **`mist_decision`.** `DecisionRequest::validated_questions() -> ValidatedQuestions { first, later }`; `DecisionAnswer::from_scores`, a max-subtracted softmax that fails on a non-finite score; `DecisionQuestionKind::{Choice, Score, YesOrNo}`. 8 tests.
  - **`mist_decision_kev`:**
    - `KevPromptMarkers::from_tokenizer`;
    - `KevPrompt { markers, max_option_count }::decision_rows`;
    - `PointerHead::read(path, &PointerHeadLayout { archive_name, hidden_size, pointer_dimension: NonZeroU16, ignored_entry_keys })` and `option_scores`;
    - `KevAdapterLayout { rank, alpha, dtype }::lora_adapter(&Qwen3_5Architecture)`, with targets derived from the consumed schema;
    - `KevDecisionModel { prompt, pointer_head }::{decision_rows, answers}`;
    - `KevError`.
  - **Test plan** (test crate `mist_decision_kev_tests`; tiny byte-level tokenizer with explicit markers; head.pt fixtures from `PickleBytes`):
    - exact prompt rows;
    - too many options; invalid request; text not encodable in the state and in a question;
    - markers missing from the tiny tokenizer, and the real Kev tokenizer's ids;
    - every head.pt error, plus the real head's temperature 2.3510958125672174;
    - exact `option_scores`; a readout without a decision point;
    - answers: count mismatch, non-finite, happy path;
    - adapter targets on the tiny architecture, the overflow architecture, and the real adapter validating (372 tensors);
    - end to end on the reference engine: a question asked with others gets the same answer as alone.
  - **Then** `mist_model_variant_kev_0_8b`:
    - base pin `Qwen/Qwen3.5-0.8B-Base@dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`;
    - Kev pin `jaredpalmer/kev-0.8b@788ddbdd65715bb03a56788c822f6c632c9a551d` (Kev's own `tokenizer.json`, which differs from the base's);
    - head metadata keys to ignore: args, suite_sha256, init_source, temperature_fit, base, base_revision, lora, head_dim, option_isolation, special_embeddings, weights_dtype, holdout, lora_placement;
    - `max_option_count` 255 (kev/api.py);
    - max context 73,728, which is SERVE_MAX_STATE 65,536 plus 8,192 (kev/model.py).
- **D5 Kev crate plan:**
  - **Crate.** `mist_model_variant_kev_0_8b` pins `Qwen/Qwen3.5-0.8B-Base@dc7cdfe2` (`model.safetensors-00001-of-00001.safetensors`, `tokenizer.json`) and `jaredpalmer/kev-0.8b@788ddbdd` (`adapter_model.safetensors`, `head.pt`).
  - **Adapter.** Rank 16, alpha 32, F32. Targets are, per linear layer, `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` and `out_proj`; per full-attention layer, `q`, `k`, `v` and `o_proj`; per layer, `gate`, `up` and `down_proj`. Widths come from the architecture's consumed schema.
  - **Head.** `head.pt` via `TorchCheckpoint::read(path, "head")`. It consumes `head` (Built OrderedDict `q.weight` [256,1024], `q.bias` [256], `k.weight`, `k.bias`) and `temperature`, and explicitly ignores the other keys.
  - **Prompt** (token ids of `<|fim_prefix|>`, `<|fim_middle|>`, `<|box_start|>`, `<|box_end|>` and `<|fim_suffix|>` taken by exact vocabulary lookup):
    - prefix = [fim_prefix] + state;
    - row = [fim_middle] + instructions + per option [box_start] + text + [box_end], then [fim_suffix];
    - readout offsets = each box_end, then fim_suffix.
  - **Scores.** score_k = (K h_k + b_k)·(Q h_d + b_q)/16/T; probability = softmax.
  - **Options.** choice is `key` or `key: description`; noul is [`no`(: d), `yes`(: d)]; score is the level texts.
- **D6 plan:**
  - `mist_decision` protocol types (request with state and named questions; answers with per-option score and probability);
  - a decision gateway (tokenize strictly, build rows, submit, score, validate finite values and that probabilities sum to 1);
  - native `/v1/decide`;
  - the server composes a decision model.

#### Spec conformance (2026-11-25; ✔ implemented and tested, ◐ partial, ✘ not started)

**models**
| Statement | Status | Evidence |
|---|---|---|
| Closed catalogue, one crate per model | ✔ | `mist_supported_models`, `mist_model_variant_qwen3_5_0_8b` |
| Every dimension stated in code | ✔ | `Qwen3_5_0_8b::default` |
| Pins by repository, commit and file | ✔ | `HuggingFaceCheckpointPin` |
| Every tensor consumed or ignored, with dtype and shape | ✔ | consumed and ignored schemas; the published header test covers all 488 tensors |
| Qwen3.5 MoE and Qwen3 architectures | ✘ | |
| FP8 and NVFP4 | ✘ | |
| Fits one device | ✔ | `CapacityPlan::new` rejections |
| Text only | ✔ | ignored vision and MTP schema |

**capacity**
| Statement | Status | Evidence |
|---|---|---|
| Plan, budget rejection, worst-case admission, no preemption, bounded FIFO queue | ✔ | `mist_serving_capacity_plan`, `mist_admission_controller`, `mist_generation_engine` tests |
| Queue wording in the spec | — | the spec edit is pending with the user |
| Plan and occupancy exported | ✘ | needs the HTTP API |

**performance**
| Statement | Status | Evidence |
|---|---|---|
| All statements | ✘ | needs CUDA (M4–M6) |

**api**
| Statement | Status | Evidence |
|---|---|---|
| All statements | ✘ | |

**strictness**
| Statement | Status | Evidence |
|---|---|---|
| Typed errors, strict parsing of files and the CLI, no heuristics | ✔ | |
| HTTP inputs | ✘ | |

**grammar**
| Statement | Status | Evidence |
|---|---|---|
| All statements | ✘ | |

**determinism**
| Statement | Status | Evidence |
|---|---|---|
| Batch-invariant output | ✔ | on the reference backend: `generation_is_identical_alone_and_batched_with_another` |
| Seed required for non-greedy sampling | ✔ | `TopKTopPParameters.seed` |
| Non-finite values fail only their own request | ✔ | engine test |
| Same output across restarts | ✔ | by construction (Philox, no global state) |

**decision**
| Statement | Status | Evidence |
|---|---|---|
| All statements | ✘ | |

**scheduling**
| Statement | Status | Evidence |
|---|---|---|
| Budget fill, aligned prefill splits, arrival order | ✔ | `mist_step_scheduler` tests |
| Prefix sharing | ✘ | open questions to the user |

**stability**
| Statement | Status | Evidence |
|---|---|---|
| All statements | ✘ | needs CUDA and the server |

**chat**
| Statement | Status | Evidence |
|---|---|---|
| Native ChatML, verbatim text, added-token rejection, thinking on/off | ✔ | |
| Qwen3.8 reasoning effort, stream splitting, tools, stream finish reason | ✘ | the engine already reports `MaxGeneratedTokenCountReached` |

#### Scheduler and engine core (2026-11-25; names blind-reviewed, 117 tests, every check clean)
- **`BackendProfile.step_token_budget`** (`NonZeroU64`). Each backend states it; test fixtures use the smallest valid value, one KV page.
- **`mist_step_scheduler`:**
  - `StepScheduler::new(&BackendProfile)` rejects a budget below one KV page (`StepTokenBudgetBelowTokensPerKvPage`).
  - `token_counts_to_compute(sequences_in_arrival_order: &[SequenceTokenCounts { prompt, generated, cached }]) -> Vec<usize>`, aligned with its input.
  - Decode rows take the budget first, then prefill, each in arrival order.
  - A chunk ends at the last known token or at an absolute position that is a multiple of the KV page size.
- **`mist_generation_engine`:**
  - `GenerationEngine<TBackend>::{new(backend, &CapacityPlan), submit(GenerationRequest) -> GenerationId { arrival_index }, step() -> Vec<GenerationEvent>}`.
  - Events: `TokenGenerated`, `Finished { FinishReason::{StopTokenGenerated, MaxGeneratedTokenCountReached} }`, `SamplingFailed`. A non-finite logit fails only its own generation; `Err` from `step` is an engine-wide backend failure.
  - Private types: `PendingGeneration`, `AdmittedGeneration`, `GenerationStepPlan`, `AdvancedGeneration<TGeneration>`.
  - Tests on the reference backend:
    - output is identical alone and batched;
    - max-count and stop-token endings;
    - a queued generation starts once an admitted one ends;
    - non-finite logits are isolated, using the fixture `load_tiny_untied_synthetic_shard_with_non_finite_embedding_row`;
    - a backend failure fails the step;
    - empty, too-long and overflowing requests are rejected.
- **Still open:**
  - prefix sharing (radix tree plus page refcounts; admission counts shared full pages once);
  - decision requests and rows;
  - tool calls and grammars (llguidance, still to vet);
  - output validators;
  - HTTP surfaces;
  - M4–M10.

### Context

mist replaces both llama.cpp (the engine) and paddler (the serving layer). It lives in the empty repository `~/workspace/intentee/mist` and must be:

- **Built around specs, Heisenberg style.** Specs are rule documents in `.claude/rules/`, each with front matter and short normative statements. They are the source of truth for what the engine does. Nothing generates code from them and nothing links tests to them; tests are ordinary tests.
- **Pure Rust on the host.** CUDA C++ (later Metal Shading Language) only for kernels. No Python anywhere, including tooling.
- **Serving a closed set of models:** Qwen 3.5 and Qwen 3.8 (the 27B is the same architecture as Qwen3.5-27B), plus the decision families OpenJev, Kev, Clef and Decision-2.0 (vllm-decision2).
- **At least as fast as vLLM on an RTX 5090**, under concurrency, by default.
- **Deterministic in capacity and in outputs.** Capacity is computable ahead of time for AWS autoscaling, and results are bitwise batch-invariant.
- **Strict:** any ambiguity is a hard, typed error.
- **Heisenberg-clean continuously**, with 100% coverage.
- **Innovative, optimized and stable.**
- **Pluggable and transparent.** Every architecture, model, decision head and device is its own crate. Each crate is an object model of what it represents: types with methods behind traits, not constants modules and not data read from configuration files.
- **No configuration.** mist reads no config files at all: neither HF `config.json` nor a mist config file. The only user-end inputs are the model to serve and the listen address. Everything else (memory budget, limits, concurrency) is derived deterministically from the model and the detected device.

**Fixed decisions from this session:**
- **Backends** are cargo features: `cuda` (SM 12.0) first, then `metal`, then `cpu`.
- **Admission reserves the worst case.** No preemption ever.
- **API:** native plus OpenAI-compatible.
- **Scope:** text first, vision later.
- **27B models** run as NVFP4 written by our own Rust quantizer.
- **One engine node; no custom balancer.** Scaling uses standard AWS load balancing driven by `/capacity` and `/occupancy`.
- **Kev** is loaded through a strict Rust converter for its PyTorch-pickle head.
- **Test models** (my pick, the smallest that exist):
  - Qwen3.5-0.8B; Kev-0.8B plus Qwen3.5-0.8B-Base; Decision-2.0-Kai-0.6B (Qwen3 backbone) and Decision-2.0-Eos-0.8B (Qwen3.5 backbone).
  - OpenJev and Clef exist only at 27B, so tests use synthetic checkpoints for them; real-model validation runs on the benchmark host.
- **Specs v1** are written by me; you own them from then on.
- **Benchmark host:** 192.168.2.70, with the same paths and toolchain as this PC, and vLLM as the baseline.

### 0. Nothing carried over from paddler or llama.cpp

Every convention is derived from Heisenberg's rule catalogue (`heisenberg/.claude/rules/`, `heisenberg explain`), the specs, or measurement. Nothing is copied from paddler or llama-cpp-bindings.

| What paddler / llama.cpp did | What mist does |
|---|---|
| GGUF; Jinja chat templates; GBNF grammars | HF safetensors only; native typed ChatML rendering; llguidance grammars (Lark, JSON Schema, regex) |
| A C++ shim reaching into a moving upstream's internals | Kernels vendored as git submodules pinned to a commit, called through our own narrow C ABI. Upgrading one requires the whole test suite and the benchmarks to pass |
| Per-slot contexts; one unified preallocated KV cache; decision heads limited to one sequence per micro-batch | A paged KV memory with recurrent-state slots, prefix sharing, and decisions batched across requests |
| GGUF-metadata conventions for decision models | One crate per model, written from its own published files (weights, head safetensors, reference modeling code) |
| A libtest-mimic/inventory/proc-macro test harness | Plain `#[test]` functions named after the behaviour they verify, with fixture files |
| Test-category cargo features (`tests_that_use_llms`) | Tests separated by package and by Heisenberg configuration |
| Fault-injection features to reach error branches | Every CUDA status goes through one conversion function, covered by real failures (an oversized allocation, an invalid device) |
| Lint configuration copied between projects; Python venvs for linters | Only what Heisenberg requires plus restrictions we justify; no Python linters |
| A custom balancer | Standard AWS scaling on exported capacity |

### 1. Specs, Heisenberg style (`.claude/rules/`)

- **Format.** Specs follow the layout of Heisenberg's own rules:
  - one Markdown file per area, `.claude/rules/mist_<area>.md`;
  - front matter with `kind: spec`, plus `paths:` where a spec only concerns some crates;
  - a short list of normative statements, each as concise and to the point as possible;
  - a root `CLAUDE.md` saying the specs are the source of truth.
- **Content.** Product behaviour only. No meta-requirements (Heisenberg, coverage, language, process).
- **No machinery.** There is no spec parser, no code generator, no conformance crate, and no link from tests to specs. Tests are ordinary tests, named after the behaviour they verify. A spec changes only when you decide it should.
- **Areas, v1:**
  - models (the closed set of model crates, their pinned checkpoints and the tensors each consumes);
  - decision (OpenJev, Kev, Clef, Decision-2.0, each written from the model's own published files);
  - chat and tool calls, grammar, validity and strictness;
  - capacity, scheduling, determinism;
  - API, stability, performance (workloads and pass criteria against vLLM).
- **The current code changes as follows:**
  - delete `specs/`, `mist_spec`, `mist_conformance` and `mist_conformance_codegen`;
  - `mist_capacity` keeps its behaviour, verified by its own inline tests.
- **Test oracle.** `mist_reference` remains a test crate: a deterministic f64 reference implementation of the supported architectures. Golden logprobs and tokens for the synthetic and small real models are pinned fixture files, regenerated bit-identically by `make` targets.

### 2. Strictness and validity (each item is a spec statement)

- **Tool calls.**
  - The tools' JSON Schemas become an llguidance grammar that switches on lazily at `<tool_call>`, covering Qwen's `<function=…><parameter=…>` format.
  - Each call is parsed with a hand-written state machine and validated against its schema again. An invalid call is a typed error.
  - Duplicate tool names, or schemas that don't compile, are errors.
- **Structured output and decisions are re-validated before they leave the engine.**
  - Schema output is checked against its schema.
  - Every decision option has a finite score, the probabilities sum to 1 within the tolerance the spec sets, and the answer kind matches the question type.
- **Ambiguity is a typed error, never guessed.** Examples:
  - a label that is not exactly one token;
  - several temperatures with no rule for which applies;
  - a grammar and tools combined without a rule for how;
  - stop sequences that tokenize differently depending on context;
  - a pinned model that is absent from the local Hugging Face cache (the error names `mist fetch <model>`);
  - a missing seed on non-greedy sampling;
  - an unsupported OpenAI parameter.
- **Strict inputs.**
  - Every request is parsed with `deny_unknown_fields` and has no silent defaults.
  - A model's checkpoint is the exact set of files its model crate pins by repository and commit revision; hf-hub owns download, cache and integrity, and mist never re-verifies what it already verifies. No `config.json` is read; the model crate states every dimension in code.
  - Every tensor must be consumed or explicitly ignored by the model crate, with matching dtype and shape.
  - The Kev pickle reader accepts only the opcodes that rebuild tensors; any other opcode is an error.
- **Numerics.**
  - NaN or Inf in logits or decision rows is a typed error for that request only.
  - Kernels use no non-deterministic atomics.
  - Determinism is checked by running each case twice, alone, inside seeded mixed batches, and across a restart.
- **Native code.**
  - nvcc runs with warnings as errors.
  - cppcheck, built from a pinned source by a real Makefile target, runs over `cuda/`.
  - `sanitize.cuda` runs the GPU suite under compute-sanitizer memcheck, racecheck, initcheck and synccheck, and must report nothing.
  - **Open issue, to raise with you at M3:** clang 21 only partially supports CUDA ≤ 12.8, so clang-tidy cannot parse our CUDA 13.2 sources today.

### 3. Architecture (one concern and one error enum per crate, dependencies form a tree, `unsafe` only in the FFI crate)

**How plugging works.**
- Interface crates hold only traits and the value types those traits exchange.
- Every implementation lives in its own crate and depends on the interface it implements, never on a sibling implementation.
- **This applies to every feature, not only models.** Each feature is one interface crate plus one crate per implementation:
  - element formats; chat dialects; tool-call formats; constraint engines; samplers; output validators; decision heads; API surfaces; quantizers; devices; backends.
- **Catalogue crates are the only places that list implementations.** For example, `mist_models` lists models and `mist_devices` lists devices. Adding a feature means adding a crate and one catalogue entry.
- Values are properties of types, exposed through methods (`fn hidden_size(&self)`, `fn page_tokens(&self)`), never constants modules. A fixed quantity belongs to the type it describes.

**Interfaces:**
- `mist_tensor`: shapes and tensor descriptors.
- `mist_element_format`: the `ElementFormat` trait, with implementations `mist_element_bf16`, `mist_element_f32`, `mist_element_fp8_e4m3` and `mist_element_nvfp4`.
- `mist_architecture`: the `Architecture` trait. It covers the layer sequence and layer kinds, the tensors each layer consumes (names, shapes, element types), KV bytes per token, recurrent-state bytes per sequence, and the forward structure a backend executes.
- `mist_decision_head`: the `DecisionHead` trait. It covers which rows it reads, the tensors it consumes, how it scores and how it post-processes.
- `mist_model`: the `Model` trait. It covers the model's id, its pinned checkpoint (owner, name, commit revision, file paths), its architecture, its tokenizer and chat dialect, and what it does: generation, or decision through a head.
- `mist_device`: the `Device` trait. It covers identity (detected, never configured), the memory budget, and the backend that serves it.
- `mist_backend`: the `Backend` trait, with an associated error type, plus the step types: ragged layout, block tables, slot mapping, state slots, output rows, bitmasks.

**Architectures** (each implements `Architecture`):
- `mist_architecture_qwen3_5`: hybrid Gated DeltaNet plus gated attention, dense.
- `mist_architecture_qwen3_5_moe`.
- `mist_architecture_qwen3`: the backbone of Decision-2.0 Kai.

**Decision heads** (each implements `DecisionHead`):
- `mist_decision_head_label_logits` (OpenJev).
- `mist_decision_head_pointer` (Kev).
- `mist_decision_head_joint` (Clef).
- `mist_decision_head_bilinear` (Decision-2.0).

**Models** (each implements `Model`, with every dimension stated in code):
- **Generation:** `mist_model_qwen3_5_0_8b`, `_2b`, `_4b`, `_9b`, `_27b`, `mist_model_qwen3_5_35b_a3b`, `mist_model_qwen3_8_27b`.
- **Decision:** `mist_model_openjev`, `mist_model_kev_0_8b` (then 4b, 9b, 27b), `mist_model_clef`, `mist_model_decision2_kai_0_6b`, `mist_model_decision2_eos_0_8b` (then the larger Decision-2.0 sizes).
- **Order:** the test models first; the others follow, crate by crate.
- **`mist_models`:** the catalogue, a closed list of every model crate, resolved by model id.

**Devices:** the interface is `mist_device`; `mist_device_rtx_5090` is the first implementation, and `mist_devices` is the catalogue.

**Weights. Hugging Face is the only source for now, and downloading is decoupled from everything else.**
- There is no weight-source interface. `mist_huggingface_cache` is the single loader for serving and tests.
  - It resolves the pinned files from the shared Hugging Face cache through hf-hub with `local_files_only`, so it never touches the network.
  - A missing model is a typed error that names `mist fetch <model>`.
- `mist_huggingface_download` is the only crate that downloads.
  - It calls hf-hub to fetch the pinned files into the same shared cache.
  - Only the `mist fetch <model>` command links it. The engine, `serve`, `plan`, the tests and the benchmarks do not depend on it, so they cannot download.
- Any other Hugging Face tool that fills the shared cache works just as well.
- hf-hub owns the cache location (`HF_HUB_CACHE`, then `HF_HOME`, then the XDG default), the cache layout and integrity. mist adds no cache paths and no checksums of its own.
- The Makefile has no model or cache handling. Developers and hosts run `mist fetch` once, outside the test suite.
- `mist_weights` reads safetensors with positional reads (memmap2's `map` is an `unsafe fn`). Every tensor must be consumed or explicitly ignored by the model.
- The interface is `mist_checkpoint_converter`, implemented by `mist_kev_converter`: the strict pickle reader plus the LoRA merge.
- The interface is `mist_quantizer`, implemented by `mist_quantizer_nvfp4`.

**Text** (each line is an interface followed by its implementations):
- `mist_tokenizer`.
- `mist_chat_dialect`: `mist_chat_dialect_qwen3_5`, `mist_chat_dialect_qwen3_8`.
- `mist_tool_call_format`: `mist_tool_call_format_qwen_xml`.
- `mist_constraint`: `mist_constraint_llguidance`.
- `mist_output_validator`: `mist_output_validator_json_schema`, `mist_output_validator_decision_answer`.

**Serving:**
- `mist_capacity`: a plan derived from the model and the device, with no inputs from the user.
- `mist_kv_memory`: KV pages, state slots, reservations, and a prefix tree.
- `mist_scheduler`.
- `mist_sampler`: `mist_sampler_greedy`, `mist_sampler_top_k_top_p`.
- `mist_decision`: the decision protocol, meaning questions, options and answers.

**Execution:**
- `mist_backend_cuda` (the FFI crate) and its build library `mist_cuda_build`.
- Later, `mist_backend_metal` and `mist_backend_cpu`.
- `mist_backends` is the catalogue.

**Products:**
- `mist_engine`: publishable, the stable API.
- `mist_http_api` is the interface; `mist_http_native` and `mist_http_openai` implement it, both on axum.
- `mist_server`: composes the API surfaces.
- `mist`: the binary.
  - `mist serve <model> <listen-address>` is the whole user-end surface.
  - `mist plan <model>` prints the capacity plan for the detected device.
  - `quantize` and `convert` produce the pinned artifacts that model crates reference.
- `mist_bench`.

**Test crates:**
- `mist_reference`: the f64 oracle, implemented generically over `Architecture`.
- `mist_synthetic_models`: tiny seeded models implementing `Model`, for every architecture and head.

**Removed from the current code:**
- the `config.json`-based `mist_architecture` that was started;
- `mist_capacity`'s `constants.rs`. The page size becomes a method of the KV page layout, and capacity inputs come from `Model` and `Device` instead of a user-filled struct.

### 4. Performance and innovation (to reach vLLM, then pass it)

How vLLM v0.34.0 runs on SM120 (checked in its source):
- attention: FA2 or FlashInfer (native prefill plus XQA decode);
- block-FP8 GEMMs: CUTLASS;
- FP8 MoE: Triton;
- GDN prefill: FlashInfer;
- GDN decode: Triton.

These kernels must fit a 99 KB/block shared-memory budget and use mma.sync, since SM120 has no tcgen05. Every kernel below is batch-invariant by construction:
- a fixed tile per weight shape, never per M;
- no split-K;
- a fixed split-KV size;
- one fixed path per row type;
- prefill chunks aligned to absolute positions.

**Kernels** (vendored at pinned commits, all compiled by nvcc, no Python at build time):

| Area | Source |
|---|---|
| Attention (head dim 256 for Qwen3.5, 128 for Qwen3, 64-token pages) | FlashInfer C++ headers (Apache-2.0) |
| BF16, FP8 and NVFP4 GEMM; CUTLASS ≥ 4.6 sm120 grouped MoE GEMM | CUTLASS (BSD-3) |
| GDN | FlashInfer's CUDA C++ GDN kernels if they prove invariant to chunk alignment; otherwise our own chunked tensor-core kernel following Yang et al., ICLR 2025 |
| Everything else | Our own fused kernels |

**Optimizations, in order of expected impact on throughput under concurrency:**
1. **A host loop with no Python and no allocation.** Step N+1 is prepared while the GPU runs step N; this was vLLM V1's and SGLang's main source of gains for small models. Decode steps replay CUDA graphs for every batch bucket, including rows that carry a grammar mask.
2. **NVFP4 W4A4 on the 5090's FP4 tensor cores** (1,676 dense TFLOPS against 209.5 for BF16, per NVIDIA's RTX Blackwell whitepaper), for prefill and decode alike, plus an FP8 KV cache. Both are gated by quality cases in the spec. W4A16 stays out, because its gain disappears at large batch sizes (QServe; Marlin).
3. **Fused GDN decode,** one kernel per layer for all sequences, and **chunked GDN prefill** on tensor cores. Hybrid memory: 64-token pages plus fixed state slots (Qwen3.5-9B stores 32 KiB/token of KV, against 144 KiB/token for Qwen3-8B).
4. **Decision-specific innovations:**
   - The LM head computes only the label rows (OpenJev reads a handful of the 248,320 vocabulary entries).
   - Shared prefixes are deduplicated by the radix tree.
   - Suffixes used only for scoring release their pages as soon as the step ends.
   - Decision rows share the token budget with generation, so mixed workloads keep the GPU full.
5. **Speculative decoding with Qwen3.5's built-in MTP head** (`mtp_num_hidden_layers` = 1), only after tests prove bitwise equality with plain decoding: per-position Philox seeds and verification numerics identical to a single-token decode.
6. **After parity:** a persistent decode megakernel for small batches (Hazy 2025; MPK, OSDI'26), as a research milestone.

### 5. Stability

- **Predictable memory.** One device arena is allocated at startup and nothing is allocated while serving. The graph-pool budget is a per-architecture constant in the spec, checked at startup, so `mist plan` always equals `/capacity`.
- **Bounded overload.** A bounded FIFO queue, then a typed `CapacityExhausted` error. No preemption, no eviction thrash, and every admitted request finishes.
- **Isolation.** A failure in one request (NaN, a validation error) affects only that request.
- **Fail fast at startup.** The engine refuses to start on an unsupported GPU or driver, on any spec mismatch, or when its plan cannot fit a single maximum-size request. It shuts down gracefully, and `/health` reports readiness only after warmup and graph capture.
- **Pinned everything.** `Cargo.lock`, submodules, the Docker digest and HF commit revisions. A dependency or kernel upgrade has to pass the tests, `sanitize.cuda` and benchmarks.
- **API stability.** `openapi.json` is versioned in the spec, and any breaking change requires a new spec version.

### 6. Deterministic capacity

- **At startup:** usable memory = the device's memory budget − the model's exact weight bytes − workspace − the graph-pool budget. That gives pages and state slots, and from them the `CapacityPlan`. There are no user inputs: the maximum request length is the model's context length on that device, and the number of state slots follows a fixed policy of model × device.
- **At admission:** a request is admitted exactly when its worst-case pages (less the shared full pages) and one state slot are free.
- **Offline:** `mist plan <model>` prints the plan for the detected device, so autoscaling policies can be written ahead of time.

### 7. Benchmarks (objective; no wall-clock arrival schedules)

- **Workload:** `mist_bench` runs a closed loop at fixed concurrency levels, with seeded token-id prompts and fixed input and output lengths (`ignore_eos`, `min_tokens`). Both engines get identical weight files.
- **Measurement:** the window is a range of requests; results are mist/vLLM ratios on the same idle host in the same session, as the median of N runs with its spread, plus per-step GPU time from CUDA events.
- **Metrics:** throughput, per-request decode rate (P50 and P99), TTFT, and capacity-at-SLO. The SLO is a P99 decode rate of at least 0.5× the rate at concurrency 1; that 0.5 is a spec value you can change.
- **Server lifecycle** (vLLM container and `mist serve`) is handled by Makefile targets, not Rust.

### 8. Heisenberg: continuous

- **When it runs:** `make heisenberg.check` and `make clippy` after every new crate and every logical change; `make coverage` with `heisenberg coverage-check` after every step that adds production code. Findings are fixed immediately. The Makefile uses the locally installed `heisenberg` from PATH.
- **Configuration files, derived from the rules:**
  - `[workspace.lints]` denies the required groups (`warnings`, `clippy::{all,nursery,pedantic}`) and the panicking lints.
  - `clippy.toml` sets the three required settings.
  - `rustfmt.toml` contains only stable layout settings.
  - `rust-toolchain.toml` pins 1.100.0.
  - `.config/nextest.toml` uses slow-timeout 10 s × 2, with `test-threads = 1` because a single GPU arena takes the whole device.
- **Configurations:** `[workspace.metadata.heisenberg]` declares the host configuration and `x86_64-unknown-linux-gnu-cuda`, and `metal` later. Every configuration is analysed in full and gets its own coverage export.
- **Code rules:**
  - One public item per module; constants in `constants.rs`.
  - No tuples, comments, suppressions, `cfg` negation or doc tests.
  - The ProceduralFunction rule is met with constructors and methods.
- **Tests:**
  - Trials stay under the 20 s limit: the setup for a 0.8B model must be well under 10 s; models are downloaded ahead of time by a stamp target; 27B models and reference runs on real models never happen in tests.
  - GitHub runs only the host configuration (reference backend on synthetic checkpoints), with fmt, clippy, tests and the Heisenberg check as separate jobs. Actions are pinned by SHA.

### 9. Milestones (each one ends Heisenberg-clean, tests green, 100% coverage)

- **M0, foundations:**
  - The workspace and its configuration files, the Makefile and the workflows; vet axum and jsonschema.
  - On 192.168.2.70, the `/etc/nixos` edits are staged but not applied: `configuration.nix` moves to Rust 1.100.0, and `flake.lock` pins nixpkgs and rust-overlay to this PC's revisions. Backups are `*.bak-mist-unify`. You stopped the build, so it resumes only when you ask. Then `~/workspace/intentee/mist` is synced and the vLLM v0.34.0 digest is pinned.
- **M1, specs v1** as `.claude/rules/mist_*.md`, plus a root `CLAUDE.md`. Done; `mist_models.md` is updated to drop config files and add per-crate models.
- **M2, the pluggable core:**
  - interface crates (tensor, element format, architecture, decision head, model, device, backend);
  - `mist_architecture_qwen3_5` and `mist_model_qwen3_5_0_8b`, the first end-to-end model;
  - `mist_weights`, `mist_huggingface_cache` and `mist_huggingface_download`;
  - `mist_reference` and `mist_synthetic_models`;
  - capacity rewritten over `Model` and `Device`.
- **M3:** the remaining test models and heads (Kev with its converter, Decision-2.0 Kai and Eos), then the engine core on the reference backend: text feature crates, decision, validation, memory, scheduler, engine, the HTTP surfaces.
- **M4:** CUDA for dense Qwen3.5 and Qwen3 (optimizations 1 and 3); the `mist` binary and `mist_bench`.
- **M5:** MoE, the four decision heads, FP8 and NVFP4 (optimizations 2 and 4), and `mist quantize`.
- **M6:** parity, then going past it: benchmarks against vLLM, MTP speculation (optimization 5), and iterating until every ratio is at least 1.0.
- **M7** Metal. **M8** CPU. **M9** vision. **M10** megakernel research.

### 10. Risks raised, not worked around

- **Batch invariance costs speed.** Thinking Machines measured Qwen3-8B on vLLM at 26 s by default against 42 s with batch-invariant kernels ([He, 2025](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)). If any workload falls below vLLM, I bring it to you as a decision.
- **NVFP4 quality without published checkpoints.** It depends on our calibration, so the spec includes quality cases.
- **clang-tidy and CUDA 13.2.** clang-tidy cannot currently parse CUDA 13.2 (see section 2).

### Verification

- **Locally (RTX 5090):** `make fmt.check clippy test coverage heisenberg.check lint.cuda sanitize.cuda fixtures.check` all pass.
- **End to end:** `mist serve` on Qwen3.5-0.8B handles a streamed chat, a JSON Schema request whose output validates, a validated tool call, and `/v1/decide` on Kev-0.8B, Decision-2.0-Kai-0.6B and Eos-0.8B.
  - `/capacity` equals `mist plan`.
  - When the queue is full, requests get `CapacityExhausted`.
  - Running alone and inside a batch gives bit-identical results.
  - Every ambiguity case returns its typed error.
- **Performance:** on 192.168.2.70, `make bench.compare` passes every workload in `.claude/rules/mist_performance.md`.

### Progress log (implementation state)

- **Done, Heisenberg-clean, coverage-clean:**
  - **Workspace:** `Cargo.toml` (lints, a `default` configuration, `confined_packages`), `clippy.toml`, `rustfmt.toml`, `rust-toolchain.toml`, `.config/nextest.toml`.
  - **Makefile:** no platform, model or cache logic; Cargo home default for Heisenberg.
  - **CI:** separate fmt, clippy and test workflows, pinned by SHA.
  - **Specs and context:** specs in `.claude/rules/mist_*.md` (models and capacity were updated for the no-config design); `CLAUDE.md`.
  - **Interfaces and their first implementations:**
    - `mist_element_format`, implemented by `mist_element_bf16` and `mist_element_f32` (decode to f64; encode from f32 with round-to-nearest-even);
    - `mist_tensor` (`TensorSpec`, `TensorSet`);
    - `mist_architecture`, implemented by `mist_architecture_qwen3_5` (layout, full-attention and linear-attention components);
    - `mist_model` (`Checkpoint`: owner, name, revision and files with roles), implemented by `mist_model_qwen3_5_0_8b` (verified at 320 tensors and 1,504,791,232 bytes);
    - `mist_models` (the catalogue);
    - `mist_device`, implemented by `mist_device_rtx_5090` (a 28 GiB budget: the largest whole number of GiB that one allocation reached on both measured RTX 5090 hosts, 30.41 GB on a host driving a display and 32.69 GB headless, after the CUDA context was created; moved here from a doc comment, which the no-comments rule forbids).
  - **Capacity:** `mist_capacity` (`CapacityPlan::new(model, device, ExecutionFootprint)`).
  - **Hugging Face, on hf-hub's shared cache:** `mist_huggingface_files` (confined), `mist_huggingface_cache` (cache-only), `mist_huggingface_download`.
  - **Weights:** `mist_weights` (safetensors header validation against the architecture; positional reads of tensor bytes).
  - **Tokenizer:** `mist_tokenizer` (special tokens never parsed from text; ids outside the vocabulary rejected).
  - **Binary:** `mist fetch <model>`.
- **Learned patterns:**
  - Library errors that cannot occur in practice are mapped with tuple-variant constructors (`map_err(Error::Variant)`) and returned directly, never with closures or `?`, so they leave no uncoverable regions.
  - Real-model tests read Qwen3.5-0.8B from the shared HF cache (`HF_HOME=/home/mcharytoniuk/hf_home`), which `mist fetch qwen3.5-0.8b` fills once.
  - Clippy rejects `self` methods that ignore `self`, so fixed values live in fields or in associated functions.
- **Renames applied (all checks pass, 42 tests):**
  - Every crate and item now uses the final names below.
  - Two more adversarial reviews covered names introduced during implementation, and they added these renames:
    - `TensorByteLengthExceedsU64` (split out of the old `Option` in `TensorByteLengthMismatch`, with a test);
    - `TensorEntryInShard::validate_and_locate`;
    - `layer_norms_and_mlp_schema_entries`;
    - `shard_path` on every tensor error;
    - test names that state their trigger and outcome.
  - `mist_models.md` now pins by repository, commit and file path.
- **Done after the renames:**
  - Validation now rejects tensor data that runs past the end of its shard (`TensorDataBeyondShardEnd`, per the strictness spec).
  - `Qwen3_5Architecture.rms_norm_epsilon` and `Qwen3_5FullAttention.rotary_position_embedding` (`base`, `rotated_dimensions_per_head`) are set to the published 1e-6, 1e7 and 64.
  - New test crate `mist_synthetic_safetensors_shard` (`SplitMix64`, `SyntheticSafetensorsShard`).
- **No mocks and zero duplication, applied** (48 tests; `heisenberg.check` and `coverage-check` clean). A few points differ from the steps below:
  - The fixture is the library of `mist_model_architecture_qwen3_5_tests`. Heisenberg's `TestsOnlyPackageWithoutTestLibraries` rule requires that.
  - The safetensors test helpers (`WrittenShard`, `WrittenShardError`, `tiny_shard_contents*`, `published_weights_shard_paths`) live in `mist_safetensors_checkpoint_tests/src`. Heisenberg's `NonTestItemInTestTarget` rule requires that.
  - The byte-range reader is `FileByteRange::read_bytes_from`; the paths-by-role method is `local_paths_for_role`.
  - `SafetensorsShardContents::encode_header_and_data` is the single encoder, `generate_contents` produces seeded contents, and a header is a `Map`.
  - An independent duplication audit is running.

- **Duplication audit: A–M done** (48 tests; fmt, clippy, `heisenberg.check` and `coverage-check` clean). New test libraries:
  - `mist_model_variant_qwen3_5_0_8b_tests` (`qwen3_5_0_8b_pin_restricted_to_file`);
  - `mist_huggingface_cache_lookup_tests` (`cached_qwen3_5_0_8b_paths_for_role`);
  - safetensors test library helpers `validate_shards_against_tiny_qwen3_5_architecture` and `WrittenShard::{write, write_bytes, validate_against_tiny_qwen3_5_architecture}`;
  - in the architecture test library, `tiny_qwen3_5_architecture_whose_tensor_sizes_exceed_u64`.

  Other changes:
  - New `PinnedCheckpointFileReference` (Display `owner/repository@commit:path`), used by both hub client errors.
  - `TensorEntrySerializationFailed`.
  - `decode_fixed_width_elements` in `mist_dtype`.
  - `located_tensor_bytes_match_the_written_data` now compares exact bytes of a synthetic shard.
- **Done: the f64 oracle `mist_reference_model_qwen3_5`** (a test crate; 58 tests across the workspace; every check clean).
  - It loads weights by `Qwen3_5TensorName` / `Qwen3_5LayerTensor` (`layer_index`); the schema uses the same names, so each name exists once.
  - Unit tests check each operator against hand-computed values, and model tests check causality and token-id rejection.
  - Independent check, run outside the test suite from a scratch release binary: on the published 0.8B weights it greedily continues "The capital of France is" with " Paris.\nThe".
  - Added `Qwen3_5LinearAttention::checked_query_key_width`.
- **Done: the backend interface `mist_backend`.**
  - `Backend { type Error; profile(); run_step(&BackendStep) -> BackendStepOutput }`.
  - Step types:
    - `BackendStep { sequences: Vec<ScheduledSequence> }`;
    - `ScheduledSequence { state_slot, kv_page_table, first_new_token_position, new_token_ids, logits_request }`;
    - `LogitsRequest { NoLogits, LastNewToken, EveryNewToken }`;
    - `SequenceLogits { rows }` (f64, so f32 device output converts losslessly).
  - `BackendProfile` moved here (`state_slot_count` replaces `max_concurrent_sequences`), and capacity depends on it.
- **Done: the test crate `mist_backend_reference`.**
  - `ReferenceBackend` runs the oracle over each state slot's token history.
  - Position 0 resets a slot; a position that skips tokens is a typed error.
  - Tests cover prefill followed by decode against a single pass, every-new-token logits, slot reuse and skipped positions.
- **Other changes:**
  - `Qwen3_5ReferenceModel::load_tiny_synthetic_checkpoint` and `WrittenShard::write_tiny_qwen3_5_contents` are shared fixtures.
  - The current state is 62 tests, with fmt, clippy, `heisenberg.check` and `coverage-check` clean.
- **Review-driven renames, applied:**
  - "synthetic shard" is the single noun: `load_tiny_synthetic_shard`, `write_tiny_qwen3_5_synthetic_shard`, `TinySyntheticShardNotWritten`;
  - `_count` suffixes: `held_token_count`, `value_head_count`, `key_value_head_count`, `embedding_row_count`;
  - `query_or_key_width` and `checked_query_or_key_width`;
  - `DenseMatrix::multiply_vector` and `DepthwiseCausalConvolution::convolve_next_input`;
  - `ZeroKeyValueHeadCount` and `ZeroQueryKeyHeadCount`;
  - the clearer test names.
- **Done: `mist_sequence_memory_reservations`** (69 tests; every check clean; the crate is 100% covered).
  - `SequenceMemoryReservations::new(&CapacityPlan, &BackendProfile)`; `reserve(worst_case_sequence_tokens) -> SequenceReservation { state_slot, kv_pages }`, taking the lowest unreserved indices so allocation is deterministic; `release`; `unreserved_kv_page_count` and `unreserved_state_slot_count`.
  - Errors: `WorstCaseExceedsMaxKvPagesPerSequence` (permanent), `NotEnoughUnreservedKvPages` and `NoUnreservedStateSlot` (transient), `KvPageCountExceedsU32` and `StateSlotCountExceedsU32`.
- **Done: the admission controller** (77 tests; fmt, clippy, `heisenberg.check` and `coverage-check` clean).
  - **Ledger API.** It is now `kv_page_demand(tokens) -> Result<KvPageDemand, WorstCaseExceedsMaxKvPagesPerSequence>` plus `reserve(KvPageDemand) -> ReservationOutcome { Reserved, NotEnoughUnreservedKvPages, NoUnreservedStateSlot }`. "Doesn't fit yet" is an outcome, not an error.
  - **Crate `mist_admission_controller`.** `AdmissionController<TRequest>` holds a device ledger and a queue ledger.
    - `submit(request, worst_case_sequence_tokens) -> Submission::{Admitted(AdmittedRequest), Queued}`.
    - `finish_sequence(reservation) -> Vec<AdmittedRequest>`, admitting in FIFO order.
    - Errors: `QueueOverCapacityKvPages { required, queue_unreserved }`, `QueueOverCapacityStateSlots`, `RequestCanNeverStart`, `SequenceMemoryReservationsNotCreatable`.
  - **Fixtures.** `mist_serving_capacity_plan_tests` provides `tiny_capacity_plan` and `tiny_backend_profile`, shared by both crates' tests.
  - **Review-driven renames:**
    - fields `device_reservations` and `queue_reservations`;
    - `SubmissionOutcome`;
    - clearer test names, such as `queue_drains_completely_once_the_running_sequences_finish`.
  - **Spec.** The `mist_capacity.md` wording was approved in the plan, but the edit was blocked by permissions; you need to apply it.
- **Done: samplers** (88 tests; every check clean).
  - **`mist_philox`.** `Philox4x32_10::{new(key), block(counter)}`; it matches the Random123 known answers (`DEShawResearch/random123` `tests/kat_vectors`, lines 27–29).
  - **`mist_token_sampler`.** The `TokenSampler::sample(&FiniteLogits, sequence_position) -> u32` interface.
    - `FiniteLogits` is non-empty and finite by construction, so no sampler can fail.
    - `NonFiniteLogit { token_id }`, `EmptyLogits` and `VocabularyExceedsU32` are its errors.
    - `TokenLogit { token_id, logit }` and `highest()` are its accessors.
  - **`mist_token_sampler_greedy`.** `GreedySampler`: argmax, with ties going to the lowest id.
  - **`mist_token_sampler_top_k_top_p`.** `TopKTopPSampler::new(TopKTopPParameters { temperature, top_k, top_p, seed })`.
    - Order: temperature, then top-k, then top-p.
    - Draw: Philox with key `[seed low 32 bits, seed high 32 bits]` and counter `[sequence_position, 0, 0, 0]`, giving u ∈ [0, 1).
    - Errors: `TemperatureOutOfRange` and `TopPOutOfRange` (top-p must be in (0, 1]).
- **Questions for you: all answered on 2026-11-25** (see "Current task").
  - Marker text is rejected.
  - The token budget is a backend profile property.
  - Prefill splits on the KV page size.
  - The capacity wording is applied in step 1.
- **The original questions:**
  1. **Scheduler token budget.** Where does the per-step token budget come from? I'd make it a backend profile property that each backend states from its own limits.
  2. **Prefill chunk alignment.** The spec says "multiples of 64". Should it be literal, or tie to the backend's KV page size (64 on CUDA)?
  3. **Marker tokens in text.** `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>` and `</tool_response>` are non-special added tokens, so the tokenizer matches them inside user and tool text, as Hugging Face does. Strictness suggests rejecting content that contains them, or encoding them as plain text. Which?
  4. **`mist_capacity.md` wording** for the admission queue, which permissions blocked.
- **Admission queue bound: objective, no chosen number** (your instruction: no arbitrary slots).
  - **Rule.** The FIFO queue holds at most one device's worth of work, measured in the units admission already uses:
    - the sum of the waiting requests' worst-case KV pages stays within the plan's `kv_page_count`;
    - the number of waiting sequences stays within its `state_slot_count`.
  - **Why this bound and no other.** It is the largest queue in which every waiting request is guaranteed to start once the work ahead of it finishes (the sequences running when it arrived, plus the requests queued before it), without preemption: the whole queue fits the empty device at once. A larger queue loses the guarantee; a smaller one needs an invented number. The waiting time is bounded in tokens (the worst-case outputs ahead of the request), not in wall-clock time, so it stays deterministic.
  - **Mechanism.** Reuse the existing ledger rather than adding a counter. `AdmissionQueue` (name to blind-test) holds two `SequenceMemoryReservations` built from the same plan, one waiting and one running.
    - Arrival: reserve in the running ledger if the queue is empty and the request fits; otherwise reserve in the waiting ledger and push to the back.
    - The waiting ledger cannot reserve: reject as over capacity, with a typed error naming the resource (pages or slots).
    - A sequence finishes: release its running reservation, then move queued requests from the front for as long as they fit. Each move releases the request's waiting reservation and reserves it in the running ledger, in FIFO order.
    - A request whose worst case exceeds one sequence's maximum KV pages is rejected at once (`WorstCaseExceedsMaxKvPagesPerSequence`). It could never start.
  - **Exported.** `/capacity` reports the queue bound as the same plan (pages and slots); `/occupancy` reports both ledgers' unreserved counts.
  - **Spec change (yours to approve).** In `mist_capacity.md`, "Requests that do not fit wait in a bounded first-in-first-out queue; when it is full, a request is rejected as over capacity." becomes "Requests that do not fit wait in a first-in-first-out queue that holds at most one device's worth of worst-case reservations, in KV pages and state slots; a request that does not fit in it is rejected as over capacity."
  - **Tests** (real `CapacityPlan` and `BackendProfile` values, no mocks):
    - a request that fits starts at once;
    - one that doesn't fit waits;
    - finishing a sequence starts queued requests in FIFO order;
    - a full waiting ledger rejects with the resource named;
    - an impossible request is rejected at once;
    - once everything ahead of it finishes, every queued request has started (the guarantee).
  - **Verify.** `make fmt clippy test heisenberg.check coverage` are all clean.
- **Next (M3):** the remaining test models and heads (Kev with its converter, Decision-2.0 Kai and Eos), then the engine core on the reference backend: text feature crates, decision, validation, memory, scheduler, engine, HTTP surfaces. Blind-test every name first.
- **Duplication audit, verified (record of the fixes):**
  - **A. Hang (real bug):** `Qwen3_5LayerLayout.full_attention_interval` of 0 makes `layer_kinds()` loop forever. Make it `NonZeroUsize`.
  - **B. Tiny fixture copies the 0.8B values.** It duplicates the dtypes, eps, interval, rotary base and conv kernel. Make `Qwen3_5_0_8b.architecture` public, and derive the fixture from it with struct-update syntax, overriding only the sizes.
  - **C. Shard path text.** `SafetensorsCheckpointError` shard paths become `PathBuf`, shown with `.display()` in `#[error]`, so the text is never re-rendered.
  - **D. Byte range.** `LocatedTensor { schema_entry, shard_path, byte_range: FileByteRange }`.
  - **E. Length prefix.** Its width becomes `u64::from(u64::BITS / 8)`, and the prefix array type is inferred, so the literal 8 appears once.
  - **F. Header limit.** `HeaderTooLarge` carries `maximum_header_bytes`, and its message uses that field.
  - **G. Element widths.** Each width comes from the Rust element type (`u16`, `u32`), and one generic chunk decoder lives in `mist_dtype`.
  - **H. Layer count.** One private `checked_layer_count(kind)` on `Qwen3_5Architecture`, replacing the duplicated `u64` conversion.
  - **I. Entry format.** `SafetensorsTensorEntry` derives `Serialize`, and the synthetic writer serializes it instead of a hand-written `json!`.
  - **J. Hub client errors.** One struct identifying the pinned file (owner, repository, commit, path), shared by both variants. Name to blind-test.
  - **K. Shared test helpers.**
    - A one-file 0.8B pin helper in a test library.
    - A helper for the cached 0.8B paths of a role, used by tokenizer and safetensors tests.
    - A validated published checkpoint helper.
    - Validation of any shard paths against the tiny architecture.
    - An overflowing tiny architecture.
  - **L. Served model id.** The literal `qwen3.5-0.8b` in `mist`'s tests comes from `Qwen3_5_0_8b::default().served_model_id()`.
  - **M. Redundant test.** The variant crate's count-and-bytes test is weaker than `published_shard_headers_validate_against_the_architecture` together with the footprint test. Remove it, per the test-style rule.
  - **Kept, with reasons:**
    - Each crate's own "required tensor schema overflow" variant stays: Heisenberg forbids returning another crate's error.
    - Repeated expected values in assertions of different units stay; they are expectations, not behaviour.
    - The tests' 64-token page parameter stays until the backend provides the real profile.

  The planned steps, kept for reference:
  1. **Remove the `SyntheticVariant` mock from the capacity-plan tests.**
     - New production crate `mist_model_memory_footprint`: `ModelMemoryFootprint { weight_bytes, bytes_per_kv_page: NonZeroU64, bytes_per_state_slot }::new(&dyn ModelArchitecture, tokens_per_kv_page)`, with errors `ArithmeticOverflow` and `ZeroByteKvPage`, tested with real architectures.
     - `CapacityPlanError::ModelMemoryFootprint(#[source])` replaces `FootprintArithmeticOverflow` and `ZeroByteKvPage`, mapped with the tuple constructor.
     - Capacity tests use only the real Qwen3.5-0.8B and RTX 5090.
  2. **One tiny Qwen3.5 architecture** in a test-only fixture crate, replacing the four literals. Its name is being blind-tested; the candidate is `mist_model_architecture_qwen3_5_fixture::tiny_qwen3_5_architecture()`.
  3. **Move tests into test crates.**
     - The Qwen3.5 architecture tests move to `mist_model_architecture_qwen3_5_tests` (Heisenberg pattern: `tests/main.rs` with one module per test), because the fixture depends on that crate.
     - The file-based safetensors tests move to `mist_safetensors_checkpoint_tests`, which uses `tempfile` and the synthetic shard writer. Heisenberg `TestLibraryInProductionPackage` forbids external test libraries in production crates.
  4. **One safetensors file encoder.** The synthetic writer exposes `SafetensorsShardContents { header, data }` with an encoder, and tests mutate the header and write it.
  5. **Element count.** `TensorSchemaEntry::checked_element_count`, shared by the storage-byte calculation and the writer.
  6. **Byte-range reads.** One shared reader of `length` bytes at an `offset`, used by the shard header and by `LocatedTensor`.
  7. **HF pins.** Lookup and download tests derive the pin from `Qwen3_5_0_8b::default().checkpoint()`.
  8. **Files by role.** `LocalCheckpointFiles` gets a method returning the local paths of one role, used by the tokenizer and safetensors tests (and later by the engine).
- **Then:** the f64 oracle `mist_reference_model_qwen3_5`, partly written. Its names are reviewed: `Qwen3_5ReferenceModel`, `ZeroCenteredWeightRmsNorm`, `GatedRmsNorm`, `RotaryPositionEmbedding`, `DepthwiseCausalConvolution` (taps) plus `ConvolutionHistory`, `GatedDeltaRuleHeadState::step(…, decay_factor, beta)`, `GatedFullAttention`, `GatedDeltaNet`, `SwiGluMlp`, `DecoderLayer`, `TokenMixer`. Each layer processes the whole sequence, with its state local to the call.
- **After that:** the `mist_backend` interface, then M3. Blind-test every new name first.

### Crate naming (blind-tested before any rename)

**Process, always followed before a crate is named or renamed:**
1. Agents receive only the names and the project's domain (an LLM inference server). They state what each crate does and every way the name could mislead.
2. Their guesses are compared with each crate's actual responsibility.
3. Every mismatch or ambiguity leads to a new candidate, which is blind-tested again.
4. A name is adopted only when blind readers describe the responsibility correctly.

**Actual responsibilities (the ground truth):**

| Current crate | What it actually does |
|---|---|
| `mist` | The `mist` binary and its subcommands (now `fetch`) |
| `mist_architecture` | The trait an architecture implements: the tensors it consumes and ignores, KV bytes per token, recurrent-state bytes per sequence |
| `mist_architecture_qwen3_5` | Qwen3.5 (hybrid Gated DeltaNet plus gated attention) implementing that trait |
| `mist_capacity` | A pure computation: a deterministic memory plan (KV pages, state slots, maximum request pages) from model, device and execution footprint |
| `mist_device` / `mist_device_rtx_5090` | The device trait (memory budget) / the RTX 5090 |
| `mist_element_format` / `_bf16` / `_f32` | The numeric storage format trait (size, safetensors dtype, decode, encode) / BF16 / F32 |
| `mist_huggingface_cache` | Resolves pinned checkpoint files from the shared HF cache without network access |
| `mist_huggingface_download` | Downloads pinned checkpoint files into the shared HF cache |
| `mist_huggingface_files` | The confined hf-hub call shared by the two above |
| `mist_model` / `mist_model_qwen3_5_0_8b` / `mist_models` | The model trait plus checkpoint pins / one concrete model / the catalogue from model id to model |
| `mist_tensor` | Tensor descriptors (name, dimensions, format) and their storage sizes |
| `mist_tokenizer` | Text to and from token ids through a model's `tokenizer.json`, strictly |
| `mist_weights` | Reads safetensors shard headers, validates the stored tensors against an architecture, reads tensor bytes |
| `mist_reference` | The test-only f64 forward pass of Qwen3.5, used as the numerical oracle |

**What round 3 found, and how each problem is answered in round 4:**

| Problem the blind readers found | Round-4 answer |
|---|---|
| Showing `0_8b` and `0p8b` together made readers think there were two models | Test candidates in separate prompts. Keep `qwen3_5_0_8b`: transformers' module is `qwen3_5`, and torchtune names its builders `qwen2_5_0_5b` and `qwen2_5_1_5b_base` |
| "numeric format" read as display formatting; `Bf16` read as a scalar number type | `mist_dtype`, trait `Dtype`, and `Bf16Dtype` / `F32Dtype`. "dtype" is the term numpy, PyTorch and safetensors use |
| Unclear what `None` means (all, none, or unknown?) | Methods that return `None` on overflow get Rust's `checked_` prefix |
| The same idea under different names: `format`/`dtype`, `dimensions`/`shape`, `kv`/`key_value`, `max_`/`Maximum`, `Missing`/`Tensor*` word order | `dtype`, `shape` and `kv_cache` everywhere; error variants start with their subject (`TensorMissing`, `TensorDuplicated`, `TensorUnexpected`) |
| `Model`, `Device` and `Checkpoint` read as live, loaded objects | `ModelVariant`, `DeviceProfile` and `HuggingFaceCheckpoint` (a pin: owner, repository, commit, files) |
| Five names for one Hugging Face idea (access, files, snapshot, cache, download, fetch); `pinned` read as CUDA pinned memory | `HuggingFaceFileResolver` with `HuggingFaceNetworkMode { Offline, Online }` (HF's own "offline mode"); `HuggingFaceCacheLookup::local_checkpoint` returns a `LocalCheckpoint`; `HuggingFaceDownloader::download_into_cache` |
| `CheckpointWeights` read as weights loaded into memory; `LocatedTensor.bytes` read as the data; `StoredTensor` was vague | `SafetensorsCheckpoint`, `LocatedTensor.byte_length`, `TensorHeaderEntry`, `data_section_offset` |
| `heads` and `output_width` were ambiguous; `layers_of_kind` read as returning indices | `query_heads`; widths named after the heads they span (`checked_query_heads_width`, `checked_key_value_heads_width`); `checked_layer_count_of_kind` |
| `TensorFormats` mixed dtypes fixed by the checkpoint with dtypes the runtime chooses | Split into `Qwen3_5WeightDtypes { default, a_log, gated_norm }` and `Qwen3_5StateDtypes { kv_cache, recurrent_state }` |
| One `head_dimension` hides that HF states separate key and value head dimensions | `key_head_dimension` and `value_head_dimension`. The `mist_models` spec says every dimension is stated |
| `ExecutionFootprint` mixed memory sizes with settings; every one of its fields comes from the backend | `BackendProfile` |
| `ModelFootprintUnrepresentable` covered two causes, overflow and an empty KV page | Two variants: `ModelFootprintOverflow` and `EmptyKvPage` |
| `TokenNotInVocabulary` and `TokenOutOfVocabulary` are near-synonyms | `TokenStringNotInVocabulary` and `TokenIdNotInVocabulary` |
| The HF crates depended on the whole model interface just for the checkpoint pin | Move the pin out into `mist_huggingface_checkpoint` |

**Result of round 7:** blind readers describe every final crate and item correctly (confidence 3–5). The last word-order and suffix changes are ones the round-7 reader proposed after reading each item correctly:
- `checked_bytes_per_state_slot`, to match `bytes_per_kv_page`;
- `…ArithmeticOverflow`, to match `FootprintArithmeticOverflow`;
- `read_headers_and_validate`, because "read" was misread as loading all the weights;
- `Qwen3_5CheckpointWeightDtypes` and `Qwen3_5RuntimeCacheDtypes`;
- `ignores_checkpoint_tensor`.

**Final crate names** (rounds 4–7). Names in section 3 for crates that don't exist yet are placeholders; each one is blind-tested when its crate is created.

| Current | Final |
|---|---|
| `mist` | `mist` (the binary is called `mist`) |
| `mist_element_format` / `_bf16` / `_f32` | `mist_dtype` / `mist_dtype_bf16` / `mist_dtype_f32` |
| `mist_tensor` | `mist_tensor_schema` |
| `mist_architecture` / `mist_architecture_qwen3_5` | `mist_model_architecture` / `mist_model_architecture_qwen3_5` (`qwen3_5` is transformers' model type; MoE will be `_qwen3_5_moe`) |
| (part of `mist_model`) | `mist_huggingface_checkpoint_pin` |
| `mist_model` / `mist_model_qwen3_5_0_8b` | `mist_model_variant` / `mist_model_variant_qwen3_5_0_8b` |
| `mist_models` | `mist_supported_models` |
| `mist_huggingface_files` (confined) | `mist_huggingface_hub_client` (confined) |
| `mist_huggingface_cache` | `mist_huggingface_cache_lookup` |
| `mist_huggingface_download` | `mist_huggingface_download` |
| `mist_weights` | `mist_safetensors_checkpoint` |
| `mist_tokenizer` | `mist_tokenizer` |
| `mist_device` / `mist_device_rtx_5090` | `mist_device_profile` / `mist_device_profile_rtx_5090` |
| `mist_capacity` | `mist_serving_capacity_plan` |
| `mist_reference` | `mist_reference_forward_pass` |

**Final item names** (old → new; anything not listed keeps its name):
- **dtype:**
  - `ElementFormat` → `Dtype`;
  - `storage_bytes(elements)` → `checked_storage_bytes(element_count)`;
  - `decode` → `decode_to_f64`; `encode` → `encode_from_f32`;
  - `Bf16` → `Bf16Dtype`; `F32` → `F32Dtype`.
- **tensor schema:**
  - `TensorSpec { name, dimensions, format }` → `TensorSchemaEntry { name, shape, dtype }`;
  - `TensorSet { tensors }` → `TensorSchema { entries }`;
  - `storage_bytes` → `checked_storage_bytes`, and `checked_total_storage_bytes` on the schema.
- **architecture:**
  - `Architecture` → `ModelArchitecture`;
  - `consumed_tensors` → `checked_required_tensor_schema`;
  - `kv_bytes_per_token` → `checked_kv_cache_bytes_per_token`;
  - `ignores_tensor` → `ignores_checkpoint_tensor`;
  - `recurrent_state_bytes_per_sequence` → `checked_bytes_per_state_slot`.
- **Qwen3.5:**
  - `vocabulary_size` → `embedding_rows`;
  - `layout` → `layer_layout`;
  - `formats: Qwen3_5TensorFormats` → `checkpoint_weight_dtypes: Qwen3_5CheckpointWeightDtypes { linear_attention_a_log, linear_attention_gated_norm, all_other_weights }` plus `runtime_cache_dtypes: Qwen3_5RuntimeCacheDtypes { kv_cache, convolution_state, delta_rule_state }`;
  - `layers_of_kind` → `layer_count_of_kind` (returns `usize`);
  - `heads` → `query_heads`;
  - `query_and_gate_width` / `output_width` / `key_value_width` → `checked_query_and_gate_projection_width` / `checked_query_width` / `checked_key_or_value_width`;
  - `key_heads` → `query_key_heads`;
  - `head_dimension` (linear attention) → `query_key_head_dimension` plus `value_head_dimension`;
  - `convolution_kernel` → `convolution_kernel_size`;
  - `convolution_channels` / `value_width` → `checked_convolution_channels` / `checked_value_width`;
  - `state_elements` → `checked_convolution_state_elements_per_sequence_per_layer` plus `checked_delta_rule_state_elements_per_sequence_per_layer`.
- **checkpoint pin:**
  - `Checkpoint { owner, name, revision, files }` → `HuggingFaceCheckpointPin { owner, repository_name, commit_sha, files }`;
  - `CheckpointFile.path` → `path_in_repository`;
  - `CheckpointFileRole::Weights` → `WeightsShard`.
- **model variant:**
  - `Model` → `ModelVariant`;
  - `context_tokens` → `max_context_tokens`;
  - `id` → `served_model_id`.
- **supported models:**
  - `ModelCatalogue` → `SupportedModels`;
  - `model(id)` → `variant(served_model_id)`;
  - `ModelCatalogueError::UnknownModel { model, served }` → `SupportedModelsError::UnsupportedModel { requested_served_model_id, supported_served_model_ids }`.
- **device:** `Device` → `DeviceProfile` (`Rtx5090` and `memory_budget_bytes` stay).
- **capacity:**
  - `CapacityPlan { page_bytes, kv_pages, state_slots, max_request_pages }` → `{ bytes_per_kv_page, kv_page_count, state_slot_count, max_kv_pages_per_sequence }`;
  - `ExecutionFootprint { page_tokens, …, max_batch_sequences }` → `BackendProfile { tokens_per_kv_page, workspace_bytes, graph_pool_bytes, max_concurrent_sequences }`;
  - `CapacityError` → `CapacityPlanError` with these variants:
    - `FixedCostsExceedBudget` (unchanged);
    - `FootprintArithmeticOverflow`;
    - `ZeroByteKvPage`;
    - `MaxContextSequenceDoesNotFit`;
    - `StateSlotsExceedRemainingBudget`.
- **hub client:**
  - `HuggingFaceAccess { CacheOnly, Network }` → `HuggingFaceCacheMissPolicy { Fail, Download }` (hf-hub returns a cached commit-pinned file without a network call in both modes);
  - `HuggingFaceFiles::resolve` → `HuggingFaceHubClient::retrieve_checkpoint_files`, which returns `LocalCheckpointFiles { files: Vec<LocalCheckpointFile { checkpoint_file, local_path }> }`;
  - the new `HuggingFaceHubClientError` has `ClientInitializationFailed`, `FileNotCached` and `FileRetrievalFailed`, each carrying the owner, repository, commit and path in the repository.
- **cache lookup / download:**
  - `HuggingFaceCache::checkpoint` → `HuggingFaceCacheLookup::find_cached_checkpoint_files`;
  - `HuggingFaceDownload::fetch` → `HuggingFaceDownloader::download_into_cache`;
  - they return `HuggingFaceCacheLookupError::CheckpointLookupFailed` and `HuggingFaceDownloadError::CheckpointDownloadFailed`, each wrapping the `HuggingFaceHubClientError` that names the file.
- **safetensors:**
  - `SafetensorsShard { path, data_start, tensors }::open` → `SafetensorsShardHeader { shard_path, data_section_offset, tensor_entries }::read`;
  - `StoredTensor` → `SafetensorsTensorEntry`;
  - `CheckpointWeights::open` → `ValidatedSafetensorsCheckpoint::read_headers_and_validate`;
  - `LocatedTensor { spec, shard, file_offset, bytes }` → `{ schema_entry, shard_path, file_offset, byte_length }`;
  - `WeightsError` → `SafetensorsCheckpointError` with these variants:
    - `ArchitectureUnrepresentable` → `RequiredTensorSchemaArithmeticOverflow`;
    - `DuplicateTensor` → `TensorInMultipleShards`;
    - `MissingTensor` → `TensorMissing`;
    - `UnexpectedTensor` → `TensorNeitherRequiredNorIgnored`;
    - `TensorUnparsable` → `TensorEntryUnparsable`.
- **tokenizer:**
  - `decode(tokens)` → `decode(token_ids)`;
  - `TokenOutOfVocabulary` → `TokenIdNotInVocabulary`;
  - `TokenNotInVocabulary` → `TokenStringNotInVocabulary`.
- **binary:**
  - `Fetch { model }` → `Fetch { served_model_id }`;
  - `MistCommandError::{Fetch, Model}` → `{ Download, ModelLookup }`.

**How the renames are applied (after every name has passed a blind test):**
1. **Crates.**
   - Move each crate directory to its new name and update its `[package] name`.
   - Update the workspace `members`, the workspace path dependencies, every crate's `[dependencies]` and `[dev-dependencies]`, and `confined_packages`. The confined crate becomes the Hugging Face hub-client crate, and its users list names the new crates.
   - `mist_reference` (not in the workspace yet) is renamed the same way.
2. **Extract the checkpoint pin.**
   - Move `checkpoint.rs`, `checkpoint_file.rs` and `checkpoint_file_role.rs` out of `mist_model` into the new Hugging Face checkpoint-pin crate.
   - The model-variant interface depends on that crate. The Hugging Face crates depend on it alone, no longer on the model interface.
3. **Items.**
   - Rename every type, trait, method, field, parameter and variant to the final table below.
   - Rename each module file to the snake-cased item name (Heisenberg `ModuleNotNamedAfterItsItem`), and update the `use` paths.
   - Method order is re-sorted by the new names (Heisenberg `MethodOutOfOrder`).
4. **Structural changes the blind tests showed were needed (behaviour stays the same):**
   - Split the Qwen3.5 dtype struct into checkpoint weight dtypes and runtime state dtypes.
   - Split the one linear-attention head dimension into separate query/key and value head dimensions, set to Qwen3.5-0.8B's values (128 and 128).
   - Split the recurrent-state element count into delta-rule state and convolution state. Their sum stays 20,201,472 B per sequence, which the existing capacity test pins.
   - The layer count of a kind returns `usize` (no `Option`); the conversion to `u64` moves into the checked byte computations.
   - Split the capacity error "unrepresentable" into arithmetic overflow and a zero-byte KV page.
   - The Hugging Face hub client matches `HFError::LocalEntryNotFound` (hf-hub 1.0.0, `error.rs:175`) as a typed "file not cached" variant, separate from real failures. Both variants name the file's path in the repository.
   - The hub client pairs each pinned file with its local path, so it returns `LocalCheckpointFiles` and callers keep each file's role. This moves the pairing out of the cache-lookup crate, without duplicating it.
   - The cache-lookup and download crates keep one wrapper variant each: `CheckpointLookupFailed` and `CheckpointDownloadFailed`, each wrapping the client error as `#[source]`. Heisenberg's `ErrorIssuedOutsideItsCrate` forbids returning another crate's error.
   - The runtime state dtype is split into convolution state and delta-rule state. Both stay F32 for Qwen3.5-0.8B, so the byte counts don't change.
5. **Spec.** `mist_models.md` still says files are pinned "by repository, revision and sha256". It changes to "by repository, commit and file path; the Hugging Face client verifies them", which matches your decision not to double-check what hf-hub already verifies.
6. **Verify.** Run `make fmt`, `make clippy`, `make test`, `make heisenberg.check` and `make coverage` (the last includes `heisenberg coverage-check`). The behaviour tests must pass unchanged, apart from renamed identifiers:
   - the 0.8B checkpoint has 320 tensors and 1,504,791,232 B;
   - the capacity plan is 27,691 pages, 256 slots and 4,096 pages per sequence;
   - the tokenizer and safetensors cases pass;
   - `mist fetch` succeeds into the shared cache, and fails against an unreachable hub.

#### Status (2026-11-27, evening): closing backlog
- Pushed after local gates 39–42 (each EXIT 0, Heisenberg clean in all three runs):
  - goal 8: `CudaDevice` releases its primary context on drop (test `device_dropped_without_closing_releases_its_memory`); the harness runs `mist serve` under `setpriv --pdeathsig INT`, kills it on drop (tokio `kill_on_drop`) and interrupts it through rustix (no `kill` binary);
  - goal 9: served trials in-process (`ServedModel`), one `MistServeProcess` trial for SIGINT; mist_cuda_build no longer spawns nvcc from tests;
  - goal 10: the kernel build script compiles cubins only on Linux;
  - `StartedCudaModelServer::serve_until` (serve then close, one place); `EngineDriver::until_ready` joins an engine that stopped while warming up and returns its failure (`EngineStoppedWhileWarmingUp`);
  - H1 (`PlannedCudaBackend::with_most_fitting_batch_rows`: Clef-Flash 248 batch rows, Kai and Qwen 256), H2 memory check (`DeviceMemoryBelowBudget`; a compute-capability mismatch fails typed at cubin load), H3 (`CudaToolkit::Cuda13_2`, `pinned_cuda_toolkit.cuh` static_assert, `CudaKernels::cuda_version` from OUT_DIR), H7 (declared vocabulary), H8 (`ToolParameterType`), H9 (draft 2020-12 only);
  - D3 (KV write slot on device via `mist::key_value_slot`), D5 (returned width from the program), D6 (`AttentionWidths`, `DeltaNetWidths` in the layout);
  - blind naming rounds 24 and 25 applied.
- Gate 43 running: D4 (`CudaKvPageFragments` resolved once at load).
- Judged: D8 (each conversion turns a new per-step value); D5's plane lookup happens once, at launch-list build.
- Remaining: D7 (fixed launch parameters rebuilt per round; to be removed by CUDA-graph replay, plan optimization 1); macOS build untested on this Linux host.

#### Project-wide blind naming pass (2026-11-27, night)
- Every public item and enum variant of all 115 crates (about 2,750 names) was extracted mechanically and grouped by crate; four blind reviewers read only those lists. Each finding was checked against the code.
- Applied (`3cfcad1`): KV cell for a token's place in the KV cache (KvCells, WriteKvCells, write_kv_cells, mist::kv_cell, CapacityPlanKvCellsExceedU32; "slot" stays only for recurrent state slots; flagged independently three times); decoder stack (DecoderStackLayout, HybridStackLayout, CudaDecoderStackRegions, CudaHybridStackRegions; flagged twice); CudaKernels::cuda_toolkit_version; TokenizerJsonAddedTokens, TokenizerJsonModelVocabulary, TokenizerJsonModel and the model-vocabulary errors; SequenceMemoryReservationOutcome; SnapshotSaveAtOffset; KernelAbsentFromLoadedKernels; SupportedDevices::device_profile; tiny_status_and_generation_router; KevPointerHead* test fixtures.
- Kept after checking the code: TokenBytes::Control and DecodedToken::Control (the wire API exposes `control_token_in_completion`; renaming is a breaking change); `TCompilerError`/`TConstraintError` (generic parameters the listing captured, not variants); readout program "step" and CUDA "round" (reviewed in rounds 12–20); Gated/DeltaNet/LinearAttention (HF's `linear_attention` layer type); logit readout switches; `decode_output`; state pages (the backend interface term); FixtureTrial; open_only_visible; device memory copy errors; DecisionQuestionKind::Score and "state" (spec terms); ChoiceOption and NativeChoiceOption (choice questions only); tiny_decision2_prompt_encoder (returns Decision2PromptEncoder); NativeOutputConstraint (includes Unconstrained); ReferenceReadoutProgram::read (reader convention); TensorSchema family; DecodePassTokens; EngineDriver; FinishReason (the wire type beside GenerationEnding's event payload); ToolCallStream (round 3); ResidentSequence; BackendProfile/DeviceProfile; LogitRows/LinearRows (rounds 10, 17); ClefOptionPayload yes/no (round 9); RequestOrderedLogit (round 7); OpenJev chunks (the authors' term); DeltaNetLayout (A4); byte-level fixtures (round 3); GrammarCompilerNotCreatable (the TokenConstraintCompiler trait).
- D7 done (`19d26d7`): FixedLaunchShape stored per launch at push; each round derives only the grid columns; projection and convolution grid checks read the stored shape; the KV write launches one block per key-value head.

#### M4 performance: row-tiled projections (2026-11-27, evening)
- **Profile first (CUPTI activity injection, scratch tool, Qwen3.5-0.8B, 32 concurrent requests of 128 prompt + 128 generated tokens):**
  - before: kernel time 13.45 s over a 26.6 s span; projections 59% (`linear_rows`), attention 15% (f64), delta rule 12%, LM head 11%;
  - the GPU idles about half of every step: the host logit path (download and f64 conversion of 248,320 logits per row, sampling) is the other half.
- **Kernel design, bit-identical by construction:** each output keeps the existing order (lane l sums k ≡ l mod 32 with `__fmaf_rn` in increasing k, then the same xor butterfly), so any tiling gives the same bits; all 400 measured configurations per shape compared bit for bit with the old kernel.
- **Constants, measured (scratch sweep over the Qwen3.5-0.8B shapes 1024→3584, 3584→1024, 1024→6144, 2048→1024, 1024→512 and 1024→248,320, weights cycled through 32 copies so L2 cannot hold them):**
  - tile of 8 rows × 32 columns, 4 warps of 8 columns each (`PROJECTION_TILE_*` in the kernel build script, passed to nvcc as macros and to Rust as `OUT_DIR/projection_tile.rs`): mean 3.1× faster than one row per block over the measured shapes and row counts; 16-row tiles win only from 512 rows;
  - the one-row-per-block kernel stays faster up to one tile of rows (M ≤ 8), so a round with more rows than one tile uses the row-tile kernel; the switch point is the tile height itself;
  - 256-column chunks staged with 16-byte vector loads (`uint4`); scalar staging measured 2–5× slower, so the row-tile kernel runs only when every input and weight row is whole 16-byte vectors at a 16-byte-aligned address (`ProjectionTile::admits_vector_loads`, decided once when the launch is validated: `RowTiling::{Available, Unavailable}`); otherwise the one-row-per-block kernel runs, with identical results;
  - two CUDA entry points per projection, because `__launch_bounds__` binds the whole kernel: 1,024 threads allow 64 registers, the tile needs 128 (210 with the low-rank update); no spills.
- **After:** projection kernel time at 32 concurrent requests 7.95 s → 1.24 s, LM head 1.42 s → 0.18 s, total kernel time 13.45 s → 5.67 s per two rounds. Wall-clock throughput not comparable: another session's Heisenberg test suite held the CPU at load 57.
- **Next (by the profile):** the host logit path (GPU idles ~70% now), then f64 attention (36% of kernel time), then the f64 delta rule (29%).
- **Round-26 blind naming review, verified and applied:** `ProjectionKernel.rows_kernel` (a bare `kernel` read as the one to launch and would silently never tile), `RowTiling::{Available, Unavailable}` (eligibility, not the per-round choice), `admits_vector_loads` and `vector_load_bytes` ("vector" read as an activation row), `projection_tile_chunk_input_columns` (columns elsewhere in the header are output columns), `each_row_alone` ("rows alone" read as "without the bias/update"), `CaseElementResidueExceedsU16`. Kept: `linear_dot_row_tiles.cuh` (mirrors `linear_dot.cuh`, which every projection kernel includes), `stage_projection_chunk` (it stages both input and weight chunks), `PlannedKernelLaunch`, the `*RowTiles` kernels.

#### M4 performance: greedy tokens chosen on the device (design, 2026-11-27, evening)
- **Why (measured with a release scratch binary over the real path):**
  - one step of 32 greedy rows costs the host about 41 ms: 25 ms decoding 32 × 248,320 F32 logits to f64, 16.6 ms building `FiniteLogits`, the vocabulary filter and the greedy scan;
  - plus the 32 MB download, while the GPU's own work for that step is about 20 ms.
- **Semantics kept exactly:**
  - a greedy row fails on the lowest token id whose logit is not finite, over the whole row (`FiniteLogits::new`);
  - otherwise it takes the highest vocabulary logit, with ties going to the lowest id (`retaining(vocabulary)`, then `highest`).
- **Backend interface (`mist_backend`):**
  - `SequenceReadout::LastNewTokenHighestVocabularyLogit`;
  - each sequence's output is `SequenceReadoutOutput::{Vectors { vectors }, HighestVocabularyLogit(HighestVocabularyLogit::{Finite { token_id, logit }, NonFinite { token_id }, NoVocabularyToken})}`;
  - the engine's existing one-shot shape check compares requested and returned shapes, replacing the vector-count comparison;
  - `Backend::vocabulary_token_ids()`: the backend owns the vocabulary, which is given at load and uploaded once as a bitmask; the engine reads it from the backend, so the set has one holder.
- **Engine:**
  - `TokenSampler::logit_readout() -> SamplerLogitReadout::{HighestLogit, EveryLogit}`;
  - a generation reads the highest vocabulary logit only when its sampler needs only that, log probabilities are omitted and output is unconstrained; this is fixed at admission;
  - both output kinds convert totally into the sampling input (a highest logit becomes a one-entry `FiniteLogits`), so no match arm is unreachable.
- **Reference backend:** computes it through `FiniteLogits` itself (one semantics in Rust).
- **CUDA:**
  - kernel `highest_vocabulary_logit_rows`: one block per logit row; an exact max with lowest-id ties, and the lowest non-finite id; batch-invariant, because a max involves no rounding;
  - each greedy row downloads 16 bytes instead of 993,280.
- **Implemented (2026-11-27, evening; departures from the design above):**
  - `mist_token_sampler::HighestLogit::{Finite(TokenLogit), NonFinite { lowest_non_finite_token_id }}`.
    - `of_logits(logits, is_allowed)` is the one Rust statement of the semantics; the reference backend uses it.
    - `into_finite_logits()` is used by the engine. Heisenberg forbids the engine constructing the sampler crate's error, so the conversion lives in the sampler crate.
  - `SequenceReadoutOutput { vectors, highest_vocabulary_logits }`: one struct, not an enum, so no consumer has an unreachable arm.
  - New crates:
    - `mist_allowed_token_id_set`, split out of the grammar interface so the backend interface needs no serde_json;
    - `mist_highest_vocabulary_logit_row`, the kernel's per-row wire format, shared by layout sizing, kernel validation and backend decoding.
  - `TokenSampler::logit_readout() -> SamplerLogitReadout::{EveryLogit, HighestAllowedLogit}`.
  - CUDA:
    - `highest_vocabulary_logit_rows` kernel;
    - `ChunkedLogitProjection::find_highest_vocabulary_logits`;
    - `CudaLogitRegions::LaidOut.{vocabulary_token_bits, highest_logits}`, with the bitmask uploaded at load.
    - A round orders full-logit rows before greedy rows, so each chunk downloads a contiguous prefix and searches its suffix on the device.
  - A greedy row with no logits in the vocabulary fails the step (`RowHoldingNoVocabularyLogit`), because prompt validation makes that unreachable through the engine.
  - Measured (release, 128 + 128 greedy tokens, CPU load about 15 from another session): 117 / 1,471 / 1,611 tok/s at concurrency 1 / 32 / 64, up from 75–107 / 314–392 / 320.
  - Round-27 blind naming review, verified and applied:
    - "highest logit" wording instead of "rank" (rank reads as top-k);
    - `lowest_non_finite_token_id`;
    - `NoVocabularyLogit` and `RowHoldingNoVocabularyLogit`;
    - `logit_row_width`;
    - `tiny_cuda_backend_with_empty_vocabulary`;
    - `HighestAllowedLogit`, since the sampler knows no vocabulary; the review proposed `HighestVocabularyLogit`;
    - `sampling_readout`.
  - Kept: `linear_dot_row_tiles.cuh`-style names, and `vocabulary_token_ids`, which is existing and includes added tokens (H7).
- **User request (2026-11-27, evening):** a CUDA linter. The user chose clang-tidy 22.1.8, pinned, with `--no-cuda-version-check`. clang 21 cannot parse the CUDA 13.2 headers; LLVM release/22.x carries the 13.2 fix.
  - Check set: strict and CUDA-aware. Enabled families: bugprone, clang-analyzer, concurrency, performance, portability, misc, modernize, readability, cppcoreguidelines, hicpp.
  - Excluded, because device code needs them: pro-bounds-pointer-arithmetic, pro-bounds-constant-array-index, the avoid-c-arrays variants, and use-trailing-return-type.
  - Every other finding is fixed in code, with warnings as errors.
- **CUDA linter, done (2026-11-27, evening):** `make lint.cuda` runs clang-tidy 22.1.8 over every kernel and reports 0 findings.
  - **Compile database.** The kernel build script writes the clang compile database, using the same `NvccCubinCompilation` description nvcc compiles: same macros, architecture, `c++17` and pre-included header.
    - `CudaKernel::clang_compilation_database()` exposes it, and the test-crate binary `cuda_kernel_compilation_database` prints it to `target/cuda_lint/compile_commands.json`.
    - A test checks that it lists every kernel source once.
  - **Toolchain pins.** `pinned_toolchain.cuh` is pre-included by both compilers.
    - It asserts `CUDART_VERSION == MIST_CUDART_VERSION`, computed by `CudaToolkit::cudart_version()`.
    - Under clang it also asserts version 22.1.8 (`ClangVersion::Clang22_1_8`).
  - **Config.** `mist_cuda_kernels/kernels/.clang-tidy` sets the strict CUDA-aware set, `.cuh`/`.cu` as header and implementation extensions, and warnings as errors.
  - **Findings fixed in code:**
    - include guards, `<cmath>` and `<limits>`, parentheses and `auto`;
    - signed shuffle lane masks, block-sum scratch passed by reference (`BlockSumScratch`);
    - aligned `memcpy` staging (SASS still `LDG.E.128`/`STS.128`);
    - a smaller staging chunk for the rank-sized low-rank update instead of a union;
    - the projection chunk split out of the tile;
    - single-field role types for every swappable kernel parameter (`kernel_arguments.cuh`). The kernel ABI is unchanged, so the Rust launch code is too.
  - **Verification.** Results are identical (667 CUDA tests), and throughput is unchanged (113–115 / 1,480–1,485 / 1,581–1,613 tok/s).
  - **Round-28 blind review, verified and applied:** `ConvolutionKernelSize`, `MacroDefinition`, `pinned_toolchain.cuh`, `LowRankUpdateRank`, `pre_include_header_path`, `BlockSumScratch`, `first_butterfly_lane_mask`, `clang_compilation_database`, `token_ids_per_bitmask_word`. `Scale` became `AttentionScale`, `NormalizedRowScale` and `LowRankUpdateScale`, one per kernel meaning.
    - Kept, mirroring the reviewed Rust arguments: `QueryKeyHeadCount`, `SequenceTokenStarts`, `EmbeddingRowCount`, `KeyDimension`.
  - **Not done:** a CI job. It needs clang-tidy 22.1.8 pinned by exact package version or checksum on the Ubuntu runner, and CI jobs currently fail account-wide before running, so it cannot be verified.

#### M4 performance: f32 attention and delta rule (2026-11-27, night)
- **Profile after greedy-on-device** (CUPTI, Qwen3.5-0.8B, 32 concurrent requests of 128 + 128 greedy tokens):
  - f64 `attend_heads` took 1,226 µs per launch (35% of kernel time);
  - f64 `gated_delta_rule_heads` took 342 µs (30%);
  - throughput was 117 / 1,465 tok/s at concurrency 1 / 32.
- **Error definition (verified in the CUDA Programming Guide 5.6.7):** "maximum observed absolute value of the difference in ULPs between the value returned by the function and a correctly rounded result". `expf` is 2 ULP; double `exp` and `log1p` are 1 ULP; double `sin` and `cos` are 2 ULP. NVIDIA states these bounds are "not guaranteed" (from extensive testing).
  - A k-ULP function is therefore within (2k+1)u + O(u²) relative error, i.e. a θ of 2k+1 roundings: `expf` 5, double `exp` 3, `sin`/`cos` 5.
  - **Fixed (`f44a1a8`):** the SwiGLU, sigmoid-gate and gated-RMSNorm bounds had counted `expf` as 2, and rotation had counted its trig error as 2. Corrected to 10, 9, n + 16 and 7.
- **Attention (`2f7c897`), f32 and deterministic:**
  - one block per token × query head, D threads;
  - tiles of D keys: one warp per key computes the score with lane-strided `fma` and the fixed butterfly;
  - block maximum, then `expf` weights in shared memory;
  - online softmax across tiles (one correction per tile, applied to the numerator and denominator alike);
  - one thread per output column accumulates P·V.
  - KV arrays are only element-aligned (`placed_array`), so loads are coalesced scalars.
  - **Bound:** n = a + 2b, where weights = (D/32 + 7)·A + 1 + T·(R + 5), a = weights + K + T and b = weights + 10 + T. Here A is the maximum |score| and R the score range bound.
  - **Test:** adds a 251-key token over four tiles.
  - **Result:** 1,226 → 38 µs per launch.
- **Delta rule (`2c153b9`), f32 with the state in registers:**
  - each column is split into ⌈dk/16⌉ parts of 16 rows on adjacent lanes, summed by a fixed butterfly;
  - the state is loaded and stored once per launch;
  - gates are computed in f64 in parallel per chunk of tokens, then rounded to f32;
  - rows past dk are zero padding (guards cost 45%).
  - **Why 16 rows:** it is the fewest rows per part that fit Qwen3.5's 128×128 heads in a 1,024-thread block, and it measured 58–65 µs against 120 µs for 32 rows.
  - **Bound:** per step, γ32(dk + 5) + γ64(2dk + 16); output γ32(dk). The reference test uses a 128-wide key head (8 parts).
  - **Result:** 342 → 65 µs per launch.
- **Throughput:** 286 / 3,300 / 4,114 tok/s at concurrency 1 / 32 / 64 (from 117 / 1,465 / ~1,600).
- **Next by profile:** `linear_row_tiles` (50%), `causal_convolve_channels` (16%, f64), then the LM head.
- **Same night, continued (measured on the RTX 5090, Qwen3.5-0.8B, 128 + 128 greedy tokens):**
  - `58f61d0` convolution in f32 (fmaf taps, shared f32 sigmoid; bound K + 10): 28 → 5.3 µs.
  - `491b1c4` cp.async double-buffered projection staging. Two 128-column chunks fit every row-tile kernel in 48 KB of static shared memory. Two 256-column chunks measured the same, four 64-column chunks were slower, and three 128-column chunks gained 2% (not kept). Projections 20.5 → 15.9 µs.
  - `7d9214d` reduce-scatter butterfly: bit-identical, 62 shuffles per tile instead of 320. Projections 13.3 µs, LM head 529 µs.
  - `6647a8f` four-column lane groups (one vector shared load per staged row). Projections 11.75 µs, LM head 461 µs.
  - `2edfc1f` attention cells looked up per lane and broadcast by shuffle; the highest-logit scan made branch-free. Attention at one request 32.5 → 28.7 µs; highest logit 153 → 87 µs. One block per row remains the limit there: a split across blocks needs a workspace and a combining pass, about 3% of a step.
  - `1dd52ce` the one-row kernel runs 8 columns per block. Two columns cannot launch the LM head (grid y); 4 and 8 measured equal. Row tiles take over from 5 rows; 1–4 rows are faster on the one-row kernel, 5–8 on tiles. Tile shapes 16×16 and 16×32 measured worse at 12–16 requests.
  - Nsight Compute 2026.4 from nixpkgs aborts at start (protobuf descriptor check), so profiling uses CUPTI timings.
  - **Throughput now** 391 / 740 / 1,291 / 2,256 / 3,776 / 5,625 / 6,617 tok/s at 1 / 2 / 4 / 8 / 16 / 32 / 64 requests.
  - **Decode floors at 32 requests:**
    - weights about 1 GB per step (0.55 ms), measured about 2 ms;
    - delta-rule f32 state about 1.15 GB per step (0.64 ms), measured about 1.2 ms;
    - the GPU is about 93% busy within a round.
  - `7766f44` delta rule in blocks of 32 state columns: 66 → 53 µs per launch. 16 and 64 columns measured worse; one 1,024-thread head block ran one block per SM.
  - `de2bbb1` L2 normalization in f32 (n + 7 roundings): 5.3 → 1.5 µs.
  - `b7ba0ec` goal 4 (my regression in `7766f44`, where each column block recomputed its head's gates): the gates kernel computes each (token, head) gate once into the step workspace. It uses one-warp blocks, so the f64 work spreads over SMs (4.0 µs; 1,024-thread blocks put a decode step on one SM, 12.6 µs). The layout is `DeltaRuleTokenGate` in the new `mist_delta_rule_token_gate` crate. About 1% slower than the duplicated version.
  - **Round-29 blind naming review, verified and applied:**
    - `ProjectionLanePartialSums` / `ProjectionLaneReducedSums`
    - `projection_lane_input_columns`, `load_lane_input_columns`, `chunk_buffers`
    - `Sum`, `QueryHeadElements`, `StagedTokenKeysAndQueries`
    - `column_sum`, `advance_column_part_and_read_output`, `zero_padding_rows`
    - kernel `derive_delta_rule_token_gates`, `…ColumnPartsNotDividingWarpSize`
    - `step_error_gamma` / `output_error_gamma`
  - **Kept after checking the code:**
    - `PROJECTION_ROWS_KERNEL_*`: the established `rows_kernel` / `row_tiles_kernel` terms.
    - `gate_parameters`: the existing `DeltaRuleGateParameters` type.
    - `saturating_token_head_count`: called only after validation, in `const` launch planning, like the other saturating launch helpers.
    - `block_maximum`: mirrors `block_sum`.
    - "Past" for device limits vs "Exceeds" for integer range: the project convention.
  - **Tile 8 rows × 16 columns (4 warps × 4 columns) measured, not kept.** It gave 2,457 / 4,170 / 5,617 / 6,287 tok/s against 8×32's 2,337 / 4,056 / 5,984 / 6,833 at 8 / 16 / 32 / 64 requests. Choosing a tile per row count would need a second instantiation.
  - **State 2026-11-28:** `5f6328c` is gated (gate 57) and pushed.
    - Throughput 414 / 2,337 / 4,056 / 5,984 / 6,833 tok/s at 1 / 8 / 16 / 32 / 64 requests.
    - Remaining M4 levers by profile:
      - projections, about 50% (decode about 2 ms per step vs a 0.55 ms weight floor; 1,024-column projections fill only 128 blocks);
      - the delta rule, about 18% (f32 state traffic about 1.15 GB per step);
      - the LM head, 9%;
      - small element-wise kernels, about 0.4 ms per step (fusion candidates);
      - CUDA graphs for the remaining launch gaps.
    - No vLLM comparison is possible until the benchmark host returns.
  - **Round-30 blind confirmation, verified and applied (`3817f55`):**
    - `partial_sums` / `reduced_sums` / `level_sums`, xor `LaneMask`
    - `projection_consecutive_input_columns_per_lane`
    - `TokenKeyAndQuery { key, query }`
    - `DeltaRuleDecayParameters` / `decay_parameters`
    - `…TokenGateCountExceedsU32`, `saturating_token_gate_count`
    - Everything else confirmed at confidence 4–5.
  - **Goal-4 judgment recorded:**
    - **Attention cell lookups.** Each query-head block of a key-value group computes the same KV cell indices from the resident page table. Grouping the query heads into one block (one block per token × key-value head) removes that, but measured 28.7 → 41.9 µs at 1 request and 33.6 → 47.6 µs at 32 (4× fewer blocks); throughput fell 4–8%. Reverted; the patch is kept at scratchpad `grouped_attention_attempt.patch`. The lookup reads keys through the page table, the access the D3 decision accepted.
    - **Per-tile operand loads.** Tiles load and widen operands per block: weights per row tile, q/k per delta-rule column block. That is data movement, not derived data.

### M5 (started 2026-11-28): 27B and 35B models, benchmarked against vLLM on 192.168.2.70
**User instruction (2026-11-28):** "27B, 35B for sure work, you can use quantized versions; you can use both this host and 192.168.2.70; do not ask me whether to continue, just continue … leave doubts and questions until the last moment."

**Benchmark host 192.168.2.70:**
- RTX 5090, driver 620.73.04, Rust 1.100, nvcc, docker. The login shell is fish, so remote scripts go through `bash -s`.
- The mist tree is sent with `git archive` to `~/workspace/intentee/bench/mist-<sha>`. The old rsync copy `~/workspace/intentee/mist` is untouched.
- vLLM image pinned `vllm/vllm-openai@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1` (v0.34.0, 2026-11-16, the latest release). Models are downloaded with the image's `hf` into `~/hf_home` (→ `/var/cache/mcharytoniuk/hf_home`).

**Checkpoint survey (HF API, sizes of safetensors):**
- Official Qwen FP8 and GPTQ-Int4 27B (30.9 / 30.2 GB) do not fit the 30.07 GB budget. Qwen3.5-35B-A3B FP8 is 37.5 GB.
- NVIDIA ModelOpt NVFP4 releases (`nvidia/Qwen3.8-27B-NVFP4`, `nvidia/Qwen3.6-35B-A3B-NVFP4`) are MIXED_PRECISION: per-tensor FP8 for the linear attention, NVFP4 for the MLPs.
- `RedHatAI/Qwen3.8-27B-NVFP4@5dd2bd1f` (24.7 GB) is mixed: FP8 per output channel (W8A8, dynamic per-token activations) for attention, linear attention and layers 56–63 MLP; NVFP4 for the other MLPs.
- `RedHatAI/Qwen3.6-35B-A3B-NVFP4@e94a930c` (25.0 GB, 682k downloads, 2026-04-17): `nvfp4-pack-quantized`. Every Linear is NVFP4 W4A4 except linear-attention projections, router (`mlp.gate`), `shared_expert_gate`, embeddings and `lm_head`, which are BF16. It fits the spec as written.
- Pure NVFP4 + BF16 27B exist only as Qwen3.5-27B from individuals: `apolo13x` (19.7 GB) and `kaitchup` (27.7 GB, linear attention BF16).

**Semantics, verified in sources:**
- **Qwen3.5-MoE** (transformers v5.5.4 `modeling_qwen3_5_moe.py:698-800`):
  - router: BF16 logits → softmax f32 → top-8 → divide by their sum;
  - experts: `down(silu(gate x) * up x) * weight`, summed;
  - shared expert: `* sigmoid(shared_expert_gate x)`, added.
- **compressed-tensors 0.15.0 NVFP4:**
  - packing (`compressors/nvfp4/helpers.py`): element 2i in the low nibble, bit 3 is the sign, magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6};
  - dequantization (`forward_helpers.py:191-200`): `q * (scale / global_scale)`;
  - activation scale (`utils/helpers.py`): `round_e4m3(global_scale * amax / 6)` per 16-group, dynamic local.
- **35B dimensions:**
  - hidden 2048, 40 layers, full attention every 4th: 16 q / 2 kv heads × 256, output gate, partial rotary 0.25, θ 1e7;
  - linear attention: 16 qk / 32 v heads × 128, conv 4;
  - 256 experts, top 8, moe_intermediate 512, shared 512; vocab 248,320, untied lm_head; max positions 262,144.

**Doubts for the user (asked at the end):**
1. 27B checkpoint format. The published Qwen3.8-27B quantized releases use FP8 per tensor or per channel, which the spec does not list; pure NVFP4 exists only for Qwen3.5-27B from individuals. Options:
   - extend the spec to FP8 per channel;
   - use a third-party pure NVFP4 Qwen3.5-27B;
   - quantize Qwen/Qwen3.8-27B ourselves to NVFP4 (plan section: own quantizer).
2. Activations NVFP4 (W4A4, as the checkpoint declares and vLLM runs) vs BF16 (W4A16): mist follows the declaration.
3. FP4 tensor cores (`mma.sync … kind::mxf4nvf4.block_scale`) have no documented accumulation error model. The CUDA-core path keeps derived bounds but cannot reach vLLM's FP4 prefill throughput.
- **First mist vs vLLM comparison (benchmark host, 2026-11-28):**
  - Setup:
    - Qwen3.5-0.8B @2fc06364; identical seeded token-id prompts; 128 input + 128 output tokens.
    - Closed loop: concurrency C, 4·C requests (16 at C = 1).
    - mist: native `/v1/generate` with `stop_token_ids: []`. vLLM: `/v1/completions` with `ignore_eos`, temperature 0.
    - Defaults for both engines.
    - Client: scratch `closed_loop_bench.py`, run inside the pinned vLLM image (the host has no python). vLLM runs with `--device nvidia.com/gpu=all`, because docker on the host uses CDI.
  - Output tok/s:

    | C | mist | vLLM | mist / vLLM |
    |---|---|---|---|
    | 1 | 418 | 600 | 0.70 |
    | 8 | 2,347 | 3,764 | 0.62 |
    | 32 | 6,016 | 9,823 | 0.61 |
    | 64 | 6,968 | 15,765 | 0.44 |

    The spec (≥ 1.0) is not met.
  - Structural gap:
    - f32 CUDA-core projections, about 105 TFLOPS peak, against vLLM's BF16 and FP4 tensor cores;
    - no CUDA graphs (single-request token 2.4 ms vs 1.66 ms).
  - Tensor-core accumulation is undocumented by NVIDIA; only research models exist (arXiv 2512.07004, 2502.15999, 2206.02874). This is doubt 3.
- The proper benchmark tool, Rust `mist_bench` (plan section 7), is still to build. Text prompts in mist completions are deliberately rejected (`completion_of_a_text_prompt_is_rejected`), so `vllm bench serve` cannot drive mist without that behaviour change; the comparison therefore uses token-id prompts on both engines.

#### M5 design (2026-11-28)
**Done first:**
- M5.1 (uncommitted): `SafetensorsDtype::{Bf16, F32, F8E4m3, U8}`.
- New crates:
  - `mist_dtype_f8_e4m3` (exact decode, NaN codes, round-to-nearest-even encode);
  - `mist_dtype_u8`;
  - `mist_dense_float_dtype::DenseFloatDtype::{Bf16, F32}` with `dtype()`, now the type of embedding and LM-head dtypes, so the kernel matches stay two-armed.

**Numerics:**
- **Weights: W4A16 NVFP4.**
  - Dequantized weight = `RN32(q × RN32(s_fp8 / g))`, computed in f32 exactly as compressed-tensors `_dequantize` does (`forward_helpers.py:191-200`). The reference does the same f32 operations, so the dot-product bound γ_K applies unchanged.
  - Activations stay BF16. `input_global_scale` is explicitly ignored in the schema; W4A4 is doubt 2.
- **MoE (transformers v5.5.4):**
  - routing: f32 softmax of BF16 router logits, top-8 with ties to the lower expert index (mist's convention, as greedy), renormalized;
  - experts and shared expert are SwiGLU MLPs;
  - the token output is Σ over selected experts in ascending expert index of `weight · expert(x)` (the transformers `index_add` loop order), plus `sigmoid(shared_gate · x) · shared(x)`.

**Layout (`mist_decoder_layout`):**
- `ProjectionLayout.weights: ProjectionWeights::{Dense { tensor_name }, Nvfp4 { module_name }}`. The NVFP4 tensors are `{module}.weight_packed` (U8 [out, in/2]), `.weight_scale` (F8_E4M3 [out, in/16]), `.weight_global_scale` (F32 [1]) and `.input_global_scale` (F32 [1], ignored).
- `DecoderLayerLayout.mlp: MlpLayout::{Dense(SwigluMlpLayout), MixtureOfExperts(MixtureOfExpertsLayout { router, experts, experts_per_token, shared_expert, shared_expert_gate })}`.

**Architecture:** a new crate `mist_model_architecture_qwen3_5_moe` that reuses the dense crate's attention, linear-attention and layer-layout types.

**CUDA kernels:**
- NVFP4 rows / row tiles: the lane-group order with in-kernel dequantization; packed weights and FP8 scales are staged by cp.async.
- Routing: one block per token, softmax, top-k.
- Expert grouping: one block per expert scans the (token, rank) pairs in order, which gives a stable, deterministic list.
- Grouped NVFP4 expert gate/up and down, a SwiGLU step, then the combine.

**Checkpoint:** `RedHatAI/Qwen3.6-35B-A3B-NVFP4@e94a930c`, pinning only `model.safetensors` (text) plus the tokenizer. Vision and MTP live in their own files and are not pinned.

#### M5 progress (2026-11-28)
- **vLLM v0.34.0 baselines on 192.168.2.70** (128 + 128 tokens, closed loop, output tok/s at c = 1 / 8 / 32 / 64):
  - `RedHatAI/Qwen3.6-35B-A3B-NVFP4@e94a930c`: vLLM refuses the default 262,144 context ("5.19 GiB KV cache is needed … 3.59 GiB available"). At `--max-model-len 32768`: 200 / 1,041 / 2,672 / 3,065.
  - `RedHatAI/Qwen3.8-27B-NVFP4@5dd2bd1f` (mixed FP8/NVFP4): the default context fails (8.45 GiB KV needed, 6.58 available); 32k fails ("max_num_seqs (256) exceeds available Mamba cache blocks (135)"). At `--max-model-len 32768 --max-num-seqs 135`: 66 / 457 / 679 / 679.
- **35B text weights:** 22,443,567,616 B (123,973 tensors in `model.safetensors`). In the 28 GiB budget that leaves about 7.6 GB: 5.37 GB for one full-context sequence (20,480 B of KV per token), then the workspace and about 66 MB per state slot (30 linear-attention layers). That puts batch rows at roughly 20–25.
- **NVFP4 semantics (compressed-tensors 0.15.0 `decompress`):** unpack to BF16, `scale.to(bf16)`; `scale / global_scale` is promoted to f32 because the global scale is an F32 tensor of shape [1]; the product is in f32, then `.to(bf16)`. So each weight is `BF16(RN32(q × RN32(s / g)))`, and mist's NVFP4 kernels reproduce exactly those BF16 weights.
- **M5.1 + M5.2 committed (`aec469f`, `eac78a4`), gate 60 running:**
  - NVFP4 projections end to end. `nvfp4_linear_rows` / `nvfp4_linear_row_tiles` equal `linear_rows` on the decompressed weights bit for bit.
  - The tiny NVFP4 model's logits equal its decompressed-BF16 twin's bit for bit. A negative control (one corrupted packed byte) makes that test fail.
  - Gate 59 failed only on coverage of the new dtype tags; the NVFP4 schema tests now cover them.
- **M5.3 mixture of experts (`59aae63`, gate 63 running; gate 62 caught a dense-model capacity regression from the MoE workspace, now fixed).**
  - Implemented as designed:
    - experts typed NVFP4 in the layout (`Nvfp4SwigluExpert`, one `expert_expansion` shape);
    - router and shared-expert gate named unquantized tensors;
    - `Qwen3_5Mlp` trait with `Qwen3_5SwigluMlp` and `Qwen3_5MixtureOfExperts`;
    - kernels `route_tokens`, `group_expert_assignments`, `nvfp4_expert_linear_row_tiles` (bit-identical to per-expert `nvfp4_linear_rows`) and `combine_expert_outputs`.
  - Tiny MoE versus the f64 reference: 4.2% worst relative logit error. The dense tiny NVFP4 model shows 8.8% on the same probe, so this is rounding in synthetic weights, not semantics.
- **Qwen3.6-35B-A3B served by mist on the host:**
  - loads in 18–29 s; capacity 26 state slots and 4,119 KV pages (one 262,144-token context);
  - answers "Paris" and counts coherently.
- **First benchmark** (128 + 128 tokens, closed loop, output tok/s), mist (`98d8564`) vs vLLM 32k:

  | c | mist | vLLM |
  |---|---|---|
  | 1 | 107 | 200 |
  | 8 | 528 | 1,041 |
  | 32 | 989 | 2,672 |
  | 64 | 429 (queue full) | 3,065 |

  - At c = 64 mist rejects with 429: the queue bound is 26 running plus 26 queued.
  - **Doubt 6 for the user:** the full-context reservation of the capacity spec limits the 35B to 26 concurrent sequences, while vLLM at a 32k context holds more.
- **Next: CUDA graphs.** About 1,300 launches per decode token on the 35B. Implementation in progress: one explicit graph per decode batch size, built at load from the validated launch list; a round with tokens == sequences replays its graph.

#### M5 performance, continued (2026-11-28, night)
- `6c8c3d3` (gate 64, pushed): Qwen3.6-35B-A3B with the coverage fixes.
- **CUDA graphs (branch `cuda-graphs-wip`, not merged):**
  - Graphs are uploaded at instantiation (`cuGraphUpload`), destroyed explicitly on unload (`DecodeGraphsNotDestroyed`, `GraphNotDestroyed`, `GraphTemplateNotDestroyed`), and dropped before the context.
  - Defect found by the host timeout and fixed: a backend dropped without `close` released the primary context before its graphs, so `cuGraphExecDestroy` deadlocked in the driver (`sequence_logits_are_identical_alone_and_batched_with_another` hung, gdb stack).
  - Measured:
    - 0.8B: +3% throughput and +538 MiB of device memory outside the arena for 256 graph sizes;
    - 35B: +2% and +122 MiB.
  - Not merged until the kernels are faster (launch overhead is not yet the bottleneck) and the graph memory is accounted inside the budget.
- **Profiles (CUPTI, c = 1):**
  - 0.8B: kernel time 2.25 ms/token (vLLM 1.66 ms/token total): projections 1.02, LM head 0.30 (at its 0.28 bandwidth floor), attention 0.17, convolutions 0.20, highest logit 0.09.
  - 35B: 9.2 ms/token: experts 2.64 (257-tile grids at one token), BF16 linear-attention projections 1.72 (floor 1.12), NVFP4 one-row projections 1.42, routers + LM head 0.99.
- **Local commits, gate 65 running (now also includes `lint.cuda`, which the earlier gates skipped):**
  - `13b51f1`: clang-tidy findings in the MoE/NVFP4 kernels fixed. My mistake: gate 64 and earlier ran without `lint.cuda` (clang-tidy was not on PATH); the pinned clang-tools 22.1.8 is in the nix store and now runs in the gate.
  - `c19e56b`: expert tile bound `⌊(A + 7·min(E, A)) / 8⌋` (8 tiles instead of 257 at one token), with a test that fills exactly that many tiles and fails one tile short.
  - `ed030e1`: rows kernels project row groups of 4 per warp from one weight fetch, four chunks fetched before decoding, in the same per-output order. Bit-identical to the row-tile kernels; all 80 kernel/backend tests unchanged.
  - `c4885e2`: `nvfp4_expert_linear_rows` for rounds of ≤ 16 assignments (measured crossover), bit-identical to the tile kernel.
- **Throughput now (local RTX 5090, 128 + 128 greedy):**
  - 35B: 142 / 243 / 403 / 611 / 1,197 tok/s at c = 1 / 2 / 4 / 8 / 26 (was 107 / 207 / 368 / 603 / —).
  - 0.8B: 422 / 779 / 1,391 / 2,351 / 6,009 at c = 1 / 2 / 4 / 8 / 32.
- **Tensor cores (doubt 3), researched:** Khattak and Mikaitis, "Accurate Models of NVIDIA Tensor Cores" (arXiv 2512.07004; ACM DOI 10.1145/3830409) model V100 through B200 (SM100). They test no consumer Blackwell (SM120) and give no forward error bound, only bit-accurate models and empirical errors. A derived bound for the RTX 5090 therefore has no published source.
- **Round-31 blind naming review (M5 names), verified and applied in the worktree:**
  - `expert_gate_and_up_shape`
  - `assignment_grouped_row_indices`, `grouped_row_token_indices`
  - `token_expert_routing_weights`
  - `expert_{gate,up,down}_projections` (weights) vs `expert_{gate,up}_outputs` and `expert_activations` (workspace)
  - `shared_expert_gate_logits`, `shared_expert_output_rows`
  - `max_tile_count`
  - `GlobalScaleNotSingleF32`
  - `NAN_MAGNITUDE_CODE`
  - CUDA `UnpackedWeightRow(s)`
  - The f64 reference's top-k routing is extracted into `ReferenceExpertRouting`. It was duplicated in the kernel tests (`RoutedLogit` is gone).
  - **Kept after checking the code:**
    - the NVFP4 reference oracle's own format constants (an independent oracle must not share the production constants it verifies);
    - `adaptation` and `pieces` (established, round 17);
    - `Nvfp4ExpertLinearRows` as the argument type (mirrors `LinearRows`);
    - "generate" for synthetic fixtures (established);
    - `NotX-ed` error names (convention).
- **Pushed after gates 65 and 66:** `c4885e2` and `54d377b`. The latter carries:
  - rounds 31 and 32 of the naming review;
  - `ReferenceTokenRouting`;
  - the expert grouping block scan (7.75 → 4.3 µs);
  - router logits kept in registers (6.6 → 4.1 µs);
  - per-format chunk prefetch with a halving cascade (NVFP4 8, unpacked 4).
- **Round 32 (blind confirmation), applied:**
  - `CudaMlpOutputRegions { gate, up, swiglu }` in `workspace.mlp_outputs`, and `expert_swiglu_outputs` ("activations" read as activated experts);
  - `ElementWeightRow(s)`;
  - `ReferenceTokenRouting { experts, routing_weights }`;
  - `ExpertGroupingCounts { grouped_row_count, tile_count }`;
  - `accumulate_chunk_batch` and `accumulate_whole_chunks_in_batches`;
  - `route_tokens_slots_per_lane`;
  - `PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP`.
  - **Kept:**
    - the `*_rows` role suffix of kernel arguments;
    - linear vs projection (rounds 10 and 17);
    - `shared_expert_gate` (the checkpoint's own name);
    - the `NotX-ed` and `of_*` conventions.
- **`5d07a3f` (gate 67 running):** row tiles run only when rows × column blocks > 512. This is the measured crossover. The router (8 blocks) is fastest on the rows kernel up to 64 rows; the LM head (7,760 blocks) switches at 1 row; attention o and BF16 out (64 blocks) switch after 8–12 rows. Effect on the 35B: +11% at c = 8 and +9% at c = 16.
- **Benchmark host, mist `54d377b` vs vLLM v0.34.0 (35B at a 32k context; vLLM refuses the default 262k context):**

  | c | mist | vLLM |
  |---|---|---|
  | 1 | 149 | 200 |
  | 8 | 547 | 1,041 |
  | 32 | 994 | 2,672 |
  | 2 | 254 | — |
  | 4 | 384 | — |
  | 16 | 837 | — |
  | 26 | 1,000 | — |

  With `5d07a3f`, local measurements are c = 8: 693 and c = 26: 1,242.
- **Where the remaining gap is (CUPTI):**
  - **c = 8:** the experts are at their memory floor (2.5 ms per step against 2.2). About 3 ms per step goes to tiny latency-bound kernels: the router and shared gate (≈ 5 µs each × 80), the b/a projections (× 60), convolutions, norms, grouping and attention. Fusions that share an input (router + shared gate, z + b + a) need consumer row strides.
  - **c ≥ 16:** the row-tile kernel peaks at about 25–30 TFLOPS on CUDA cores (the LM head at 26 rows: 1.1 ms against 0.6 ms at 8 rows). The lane-strided canonical summation order requires a cross-lane reduction per output, which caps arithmetic intensity. Matching vLLM there needs tensor cores (doubt 3) or a different canonical order shared by all projection kernels.
  - Expert rows kernel everywhere: slower from c = 4 (c = 26: 1,089 vs 1,242), so the threshold stays at 16.
- **`5d07a3f` gated (gate 67) and pushed.** `c6337a4` (gate 68 running) splits the highest vocabulary logit scan into 64 block slices that the host merges in the kernel's total order: 88 → 3.25 µs per row (measured against 16, 32 and 128 slices).
- **0.8B at c = 1 is now CPU launch-bound** (kernel time ≈ 2.17 ms per token, wall 2.39 ms; about 900 launches per token).
- **CUDA graphs, rebased on `c6337a4` (branch `cuda-graphs-rebase`):**
  - 0.8B: 418 → 455 / 783 → 835 / 1,390 → 1,473 / 2,508 → 2,645 tok/s at c = 1 / 2 / 4 / 8.
  - 35B: 149 → 156 / 253 → 283 / 693 → 717 at c = 1 / 2 / 8.
  - **Blocker (decision for the user):** graph executables take device memory owned by the driver, outside the arena: about 3.6 KB per kernel node (538 MiB for 256 decode sizes of the 0.8B, 122 MiB for 26 sizes of the 35B). The capacity spec counts a graph pool inside the budget, but the driver does not document that memory, so no deterministic number exists to plan with.
  - **Options:**
    1. Graphs outside the budget, as a stated deviation, failing at startup when upload fails.
    2. Count a graph pool from a per-node constant measured on this driver.
    3. No graphs.
- **My mistake (gate 68):** `c6337a4` failed `test.cuda`. Three tests in `mist_cuda_kernels/tests` sized their highest-logit regions for one 20-byte record per row; I had run only the `_tests` packages before committing. My command then pushed without checking the gate's exit code. Fixed forward in `5fd6dad` (the full CUDA suite passes, 705 tests; gate 69 running). Gates now run through `tools/gate.sh`, which pushes only on EXIT 0 with three clean Heisenberg runs.
- **Pushed after gates 69–72:**
  - `9db462e`: highest-logit slices; its coverage fix derives the row bytes from `slice_count`.
  - `07226c8`: fused residual add and RMS norm (`add_rms_norm_rows`, bit-identical; `add_elements` removed).
  - `6d6e03e`: the round-33 renames (`AddRmsNormRows.sum_rows`, `ResidualStreamState`, `push_decoder_stack`, `push_layers_and_final_norm`, `…_MAX_ROWS_TIMES_TILE_COLUMN_BLOCKS`).
- **Tried and dropped:** prefetching keys and values in `attend_heads`. Bit-identical, but 142 → 204–395 µs at prefetch depths 2–8.
- **Benchmark host, mist `6d6e03e` vs vLLM v0.34.0 (output tok/s, 128 + 128):**

  | Model | c | mist | vLLM | ratio |
  |---|---|---|---|---|
  | 35B (vLLM at 32k) | 1 | 151 | 200 | 0.76 |
  | 35B | 2 | 257 | — | — |
  | 35B | 4 | 388 | — | — |
  | 35B | 8 | 605 | 1,041 | 0.58 |
  | 35B | 16 | 887 | — | — |
  | 35B | 26 | 1,033 | — | — |
  | 35B | 32 | 1,025 | 2,672 | 0.38 |
  | 0.8B | 1 | 447 | 600 | 0.75 |
  | 0.8B | 8 | 2,603 | 3,764 | 0.69 |
  | 0.8B | 32 | 6,116 | 9,823 | 0.62 |
  | 0.8B | 64 | 6,930 | 15,765 | 0.44 |

  At the start of the session mist did 107 / 528 / 989 (35B) and 418 / 2,347 / 6,016 / 6,968 (0.8B).
- **Not yet met:** the performance spec (≥ vLLM at every concurrency).
- **Remaining levers without a decision:** fuse projections that share an input (DeltaNet q/k/v/z/b/a, router + shared gate, gate + up); convolve q/k/v in one launch; L2-normalize q and k in one launch.
- **Levers that need the user:** CUDA graphs (+5–12%, graph memory outside the budget); tensor cores (no published error model for SM120); the capacity reservation that limits the 35B to 26 sequences.
- **Pushed after gate 73 (`b31fad0`):**
  - the round-34 renames (`CudaMlpIntermediateRegions` / `mlp_intermediates`, `ResidualStreamState::NothingPending`, `push_decoder_stack_with_token_mixer`, `…_MAX_ROWS_TIMES_ROW_TILE_COLUMN_BLOCKS`);
  - the column-major delta-rule state (111 → 106 µs per launch at 64 sequences; 0.8B at c = 64: 6,786 → 7,006 tok/s).
- **Round 35 (blind confirmation of the round-34 names) is clean:** no rename necessary; the highest score was 2/5, an optional `_KERNEL` in the constant.
- **Gate 73:** EXIT 0; Heisenberg clean three times, including `coverage-check` in both configurations; 588 default and 706 CUDA tests; `lint.cuda` clean.
- **`cb3e95a` (fused DeltaNet input projection) and `da26335` (round-36 renames):**
  - When q/k/v, z, b and a are all unadapted BF16, one launch (`split_output_linear_rows` / `…_row_tiles`) projects them all, writing each output segment to its own workspace region. Bit-identical to projecting each segment alone (two tests); LoRA-adapted layers keep separate launches.
  - Measured, 0.8B: 447 → 469 / 823 → 887 / 2,609 → 2,915 / 7,006 → 7,214 tok/s at c = 1 / 2 / 8 / 64.
  - Measured, 35B: 152 → 157 / 701 → 745 / 1,256 → 1,296 at c = 1 / 8 / 26.
  - CPU `perf` (user-space only, paranoid level 2) shows launch-time CPU inside libcuda (locks, `clock_gettime`), not in mist's own Rust code, so reducing the launch count is the lever.
- **Gate 74 failed** with `ArenaNotAllocated` in `coverage.cuda`, because I ran CUDA tests in the worktree while the gate held the 28 GiB budget. That was my mistake (GPU discipline), not a code defect. Nothing was pushed; gate 75 runs on both commits.
- **27B is excluded by the models spec on this device:** its KV cache needs 64 KiB per token (16 full-attention layers × keys and values × 4 heads × 256 × 2 B), so one 262,144-token request is 16 GiB, and the weights are at least 19.7 GB, against a 28 GiB budget.
- **Pushed after gate 76 (`b29b64f`):**
  - the fused DeltaNet input projection;
  - the round-36 renames (round 37 confirmed them clean);
  - the shared `RowTiling::of_projection_operands`, which also fixed the coverage gap that failed gate 75.
- **Benchmark host at `b29b64f` (output tok/s) vs vLLM v0.34.0:**

  | Model | c | mist | vLLM | ratio |
  |---|---|---|---|---|
  | 35B | 1 | 157 | 200 | 0.79 |
  | 35B | 8 | 638 | 1,041 | 0.61 |
  | 35B | 26 | 1,072 | — | — |
  | 35B | 32 | 1,065 | 2,672 | 0.40 |
  | 0.8B | 1 | 473 | 600 | 0.79 |
  | 0.8B | 8 | 2,910 | 3,764 | 0.77 |
  | 0.8B | 32 | 6,512 | 9,823 | 0.66 |
  | 0.8B | 64 | 7,256 | 15,765 | 0.46 |
- **Fused DeltaNet convolution (`6b9d801`, `727c891`, `ef68d93`; gates 77–78 failed, 79 running):** q|k|v stay side by side in each token row as the checkpoint's `in_proj_qkv`/`conv1d` order them; one `causal_convolve_channels` launch per layer over all 2·qk + v channels (weights and state one region each); `l2_normalize_heads` and `gated_delta_rule_heads` read their heads by column (`TokenRowColumns { rows, row_column_count, first_column }`); split-output projections have four segments. Bit-identical. Qwen3.5-0.8B local: 470 → 503 tok/s at c = 1, 2,908 → 3,094 at c = 8, +2% at c = 32. Gate 77: clang-tidy (32-bit multiply widened); gate 78: default-configuration coverage (the LoRA DeltaNet input path lost its test when I moved the per-piece LoRA test to the gated query projection); both my mistakes, fixed. Round-38 blind review applied: "row" only means a token row (`L2NormalizeHeads`, `head_count`, `head_column_count`, `output_heads`, `whole_warp_heads`, `InputTokenRowColumnCount`, `ValueTokenRowColumnCount`, `DeltaNetWidths { query_or_key, value, queries_keys_values }`, `convolution_weights`, `token_value_heads`).
- **Next lever under test: programmatic dependent launch** (`cuLaunchKernelEx` with `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` = 6, cuda.h 13.2:2209; every kernel calls `cudaGridDependencySynchronize()` then `cudaTriggerProgrammaticLaunchCompletion()` first, cuda_device_runtime_api.h:448–467). Bit-identical by construction; no memory outside the budget.
- **Pushed after gates 79–83:** `ef68d93` fused convolution; `facdeb4` programmatic dependent launch (all kernels `cudaGridDependencySynchronize()` first, `cuLaunchKernelEx` with the serialization attribute; implicit release at kernel end — an early release measured 3.7% slower at c = 32); `390b7ff` round-39 renames (`CuLaunchConfig`, `PROGRAMMATIC_STREAM_SERIALIZATION_ATTRIBUTE_ID`); `52c361e` attention with four key groups (`ATTENTION_KEY_GROUP_COUNT` = 4, measured against 2: blocks of up to 4·D threads, warps score a few keys each, groups sum contiguous key shares, added in fixed order; deterministic and batch-invariant; scores and weights bit-identical); `1df5eb6` router + shared-expert gate in one projection (fused logits row, `TokenRowColumns` sized by element). Gate 81 failed on coverage (an uncapped key-group branch, now a `min`), gate 84 on coverage (the unquantized shared-expert path lost its default test; restored).
- **Benchmark host at `1df5eb6`:** 0.8B 561 / 3,339 / 6,894 / 7,454 tok/s at c = 1 / 8 / 32 / 64 (vLLM 600 / 3,764 / 9,823 / 15,765: 0.93 / 0.89 / 0.70 / 0.47); 35B 179.5 / 686 / 1,104 at c = 1 / 8 / 32 (vLLM 200 / 1,041 / 2,672: 0.90 / 0.66 / 0.41).
- **`825c6d4` (gate 85 running): the shared expert computed among the NVFP4 experts** (appended after the routed experts; `route_tokens` assigns it last with its sigmoid gate; combine sums every assignment; four launches per layer fewer; bit-identical). Local 35B: 179 → 192 tok/s at c = 1, 811 → 862 at c = 8. Capacity 4,119 → 4,112 KV pages (one more expert row per token in the workspace). New typed errors `SharedExpertProjectionNotNvfp4`, `SharedExpertShapeDiffersFromExperts`; the tiny MoE fixture's shared expert is NVFP4 like the published one.
- **Pushed after gate 86: `c5f0063`** (shared expert among the experts; round-40 renames: attention "key slices" — "key group" read as grouped-query attention's KV groups — `routing_with_shared_expert`, `router_and_shared_expert_gate_output_width`, `MixtureOfExpertsWidths { routed_and_shared_expert_count, expert_assignments_per_token, .. }` with one E+1 instead of two equal fields). Kept: `*TokenRowColumnCount` role types (match the round-38 confirmed `InputTokenRowColumnCount`/`ValueTokenRowColumnCount`).
- **35B at c = 8, profiled without PDL overlap (`c5f0063`):** expert row tiles 37% (28 µs × 120 launches per step, ≈ 70% of memory bandwidth for the ~60 distinct experts each step touches), the BF16 DeltaNet input projection 15% (45 µs per layer for 50.6 MB, ≈ 66%), LM head 7%, delta-rule state 6.5% (20 µs, bandwidth-bound on the F32 state). Closing the c = 8 gap needs higher bandwidth efficiency in the small-M projection kernels (or tensor cores), not fewer launches.
- **Pushed after gates 87–89:** `f91b1a7` (the shared-expert counts and the DeltaNet q|k width derived once in the layout: the backend had recomputed `with_shared_expert()` twice per MoE layer and doubled the query width per DeltaNet layer); `192a361` round-41 renames (`routed_expert_count`, `routed_experts_per_token`, `DeltaNetWidths { queries_or_keys, values, queries_and_keys, queries_keys_values }`, `expert_gate_or_up_shape`, `TileKeyScalars`); `3020788` round-42 (`routed_and_shared_experts_per_token`; round 42 found nothing else necessary).
- **Verified at `3020788`:** item 9 — process spawns only in `mist/tests` (the binary), `mist_cuda_build` (nvcc, build library) and `MistServeProcess` (setpriv → `mist serve`, the SIGINT trial); item 6 — all six supported models (Qwen3.5-0.8B, Qwen3.6-35B-A3B, Kev-0.8B, Decision-2.0 Eos and Kai, Clef-Flash) run checkpoint and served trials in every gate, provisioning and serving timed separately from trials; items 2/5 — the session diff adds no fallbacks, string matching, comments or suppressions in production code (only test `unwrap`s).
- **0.8B at c = 64, profiled without PDL overlap:** delta-rule state 21% (101 µs per layer moving 134 MB of F32 state, ≈ 74% of bandwidth), LM head 1 ms per step and the MLP/attention projections at 27–30 TFLOPS (CUDA-core bound). The c ≥ 32 gap needs tensor cores (decision 2).
- **Pushed after gates 90–94:** `44a9b00` expert gate and up in one launch (per-expert gate|up rows with one global scale per half, `output_columns_per_global_scale`; `swiglu_rows` reads gate and up by column); `fbd5fd0` round 43; `51bc979` dense MLP gate and up in one launch when both are unadapted BF16 (shared `is_unadapted_unquantized` / `concatenated_projection_rows` with the DeltaNet inputs); `a1d215e` round 44 (the MLP workspace lays out the separate gate and up blocks back to back with `gate_and_up` the view over both, so no region holds data its name does not say); `bd9fa8a` round 45 (`separate_gate`, `separate_up`).
- **Benchmark host at `bd9fa8a`:** 0.8B 571 / 3,410 / 6,870 / 7,587 tok/s at c = 1 / 8 / 32 / 64 (0.95 / 0.91 / 0.70 / 0.48 of vLLM); 35B 198 / 744 / 1,139 at c = 1 / 8 / 32 (0.99 / 0.71 / 0.43). Session start: 0.8B 473 / 2,910 / 6,512 / 7,256; 35B 157 / 638 / 1,065.
- **Closing verification at `6cee79f` (gates 95–96):** item 5 — a sweep of all 93 production crates finds no string-inspecting heuristics (only iterator `find`, set/range `contains`, exact name equality); item 8 — the session diff adds no resources or `unsafe` beyond replacing the one launch FFI call; item 4 — an independent audit of the session diff found three repeated derivations, fixed in `bca9f3a` (fused widths from the uploaded rows via `ConcatenatedRowsRegion`, DeltaNet input segments from the uploaded projections' shapes, the MoE assignment-row count once per layer); judged not data: `RouteTokens` deriving its own k+1 output format, validation-time re-derivations outside the diff; item 7 — every name introduced this session went through blind rounds 38–46 (the last two found one rename each, both applied), on top of the earlier whole-project pass.
- **Local benchmark fix (2026-11-28, afternoon):** the local scripts sent one identical prompt from every client, so concurrent 35B requests routed to the same few experts and the MoE profiles were unrepresentative. `scratchpad/profile_distinct.sh` drives the host's `closed_loop_bench.py` (distinct seeded prompts) locally; its numbers match the benchmark host (35B 199 / 738 / 1,115 at c = 1 / 8 / 26 at `6cee79f`).
- **35B at c = 8 with distinct prompts (`6cee79f`, no PDL):** expert gate|up row tiles 18.8% (63 µs per launch, about 55% of bandwidth), expert down 10.7% (36 µs), BF16 DeltaNet input 7.8% (34 µs, about 82%), LM head 7% (at its floor), delta rule 4%. Making NVFP4 dequantization free (a wrong-output timing probe) cut the expert kernels to 33 / 16 µs, so dequantization was about 40% of them, and an 8-row tile held 1–2 real rows.
- **`d65e1f1` (gate 97 running):** row tiles accumulate only the rows they hold (full tiles keep a constant row count, so the guard folds away), NVFP4 tiles derive the 256 block multipliers of their global scale once per tile in shared memory (was one division per lane per 4 weights), and a packed byte's two E2M1 values come from one `__byte_perm` of their half-precision encodings (documented selector semantics: low 3 bits per nibble). Outputs bit-identical (24 35B and 40 0.8B generations compared; kernel tests against the independent host decompression). 35B 199 → 205 / 738 → 859 / 1,115 → 1,352 at c = 1 / 8 / 26; 0.8B +1.7% at c = 32 and 64. Tried and dropped: the multiplier table in the one-row kernels (a block-wide sync per block; 205 → 202 at c = 1), loading every input row before the row guard (35B c = 8 859 → 839), packed bf16x2 rounding (same speed as two roundings; the analyzer flags the header's packed path).
- **Goal 4 judgment:** each NVFP4 tile derives the multiplier table of its own global scale; tiles sharing a global scale derive it again. This is per-tile operand decoding (as weights are dequantized per tile), and it computes strictly less than before (one division per E4M3 code instead of one per lane per block). Deriving it once per global scale at load would put about 31 MB of tables in device memory for the 35B.
- **Benchmark host at `d65e1f1`:** 0.8B 571 / 3,411 / 6,963 / 7,692 tok/s at c = 1 / 8 / 32 / 64 (0.95 / 0.91 / 0.71 / 0.49 of vLLM); 35B 204 / 860 / 1,379 at c = 1 / 8 / 32 (1.02 / 0.83 / 0.52; c = 64 is rejected by the 26-sequence queue bound, decision 5). The 35B at one request now passes vLLM.
- **Round 47 (blind) applied in the worktree:** `Nvfp4BlockMultiplierTable` / `derive_nvfp4_block_multiplier_table` / `block_multiplier_table` (the table is indexed by E4M3 code, "multipliers" read as per-block values), `held_row_count` for the rows a tile holds (was `accumulated_row_count` and `tile_row_count`), `decode_e2m1_pair` / `dequantize_e2m1_pair` / `Nvfp4PairWeights` (one word for the 2-element unit; dequantize names the bf16 rounding), `e2m1_fp16_high_bytes_of_codes_{0_to_3,4_to_7}`, `{low,high}_nibble_selector_shift`, `{low,high}_nibble_sign_shift`, `fp16_bit_count`, `low_fp16_mask`, `packed_byte_index`. Round 48 confirming.
- **Round 48 (blind confirmation) applied:** `Nvfp4BlockMultiplierByScaleCode`, `derive_nvfp4_block_multiplier_by_scale_code`, `block_multiplier_by_scale_code` ("table" still read as one entry per block), `byte_in_lane` (parallels `element_in_byte`). Kept: no collective marker on the derive function (the `stage_projection_chunk` convention). `9b019b6`; the release binary is byte-identical to `d65e1f1`.
- **`f3c02c2`: kernels compiled for `sm_120a`.** `cuda_fp4.h`'s `__nv_cvt_fp4x2_to_halfraw2` emits the hardware `cvt.rn.f16x2.e2m1x2` only when `__CUDA_ARCH_FAMILY_SPECIFIC__` is defined (`cuda_fp8.h:73-91`), i.e. for `sm_120a` or `sm_120f`; the pinned clang 22.1.8 rejects `sm_120f` ("unsupported CUDA gpu architecture") and accepts `sm_120a`, which runs on compute capability 12.0 exactly, the RTX 5090 (the only supported device). The byte-permutation decode and its constants are gone. Outputs bit-identical (35B and 0.8B generations; kernel tests). 35B 205 → 208 / 860 → 885 / 1,352 → 1,427 at c = 1 / 8 / 26; 0.8B unchanged. Gate 98 running on `9b019b6` + `f3c02c2`; round 49 reviewing `CudaGpuArchitecture::Sm120a`.
- **Gate 98 passed; `f3c02c2` pushed.** Round 49 (blind): `dequantize_e2m1_pair_to_bf16`, `DequantizedPairWeights` (two of three reviewers said the bf16 rounding was invisible), `decode_e2m1_pair(__nv_fp4x2_storage_t)` so callers narrow visibly; kept `nvcc_name` (nvcc compiles the kernels; clang only reads the same description to lint). `9aefd3d`, byte-identical binary.
- **Three staged chunks per row tile** (was two): 35B 885 → 897 / 1,424 → 1,466 at c = 8 / 26; 0.8B 6,927 → 7,081 at c = 32, 7,589 → 7,541 at c = 64; four measured slower. Outputs bit-identical. Tried and dropped: eight-row groups in the one-row kernels (0.8B 581 → 548 at c = 1, 3,461 → 2,657 at c = 8).
- **Gate 99 passed; `d1ebf01` pushed.** GPU idle at c = 8 (CUPTI kernel and copy intervals, `inject_idle.cpp`): about 2% of the run in gaps under 1 ms, so host turnaround is not the bottleneck; at c = 8 prefill launches take 11.5% of kernel time, decode projections 62%, the small kernels 27% (largely overlapped under PDL). Tried and dropped: staging token experts in shared memory in `group_expert_assignments` (+0.3% at c = 8, −0.4% at c = 1).
- **Benchmark host at `d1ebf01`:** 0.8B 571 / 3,410 / 7,130 / 7,645 tok/s at c = 1 / 8 / 32 / 64 (0.95 / 0.91 / 0.73 / 0.48 of vLLM); 35B 207 / 896 / 1,485 at c = 1 / 8 / 32 (1.04 / 0.86 / 0.56). Session start: 0.8B 473 / 2,910 / 6,512 / 7,256; 35B 157 / 638 / 1,065.
- **Goal 4 fixes found by scanning the kernels for per-step work on constants (gate 100 running on `736994f`, `445fd9a`):**
  - the gate kernel computed `exp(A_log[h])` in f64 for every token and head at every step; it is now derived once at upload (`WeightUploadSource::DeltaRuleDecayRates`, `decay_rates`), outputs bit-identical, 0.8B +0.7% at c = 1 and 8;
  - the convolution kernel converted its F64 tap weights to F32 for every channel, tap and token; the weights (BF16 or F32 in every checkpoint) are now uploaded as exact F32, outputs bit-identical, and the halved weights add KV pages (0.8B 29,140 → 29,142, 35B 4,112 → 4,115, Clef-Flash 276 → 278; test names follow).
  - The rest of the scan finds only per-token data (norms, softmax, gates' softplus and sigmoid) and the per-tile NVFP4 multiplier table judged above.
- Tried and dropped: `__launch_bounds__(128, 5|6)` on the NVFP4 expert tiles (96 / 80 registers spill; 896 → 850 / 460 tok/s at c = 8).
- **Launch-count probe (0.8B, wrong-output timing probe without the gate launch):** 586 → 606 tok/s at c = 1, 3,475 → 3,577 at c = 8. Capturing it needs either one kernel that runs the convolution and the gate derivation side by side (they are independent; a new kernel, launch plumbing and reworked convolution and delta-rule tests) or CUDA graphs (decision 2), which remove most of the same launch latency. Overlapping them through PDL alone is unsound: a kernel's grid-dependency wait covers only the kernel launched just before it. Left for after decision 2; the same holds for normalizing queries and keys in one launch (different scales and output regions, about 1.2% at c = 1).
- **Gate 101 passed; `44cf38d` pushed** (decay rates once, F32 convolution weights, method order). Round 50 (blind) on the decay-rate names: no necessary renames; kept `delta_rule_decay_rates` (the value belongs to the delta rule's decay parameters, `DeltaRuleDecayParameters`, while `delta_net_*` builds layer regions).
