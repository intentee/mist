use std::error::Error;
use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_logit_sampling_kernels::constants::PASS1_PARTIAL_BYTE_COUNT;
use mist_cuda_logit_sampling_kernels::constants::SAMPLED_LOGIT_RECORD_BYTE_COUNT;
use mist_cuda_logit_sampling_kernels::constants::SAMPLING_PASS1_MAX_SPLIT_COUNT;
use mist_cuda_logit_sampling_kernels::logit_sampling_kernels::LogitSamplingKernels;
use mist_cuda_logit_sampling_kernels::logit_sampling_kernels_error::LogitSamplingKernelsError;
use mist_cuda_logit_sampling_kernels::row_sampling_config::RowSamplingConfig;
use mist_cuda_logit_sampling_kernels::sample_logit_rows::SampleLogitRows;
use mist_cuda_logit_sampling_kernels::sampled_logit_record_decoder::SampledLogitRecordDecoder;
use mist_speculative_verification::speculative_verifier::SpeculativeVerifier;
use mist_token_sampler::finite_logits::FiniteLogits;
use mist_token_sampler::row_sampling_mode::RowSamplingMode;
use mist_token_sampler::sampled_token_logit::SampledTokenLogit;
use mist_token_sampler::token_logit::TokenLogit;
use mist_token_sampler::token_sampler::TokenSampler;
use mist_token_sampler::top_k_top_p_spec::TopKTopPSpec;
use mist_token_sampler_top_k_top_p::top_k_top_p_parameters::TopKTopPParameters;
use mist_token_sampler_top_k_top_p::top_k_top_p_sampler::TopKTopPSampler;

fn alloc_bytes(device: &CudaDevice, bytes: &[u8]) -> Result<CudaDeviceAllocation, Box<dyn Error>> {
    let allocation = device.allocate_memory(bytes.len().max(16))?;
    device.copy_to_device(&allocation, 0, bytes)?;
    Ok(allocation)
}

fn encode_f32s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|val| val.to_le_bytes()).collect()
}

fn encode_u32s(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|val| val.to_le_bytes()).collect()
}

fn encode_configs(configs: &[RowSamplingConfig]) -> Vec<u8> {
    configs
        .iter()
        .flat_map(|config| config.to_le_bytes())
        .collect()
}

fn full_bitmask(vocab_size: usize) -> Vec<u32> {
    let word_count = vocab_size.div_ceil(32);
    let mut words = vec![u32::MAX; word_count];
    let remainder = vocab_size % 32;
    if remainder != 0
        && let Some(last) = words.last_mut()
    {
        *last = (1_u32 << remainder).saturating_sub(1);
    }
    words
}

fn deterministic_logit(seed: usize) -> f32 {
    let seed_u64 = u64::try_from(seed).unwrap_or(0);
    let mixed = seed_u64
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bucket = u16::try_from((mixed >> 40) & 0xFFF).unwrap_or(0);
    (f32::from(bucket) / 512.0_f32) - 4.0_f32
}

fn run_gpu_sampling(
    device: &CudaDevice,
    stream: &CudaStream,
    kernels: &LogitSamplingKernels,
    &SamplingBatchInputs {
        vocab_size,
        logit_rows,
        vocab_bits,
        row_masks,
        disallowed_ids,
        configs,
    }: &SamplingBatchInputs<'_>,
) -> Result<Vec<SampledTokenLogit>, Box<dyn Error>> {
    let row_count = configs.len();
    let logits_buf = alloc_bytes(device, &encode_f32s(logit_rows))?;
    let vocab_buf = alloc_bytes(device, &encode_u32s(vocab_bits))?;
    let mask_buf = alloc_bytes(device, &encode_u32s(row_masks))?;
    let disallowed_buf = alloc_bytes(device, &encode_u32s(disallowed_ids))?;
    let config_buf = alloc_bytes(device, &encode_configs(configs))?;
    let out_bytes_len = row_count.saturating_mul(SAMPLED_LOGIT_RECORD_BYTE_COUNT);
    let partials_bytes_len = row_count
        .saturating_mul(SAMPLING_PASS1_MAX_SPLIT_COUNT as usize)
        .saturating_mul(PASS1_PARTIAL_BYTE_COUNT);
    let partials_buf = device.allocate_memory(partials_bytes_len.max(16))?;
    let out_buf = device.allocate_memory(out_bytes_len)?;

    kernels.enqueue_on_stream(
        device,
        stream,
        SampleLogitRows {
            logit_rows: logits_buf.region,
            vocabulary_token_bits: vocab_buf.region,
            row_allowed_bitmasks: mask_buf.region,
            row_disallowed_token_ids: disallowed_buf.region,
            row_configs: config_buf.region,
            pass1_partials: partials_buf.region,
            row_count: NonZeroU32::new(u32::try_from(row_count)?).ok_or("zero row count")?,
            logit_row_width: NonZeroU32::new(u32::try_from(vocab_size)?)
                .ok_or("zero vocab size")?,
            sampled_records: out_buf.region,
        },
    )?;
    stream.synchronize(device)?;

    let mut host_out = vec![0_u8; out_bytes_len];
    device.copy_from_device(&out_buf, 0, &mut host_out)?;
    let decoded = SampledLogitRecordDecoder::decoded_rows(&host_out)?;

    for alloc in [
        out_buf,
        partials_buf,
        config_buf,
        disallowed_buf,
        mask_buf,
        vocab_buf,
        logits_buf,
    ] {
        device.free_memory(alloc)?;
    }

    Ok(decoded)
}

fn cpu_sample_row(
    row: &[f32],
    spec: TopKTopPSpec,
    sequence_position: u32,
) -> Result<SampledTokenLogit, Box<dyn Error>> {
    let sampler = TopKTopPSampler::new(TopKTopPParameters {
        temperature: spec.temperature(),
        top_k: spec.top_k(),
        top_p: spec.top_p(),
        seed: spec.seed(),
    })?;
    let finite = FiniteLogits::new(row.iter().map(|&val| f64::from(val)).collect())?;
    Ok(SampledTokenLogit::Sampled(
        sampler.sample(&finite, sequence_position),
    ))
}

fn build_masked_greedy_batch(vocab_size: usize) -> MaskedGreedyBatch {
    let words_per_row = vocab_size.div_ceil(32);
    let mut row0 = vec![0.0_f32; vocab_size];
    if let Some(slot) = row0.get_mut(7) {
        *slot = 5.0;
    }
    if let Some(slot) = row0.get_mut(11) {
        *slot = 5.0;
    }

    let mut row1 = vec![1.0_f32; vocab_size];
    if let Some(slot) = row1.get_mut(3) {
        *slot = f32::NAN;
    }

    let row2 = vec![2.0_f32; vocab_size];
    let mut row3: Vec<f32> = (0..vocab_size)
        .map(|idx| f32::from(u16::try_from(idx).unwrap_or(0)))
        .collect();
    if let Some(slot) = row3.get_mut(127) {
        *slot = 200.0;
    }

    let mut all_logits = Vec::new();
    all_logits.extend_from_slice(&row0);
    all_logits.extend_from_slice(&row1);
    all_logits.extend_from_slice(&row2);
    all_logits.extend_from_slice(&row3);

    let mut row_masks = vec![u32::MAX; 4_usize.saturating_mul(words_per_row)];
    if let Some(mask1) = row_masks.get_mut(words_per_row..words_per_row.saturating_mul(2)) {
        mask1.fill(0);
    }
    if let Some(mask2) =
        row_masks.get_mut(words_per_row.saturating_mul(2)..words_per_row.saturating_mul(3))
    {
        mask2.fill(0);
    }

    let mut disallowed_ids: Vec<u32> = vec![7];
    let large_offset = u32::try_from(disallowed_ids.len()).unwrap_or(0);
    for token_id in 60_u32..128_u32 {
        disallowed_ids.push(token_id);
    }

    let configs = vec![
        RowSamplingConfig {
            mode: RowSamplingMode::Greedy,
            sequence_position: 0,
            has_allowed_bitmask: false,
            disallowed_offset: 0,
            disallowed_count: 1,
            speculative_draft_token_id: None,
        },
        RowSamplingConfig {
            mode: RowSamplingMode::Greedy,
            sequence_position: 0,
            has_allowed_bitmask: true,
            disallowed_offset: 0,
            disallowed_count: 0,
            speculative_draft_token_id: None,
        },
        RowSamplingConfig {
            mode: RowSamplingMode::Greedy,
            sequence_position: 0,
            has_allowed_bitmask: true,
            disallowed_offset: 0,
            disallowed_count: 0,
            speculative_draft_token_id: None,
        },
        RowSamplingConfig {
            mode: RowSamplingMode::Greedy,
            sequence_position: 0,
            has_allowed_bitmask: false,
            disallowed_offset: large_offset,
            disallowed_count: 68,
            speculative_draft_token_id: None,
        },
    ];

    MaskedGreedyBatch {
        all_logits,
        row_masks,
        disallowed_ids,
        configs,
    }
}

struct SamplingBatchInputs<'batch> {
    vocab_size: usize,
    logit_rows: &'batch [f32],
    vocab_bits: &'batch [u32],
    row_masks: &'batch [u32],
    disallowed_ids: &'batch [u32],
    configs: &'batch [RowSamplingConfig],
}

struct MaskedGreedyBatch {
    all_logits: Vec<f32>,
    row_masks: Vec<u32>,
    disallowed_ids: Vec<u32>,
    configs: Vec<RowSamplingConfig>,
}

#[test]
fn greedy_masks_disallowed_lists_non_finite_and_buffer_validation() -> Result<(), Box<dyn Error>> {
    let device = CudaDevice::open_only_visible()?;
    let stream = CudaStream::new(&device)?;
    let kernels = LogitSamplingKernels::load(&device)?;
    let vocab_size = 128_usize;
    let vocab_bits = full_bitmask(vocab_size);
    let batch = build_masked_greedy_batch(vocab_size);

    let results = run_gpu_sampling(
        &device,
        &stream,
        &kernels,
        &SamplingBatchInputs {
            vocab_size,
            logit_rows: &batch.all_logits,
            vocab_bits: &vocab_bits,
            row_masks: &batch.row_masks,
            disallowed_ids: &batch.disallowed_ids,
            configs: &batch.configs,
        },
    )?;

    let expected = vec![
        SampledTokenLogit::Sampled(TokenLogit {
            token_id: 11,
            logit: 5.0,
        }),
        SampledTokenLogit::NonFinite {
            lowest_non_finite_token_id: 3,
        },
        SampledTokenLogit::NoAllowedTokenId,
        SampledTokenLogit::Sampled(TokenLogit {
            token_id: 59,
            logit: 59.0,
        }),
    ];
    if results != expected {
        return Err(format!(
            "unexpected masked greedy results: got {results:?}, expected {expected:?}"
        )
        .into());
    }

    let tiny = device.allocate_memory(4)?;
    let rejected = kernels.enqueue_on_stream(
        &device,
        &stream,
        SampleLogitRows {
            logit_rows: tiny.region,
            vocabulary_token_bits: tiny.region,
            row_allowed_bitmasks: tiny.region,
            row_disallowed_token_ids: tiny.region,
            row_configs: tiny.region,
            pass1_partials: tiny.region,
            row_count: NonZeroU32::MIN,
            logit_row_width: NonZeroU32::new(128).ok_or("invalid width")?,
            sampled_records: tiny.region,
        },
    );
    if !matches!(
        rejected,
        Err(LogitSamplingKernelsError::BufferArgumentRejected(_))
    ) {
        return Err("undersized buffers must be rejected".into());
    }

    device.free_memory(tiny)?;
    stream.destroy(&device)?;
    kernels.unload(&device)?;
    device.close()?;
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}

#[test]
fn gpu_speculative_verification_matches_cpu_for_greedy_small_k_and_large_k()
-> Result<(), Box<dyn Error>> {
    let device = CudaDevice::open_only_visible()?;
    let stream = CudaStream::new(&device)?;
    let kernels = LogitSamplingKernels::load(&device)?;
    let vocab_size = 1_024_usize;
    let words_per_row = vocab_size.div_ceil(32);
    let vocab_bits = vec![u32::MAX; words_per_row];

    let row_logits: Vec<f32> = (0..vocab_size)
        .map(|tok| deterministic_logit(tok.saturating_add(77)))
        .collect();
    let finite_f64: Vec<f64> = row_logits.iter().map(|&val| f64::from(val)).collect();
    let finite = FiniteLogits::new(finite_f64)?;
    let best_token = finite.highest().token_id;
    let other_token = best_token.saturating_add(1) % u32::try_from(vocab_size).unwrap_or(1);

    let small_spec =
        TopKTopPSpec::new(0.8, NonZeroU32::new(64).ok_or("k")?, 0.9, 101).ok_or("small spec")?;
    let large_spec = TopKTopPSpec::new(0.9, NonZeroU32::new(1_024).ok_or("k")?, 0.92, 202)
        .ok_or("large spec")?;

    let mut all_logits = Vec::new();
    let mut configs = Vec::new();
    let mut expected = Vec::new();

    for (mode, pos, draft_id) in [
        (RowSamplingMode::Greedy, 0_u32, best_token),
        (RowSamplingMode::Greedy, 1_u32, other_token),
        (RowSamplingMode::TopKTopP(small_spec), 2_u32, best_token),
        (RowSamplingMode::TopKTopP(small_spec), 3_u32, other_token),
        (RowSamplingMode::TopKTopP(large_spec), 4_u32, best_token),
        (RowSamplingMode::TopKTopP(large_spec), 5_u32, other_token),
    ] {
        all_logits.extend_from_slice(&row_logits);
        configs.push(RowSamplingConfig {
            mode,
            sequence_position: pos,
            has_allowed_bitmask: false,
            disallowed_offset: 0,
            disallowed_count: 0,
            speculative_draft_token_id: Some(draft_id),
        });
        let cpu_outcome = match mode {
            RowSamplingMode::Greedy => {
                let best = finite.highest();
                if best.token_id == draft_id {
                    SampledTokenLogit::AcceptedDraft(best)
                } else {
                    SampledTokenLogit::Sampled(best)
                }
            }
            RowSamplingMode::TopKTopP(spec) => {
                SpeculativeVerifier::verify_point_mass_stochastic_row(&finite, spec, pos, draft_id)
            }
        };
        expected.push(cpu_outcome);
    }

    let row_masks = vec![0_u32; configs.len().saturating_mul(words_per_row)];
    let disallowed_ids = vec![0_u32];
    let gpu_results = run_gpu_sampling(
        &device,
        &stream,
        &kernels,
        &SamplingBatchInputs {
            vocab_size,
            logit_rows: &all_logits,
            vocab_bits: &vocab_bits,
            row_masks: &row_masks,
            disallowed_ids: &disallowed_ids,
            configs: &configs,
        },
    )?;

    if gpu_results != expected {
        return Err(format!(
            "GPU vs CPU speculative verification mismatch:\n  gpu: {gpu_results:?}\n  cpu: {expected:?}"
        )
        .into());
    }

    stream.destroy(&device)?;
    kernels.unload(&device)?;
    device.close()?;
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}

#[test]
fn gpu_philox_top_k_top_p_matches_cpu_across_small_and_large_k_and_edge_temperatures()
-> Result<(), Box<dyn Error>> {
    let device = CudaDevice::open_only_visible()?;
    let stream = CudaStream::new(&device)?;
    let kernels = LogitSamplingKernels::load(&device)?;

    let vocab_size = 2048_usize;
    let words_per_row = vocab_size.div_ceil(32);
    let vocab_bits = full_bitmask(vocab_size);

    let cases: [(f64, u32, f64, u64, u32, bool); 8] = [
        (0.7, 1, 0.9, 42, 0, false),
        (0.7, 16, 0.9, 42, 3, false),
        (1.5, 64, 0.95, 99, 11, false),
        (1e-308, 32, 0.9, 7, 5, false),
        (0.7, 2048, 0.9, 1234, 17, false),
        (1.5, 1024, 0.85, 5678, 29, false),
        (1.0, 2048, 1.0, 777, 13, true),
        (1e-308, 2048, 1.0, 888, 19, true),
    ];

    let mut all_logits = Vec::with_capacity(cases.len().saturating_mul(vocab_size));
    let mut configs = Vec::with_capacity(cases.len());
    let mut expected = Vec::with_capacity(cases.len());

    for (case_idx, &(temp, top_k, top_p, seed, pos, all_equal)) in cases.iter().enumerate() {
        let row: Vec<f32> = if all_equal {
            vec![0.25_f32; vocab_size]
        } else {
            (0..vocab_size)
                .map(|tok| deterministic_logit(case_idx.saturating_mul(10_000).saturating_add(tok)))
                .collect()
        };
        let top_k_nz = NonZeroU32::new(top_k).ok_or("zero top_k")?;
        let spec =
            TopKTopPSpec::new(temp, top_k_nz, top_p, seed).ok_or("test spec must be valid")?;
        expected.push(cpu_sample_row(&row, spec, pos)?);
        all_logits.extend_from_slice(&row);
        configs.push(RowSamplingConfig {
            mode: RowSamplingMode::TopKTopP(spec),
            sequence_position: pos,
            has_allowed_bitmask: false,
            disallowed_offset: 0,
            disallowed_count: 0,
            speculative_draft_token_id: None,
        });
    }

    let row_masks = vec![0_u32; cases.len().saturating_mul(words_per_row)];
    let disallowed_ids = vec![0_u32];
    let gpu_results = run_gpu_sampling(
        &device,
        &stream,
        &kernels,
        &SamplingBatchInputs {
            vocab_size,
            logit_rows: &all_logits,
            vocab_bits: &vocab_bits,
            row_masks: &row_masks,
            disallowed_ids: &disallowed_ids,
            configs: &configs,
        },
    )?;

    if gpu_results != expected {
        return Err(format!(
            "GPU vs CPU TopKTopP mismatch:\n  gpu: {gpu_results:?}\n  cpu: {expected:?}"
        )
        .into());
    }

    stream.destroy(&device)?;
    kernels.unload(&device)?;
    device.close()?;
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}

#[test]
fn gpu_split_pass1_sampling_matches_cpu_on_large_vocab_with_disallowed_tokens()
-> Result<(), Box<dyn Error>> {
    let device = CudaDevice::open_only_visible()?;
    let stream = CudaStream::new(&device)?;
    let kernels = LogitSamplingKernels::load(&device)?;
    let vocab_size = 16_384_usize;
    let words_per_row = vocab_size.div_ceil(32);
    let vocab_bits = full_bitmask(vocab_size);
    let disallowed_ids: Vec<u32> = vec![16_380, 16_381, 16_382, 16_383];

    let mut row_greedy: Vec<f32> = (0..vocab_size)
        .map(|tok| deterministic_logit(tok.saturating_add(11)))
        .collect();
    if let Some(slot) = row_greedy.get_mut(16_383) {
        *slot = 50.0;
    }
    if let Some(slot) = row_greedy.get_mut(12_345) {
        *slot = 40.0;
    }

    let row_sampled: Vec<f32> = (0..vocab_size)
        .map(|tok| deterministic_logit(tok.saturating_add(29)))
        .collect();
    let spec = TopKTopPSpec::new(0.8, NonZeroU32::new(64).ok_or("zero k")?, 0.9, 1337)
        .ok_or("invalid spec")?;
    let expected_sampled = cpu_sample_row(&row_sampled, spec, 9)?;

    let mut row_nan = vec![0.0_f32; vocab_size];
    if let Some(slot) = row_nan.get_mut(9_001) {
        *slot = f32::NAN;
    }

    let mut all_logits = Vec::with_capacity(vocab_size.saturating_mul(3));
    all_logits.extend_from_slice(&row_greedy);
    all_logits.extend_from_slice(&row_sampled);
    all_logits.extend_from_slice(&row_nan);

    let configs = vec![
        RowSamplingConfig {
            mode: RowSamplingMode::Greedy,
            sequence_position: 0,
            has_allowed_bitmask: false,
            disallowed_offset: 0,
            disallowed_count: u32::try_from(disallowed_ids.len())?,
            speculative_draft_token_id: None,
        },
        RowSamplingConfig {
            mode: RowSamplingMode::TopKTopP(spec),
            sequence_position: 9,
            has_allowed_bitmask: false,
            disallowed_offset: 0,
            disallowed_count: 0,
            speculative_draft_token_id: None,
        },
        RowSamplingConfig {
            mode: RowSamplingMode::Greedy,
            sequence_position: 0,
            has_allowed_bitmask: false,
            disallowed_offset: 0,
            disallowed_count: 0,
            speculative_draft_token_id: None,
        },
    ];
    let row_masks = vec![0_u32; configs.len().saturating_mul(words_per_row)];
    let results = run_gpu_sampling(
        &device,
        &stream,
        &kernels,
        &SamplingBatchInputs {
            vocab_size,
            logit_rows: &all_logits,
            vocab_bits: &vocab_bits,
            row_masks: &row_masks,
            disallowed_ids: &disallowed_ids,
            configs: &configs,
        },
    )?;

    let expected = vec![
        SampledTokenLogit::Sampled(TokenLogit {
            token_id: 12_345,
            logit: 40.0,
        }),
        expected_sampled,
        SampledTokenLogit::NonFinite {
            lowest_non_finite_token_id: 9_001,
        },
    ];
    if results != expected {
        return Err(
            format!("split pass1 mismatch:\n  gpu: {results:?}\n  expected: {expected:?}").into(),
        );
    }

    stream.destroy(&device)?;
    kernels.unload(&device)?;
    device.close()?;
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}

#[test]
fn gpu_fast_one_pass_top32_split_matches_cpu_including_ties() -> Result<(), Box<dyn Error>> {
    let device = CudaDevice::open_only_visible()?;
    let stream = CudaStream::new(&device)?;
    let kernels = LogitSamplingKernels::load(&device)?;

    let split_vocab_size = 16_384_usize;
    let split_words = split_vocab_size.div_ceil(32);
    let split_vocab_bits = full_bitmask(split_vocab_size);
    let spec_k20 = TopKTopPSpec::new(0.6, NonZeroU32::new(20).ok_or("k")?, 0.95, 4242)
        .ok_or("invalid k20 spec")?;
    let spec_k32 = TopKTopPSpec::new(0.8, NonZeroU32::new(32).ok_or("k")?, 0.9, 9876)
        .ok_or("invalid k32 spec")?;

    let mut row_skewed: Vec<f32> = (0..split_vocab_size)
        .map(|tok| deterministic_logit(tok.saturating_add(503)))
        .collect();
    for offset in 0..40_usize {
        if let Some(slot) = row_skewed.get_mut(128_usize.saturating_add(offset)) {
            *slot = 25.0_f32;
        }
    }
    let row_ties = vec![1.5_f32; split_vocab_size];

    let mut split_logits = Vec::with_capacity(split_vocab_size.saturating_mul(2));
    split_logits.extend_from_slice(&row_skewed);
    split_logits.extend_from_slice(&row_ties);
    let split_configs = vec![
        RowSamplingConfig {
            mode: RowSamplingMode::TopKTopP(spec_k20),
            sequence_position: 17,
            has_allowed_bitmask: false,
            disallowed_offset: 0,
            disallowed_count: 0,
            speculative_draft_token_id: None,
        },
        RowSamplingConfig {
            mode: RowSamplingMode::TopKTopP(spec_k32),
            sequence_position: 23,
            has_allowed_bitmask: false,
            disallowed_offset: 0,
            disallowed_count: 0,
            speculative_draft_token_id: None,
        },
    ];
    let split_expected = vec![
        cpu_sample_row(&row_skewed, spec_k20, 17)?,
        cpu_sample_row(&row_ties, spec_k32, 23)?,
    ];
    let split_masks = vec![0_u32; split_configs.len().saturating_mul(split_words)];
    let disallowed_ids = vec![0_u32];
    let split_gpu = run_gpu_sampling(
        &device,
        &stream,
        &kernels,
        &SamplingBatchInputs {
            vocab_size: split_vocab_size,
            logit_rows: &split_logits,
            vocab_bits: &split_vocab_bits,
            row_masks: &split_masks,
            disallowed_ids: &disallowed_ids,
            configs: &split_configs,
        },
    )?;
    if split_gpu != split_expected {
        return Err(format!(
            "split fast top32 mismatch:\n  gpu: {split_gpu:?}\n  cpu: {split_expected:?}"
        )
        .into());
    }

    stream.destroy(&device)?;
    kernels.unload(&device)?;
    device.close()?;
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}

#[test]
fn gpu_fast_one_pass_top32_unaligned_batch_matches_cpu() -> Result<(), Box<dyn Error>> {
    let device = CudaDevice::open_only_visible()?;
    let stream = CudaStream::new(&device)?;
    let kernels = LogitSamplingKernels::load(&device)?;

    let spec_k20 = TopKTopPSpec::new(0.6, NonZeroU32::new(20).ok_or("k")?, 0.95, 4242)
        .ok_or("invalid k20 spec")?;
    let odd_vocab_size = 517_usize;
    let odd_words = odd_vocab_size.div_ceil(32);
    let odd_vocab_bits = full_bitmask(odd_vocab_size);
    let batch_rows = 20_usize;
    let mut batch_logits = Vec::with_capacity(batch_rows.saturating_mul(odd_vocab_size));
    let mut batch_configs = Vec::with_capacity(batch_rows);
    let mut batch_expected = Vec::with_capacity(batch_rows);
    for row_idx in 0..batch_rows {
        let row: Vec<f32> = (0..odd_vocab_size)
            .map(|tok| deterministic_logit(row_idx.saturating_mul(997).saturating_add(tok)))
            .collect();
        let pos = u32::try_from(row_idx)?;
        batch_expected.push(cpu_sample_row(&row, spec_k20, pos)?);
        batch_logits.extend_from_slice(&row);
        batch_configs.push(RowSamplingConfig {
            mode: RowSamplingMode::TopKTopP(spec_k20),
            sequence_position: pos,
            has_allowed_bitmask: false,
            disallowed_offset: 0,
            disallowed_count: 0,
            speculative_draft_token_id: None,
        });
    }
    let batch_masks = vec![0_u32; batch_rows.saturating_mul(odd_words)];
    let disallowed_ids = vec![0_u32];
    let batch_gpu = run_gpu_sampling(
        &device,
        &stream,
        &kernels,
        &SamplingBatchInputs {
            vocab_size: odd_vocab_size,
            logit_rows: &batch_logits,
            vocab_bits: &odd_vocab_bits,
            row_masks: &batch_masks,
            disallowed_ids: &disallowed_ids,
            configs: &batch_configs,
        },
    )?;
    if batch_gpu != batch_expected {
        return Err(format!(
            "unaligned fast top32 mismatch:\n  gpu: {batch_gpu:?}\n  cpu: {batch_expected:?}"
        )
        .into());
    }

    stream.destroy(&device)?;
    kernels.unload(&device)?;
    device.close()?;
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}
