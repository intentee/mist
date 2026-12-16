use std::error::Error;
use std::num::NonZeroU32;

use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::bf16_rounding::Bf16Rounding;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_qwen4_hyper_connection_kernels::expand_hyper_streams::ExpandHyperStreams;
use mist_cuda_qwen4_hyper_connection_kernels::grouped_zero_centered_rms_norm_rows::GroupedZeroCenteredRmsNormRows;
use mist_cuda_qwen4_hyper_connection_kernels::hyper_mix_down_silu::HyperMixDownSilu;
use mist_cuda_qwen4_hyper_connection_kernels::hyper_stream_inject::HyperStreamInject;
use mist_cuda_qwen4_hyper_connection_kernels::hyper_stream_mix::HyperStreamMix;
use mist_cuda_qwen4_hyper_connection_kernels::hyper_stream_mix_from_logits::HyperStreamMixFromLogits;
use mist_cuda_qwen4_hyper_connection_kernels::qwen4_hyper_connection_kernels::Qwen4HyperConnectionKernels;
use mist_cuda_qwen4_hyper_connection_kernels::qwen4_hyper_connection_launch::Qwen4HyperConnectionLaunch;
use mist_cuda_qwen4_hyper_connection_kernels::scale_silu_rows::ScaleSiluRows;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_f64_vector_math::sigmoid::sigmoid;

fn reference_grouped_rms_norm(
    expanded: &[f64],
    weight_rounded: &[f64],
    tokens: usize,
    groups: usize,
    group_size: usize,
) -> Vec<f64> {
    let mut output = Vec::with_capacity(expanded.len());
    for token in 0..tokens {
        for group in 0..groups {
            let base = token
                .saturating_mul(groups)
                .saturating_add(group)
                .saturating_mul(group_size);
            let slice = expanded
                .get(base..base.saturating_add(group_size))
                .unwrap_or(&[]);
            let mean_sq = slice.iter().map(|val| val * val).sum::<f64>()
                / f64::from(u32::try_from(group_size).unwrap_or(1));
            let inv_rms = 1.0_f64 / (mean_sq + 1e-6_f64).sqrt();
            for col in 0..group_size {
                let element = slice.get(col).copied().unwrap_or(0.0_f64);
                let weight_val = weight_rounded
                    .get(group.saturating_mul(group_size).saturating_add(col))
                    .copied()
                    .unwrap_or(0.0_f64);
                output.push(element * inv_rms * (1.0_f64 + weight_val));
            }
        }
    }
    output
}

fn reference_hyper_mix(
    mix_logits: &[f64],
    normed: &[f64],
    tokens: usize,
    streams: usize,
    hidden: usize,
) -> Vec<f64> {
    let mut output = Vec::with_capacity(tokens.saturating_mul(hidden));
    for token in 0..tokens {
        for col in 0..hidden {
            let mut sum = 0.0_f64;
            for stream_index in 0..streams {
                let offset = token
                    .saturating_mul(streams)
                    .saturating_add(stream_index)
                    .saturating_mul(hidden)
                    .saturating_add(col);
                let logit = mix_logits.get(offset).copied().unwrap_or(0.0_f64);
                let value = normed.get(offset).copied().unwrap_or(0.0_f64);
                sum = sigmoid(logit).mul_add(value, sum);
            }
            output.push(sum / f64::from(u32::try_from(streams).unwrap_or(1)));
        }
    }
    output
}

fn reference_hyper_inject(
    normed: &[f64],
    block_output: &[f64],
    inject_logits: &[f64],
    tokens: usize,
    streams: usize,
    hidden: usize,
) -> Vec<f64> {
    let stream_divisor = f64::from(u32::try_from(streams).unwrap_or(1));
    let mut output = Vec::with_capacity(tokens.saturating_mul(streams).saturating_mul(hidden));
    for token in 0..tokens {
        for stream_index in 0..streams {
            let logit_index = token.saturating_mul(streams).saturating_add(stream_index);
            let logit = inject_logits.get(logit_index).copied().unwrap_or(0.0_f64);
            let weight = 2.0_f64 * sigmoid(logit / stream_divisor);
            for col in 0..hidden {
                let offset = logit_index.saturating_mul(hidden).saturating_add(col);
                let base = normed.get(offset).copied().unwrap_or(0.0_f64);
                let block_val = block_output
                    .get(token.saturating_mul(hidden).saturating_add(col))
                    .copied()
                    .unwrap_or(0.0_f64);
                output.push(block_val.mul_add(weight, base));
            }
        }
    }
    output
}

fn run_expand_and_norm(
    device: &CudaDevice,
    stream: &CudaStream,
    kernels: &Qwen4HyperConnectionKernels,
    input: &CudaDeviceRegion,
    weight: &CudaDeviceRegion,
    tokens: NonZeroU32,
) -> Result<ExpandAndNormOutput, Box<dyn Error>> {
    let mem = KernelCaseDeviceMemory { device };
    let streams = NonZeroU32::new(4).ok_or("zero streams")?;
    let hidden = NonZeroU32::new(16).ok_or("zero hidden")?;
    let stream_bytes = usize::try_from(tokens.get())?
        .saturating_mul(4)
        .saturating_mul(16)
        .saturating_mul(2);
    let expanded_dev = mem.allocated(stream_bytes)?;
    let normed_dev = mem.allocated(stream_bytes)?;

    kernels.launch_on_stream(
        device,
        stream,
        &Qwen4HyperConnectionLaunch::ExpandHyperStreams(ExpandHyperStreams {
            input_rows: *input,
            stream_count: streams,
            hidden_size: hidden,
            token_count: tokens,
            output_rows: *expanded_dev,
        }),
        DependentLaunch::AtCompletion,
    )?;
    kernels.launch_on_stream(
        device,
        stream,
        &Qwen4HyperConnectionLaunch::GroupedZeroCenteredRmsNormRows(
            GroupedZeroCenteredRmsNormRows {
                input_rows: *expanded_dev,
                unit_offset_weight: *weight,
                epsilon: 1e-6_f64,
                group_count: streams,
                group_size: hidden,
                token_count: tokens,
                output_rows: *normed_dev,
            },
        ),
        DependentLaunch::AtCompletion,
    )?;
    stream.synchronize(device)?;

    let expanded = mem.downloaded(&expanded_dev, &Bf16Dtype)?;
    let normed = mem.downloaded(&normed_dev, &Bf16Dtype)?;
    device.free_memory(normed_dev)?;
    device.free_memory(expanded_dev)?;
    Ok(ExpandAndNormOutput { expanded, normed })
}

fn assert_max_diff_below(actual: &[f64], expected: &[f64], bound: f64) {
    let diff = actual
        .iter()
        .zip(expected.iter())
        .map(|(&act, &exp)| (act - exp).abs())
        .fold(0.0_f64, f64::max);
    assert!(diff < bound, "max_diff={diff}, bound={bound}");
}

fn reference_matmul_row_major(
    input: &[f64],
    weight: &[f64],
    rows: usize,
    in_cols: usize,
    out_cols: usize,
) -> Vec<f64> {
    let mut output = Vec::with_capacity(rows.saturating_mul(out_cols));
    for row in 0..rows {
        let row_slice = input
            .get(row.saturating_mul(in_cols)..row.saturating_add(1).saturating_mul(in_cols))
            .unwrap_or(&[]);
        for out_col in 0..out_cols {
            let weight_slice = weight
                .get(
                    out_col.saturating_mul(in_cols)
                        ..out_col.saturating_add(1).saturating_mul(in_cols),
                )
                .unwrap_or(&[]);
            let dot = row_slice
                .iter()
                .zip(weight_slice.iter())
                .map(|(&lhs, &rhs)| lhs * rhs)
                .sum::<f64>();
            output.push(dot);
        }
    }
    output
}

fn build_hc_test_inputs() -> HcTestInputs {
    let seq = |len: u16, modulo: u16, bias: f32, scale: f32| -> Vec<f32> {
        (0_u16..len)
            .map(|index| (f32::from(index.checked_rem(modulo).unwrap_or(0)) - bias) * scale)
            .collect()
    };
    HcTestInputs {
        normed: seq(64, 5, 2.0, 0.25),
        mix_down_weight: seq(128, 9, 4.0, 0.12),
        mix_up_weight: seq(128, 7, 3.0, 0.15),
        inject_weight: seq(128, 11, 5.0, 0.08),
    }
}

fn assert_hc_outputs_match_reference(
    HcTestInputs {
        normed,
        mix_down_weight,
        mix_up_weight,
        inject_weight,
    }: &HcTestInputs,
    silu_actual: &[f64],
    mixed_actual: &[f64],
    hyper_out_actual: &[f64],
) {
    let normed_rounded = Bf16Rounding::rounded_values(normed).unwrap_or_default();
    let down_expected = reference_matmul_row_major(
        &normed_rounded,
        &Bf16Rounding::rounded_values(mix_down_weight).unwrap_or_default(),
        2,
        32,
        4,
    );
    let silu_expected: Vec<f64> = down_expected
        .iter()
        .map(|&value| (value * 0.25_f64) * sigmoid(value * 0.25_f64))
        .collect();
    assert_max_diff_below(silu_actual, &silu_expected, 2e-2_f64);

    let mix_logits_expected = reference_matmul_row_major(
        silu_actual,
        &Bf16Rounding::rounded_values(mix_up_weight).unwrap_or_default(),
        2,
        4,
        32,
    );
    assert_max_diff_below(
        mixed_actual,
        &reference_hyper_mix(&mix_logits_expected, &normed_rounded, 2, 4, 8),
        2e-2_f64,
    );
    let inject_logits_expected = reference_matmul_row_major(
        &normed_rounded,
        &Bf16Rounding::rounded_values(inject_weight).unwrap_or_default(),
        2,
        32,
        4,
    );
    assert_max_diff_below(
        hyper_out_actual,
        &reference_hyper_inject(
            &normed_rounded,
            mixed_actual,
            &inject_logits_expected,
            2,
            4,
            8,
        ),
        2e-2_f64,
    );
}

struct ExpandAndNormOutput {
    expanded: Vec<f64>,
    normed: Vec<f64>,
}

struct HcTestInputs {
    normed: Vec<f32>,
    mix_down_weight: Vec<f32>,
    mix_up_weight: Vec<f32>,
    inject_weight: Vec<f32>,
}

#[test]
fn expand_and_grouped_rms_norm_match_f64_reference_with_batch_invariance() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };

    let input_host: Vec<f32> = (0_u16..48)
        .map(|index| (f32::from(index % 11) - 5.0_f32) * 0.25_f32)
        .collect();
    let weight_host: Vec<f32> = (0_u16..64)
        .map(|index| (f32::from(index % 7) - 3.0_f32) * 0.1_f32)
        .collect();
    let input_rounded = Bf16Rounding::rounded_values(&input_host).unwrap();
    let weight_rounded = Bf16Rounding::rounded_values(&weight_host).unwrap();

    let input_dev = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&input_host))
        .unwrap();
    let weight_dev = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&weight_host))
        .unwrap();
    let batch_output = run_expand_and_norm(
        device,
        &stream,
        kernels.qwen4_hyper_connection(),
        &input_dev,
        &weight_dev,
        NonZeroU32::new(3).unwrap(),
    )
    .unwrap();

    let expected_expanded: Vec<f64> = (0_usize..3)
        .flat_map(|token| {
            let row = input_rounded.get(token * 16..(token + 1) * 16).unwrap();
            (0_usize..4).flat_map(move |_| row.iter().copied())
        })
        .collect();
    assert_eq!(batch_output.expanded, expected_expanded);

    let expected_normed = reference_grouped_rms_norm(&expected_expanded, &weight_rounded, 3, 4, 16);
    assert_max_diff_below(&batch_output.normed, &expected_normed, 1.5e-2_f64);

    let single_input = mem
        .uploaded(&Bf16Dtype.encode_from_f32(input_host.get(16..32).unwrap()))
        .unwrap();
    let single_output = run_expand_and_norm(
        device,
        &stream,
        kernels.qwen4_hyper_connection(),
        &single_input,
        &weight_dev,
        NonZeroU32::new(1).unwrap(),
    )
    .unwrap();
    assert_eq!(
        single_output.normed.as_slice(),
        batch_output.normed.get(64..128).unwrap()
    );

    for region in [single_input, weight_dev, input_dev] {
        device.free_memory(region).unwrap();
    }
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}

#[test]
fn mix_down_silu_stream_mix_and_stream_inject_match_f64_reference() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };
    let inputs = build_hc_test_inputs();

    let upload = |values: &[f32]| mem.uploaded(&Bf16Dtype.encode_from_f32(values)).unwrap();
    let normed_dev = upload(&inputs.normed);
    let mix_down_weight_dev = upload(&inputs.mix_down_weight);
    let mix_up_weight_dev = upload(&inputs.mix_up_weight);
    let inject_weight_dev = upload(&inputs.inject_weight);
    let silu_dev = mem.allocated(8 * 2).unwrap();
    let mixed_dev = mem.allocated(16 * 2).unwrap();
    let hyper_out_dev = mem.allocated(64 * 2).unwrap();

    for launch in [
        Qwen4HyperConnectionLaunch::HyperMixDownSilu(HyperMixDownSilu {
            normed_streams: *normed_dev,
            mix_down_weight: *mix_down_weight_dev,
            pre_silu_scale: 0.25_f32,
            flattened_stream_width: NonZeroU32::new(32).unwrap(),
            low_rank: NonZeroU32::new(4).unwrap(),
            token_count: NonZeroU32::new(2).unwrap(),
            low_rank_output: *silu_dev,
        }),
        Qwen4HyperConnectionLaunch::HyperStreamMix(HyperStreamMix {
            low_rank_rows: *silu_dev,
            mix_up_weight: *mix_up_weight_dev,
            normed_streams: *normed_dev,
            stream_count: NonZeroU32::new(4).unwrap(),
            hidden_size: NonZeroU32::new(8).unwrap(),
            low_rank: NonZeroU32::new(4).unwrap(),
            token_count: NonZeroU32::new(2).unwrap(),
            mixed_output: *mixed_dev,
        }),
        Qwen4HyperConnectionLaunch::HyperStreamInject(HyperStreamInject {
            input_streams: *normed_dev,
            normed_streams: *normed_dev,
            block_inject_weight: *inject_weight_dev,
            block_output: *mixed_dev,
            stream_count: NonZeroU32::new(4).unwrap(),
            hidden_size: NonZeroU32::new(8).unwrap(),
            token_count: NonZeroU32::new(2).unwrap(),
            output_streams: *hyper_out_dev,
        }),
    ] {
        kernels
            .qwen4_hyper_connection()
            .launch_on_stream(device, &stream, &launch, DependentLaunch::AtCompletion)
            .unwrap();
    }
    stream.synchronize(device).unwrap();

    assert_hc_outputs_match_reference(
        &inputs,
        &mem.downloaded(&silu_dev, &Bf16Dtype).unwrap(),
        &mem.downloaded(&mixed_dev, &Bf16Dtype).unwrap(),
        &mem.downloaded(&hyper_out_dev, &Bf16Dtype).unwrap(),
    );

    for region in [
        hyper_out_dev,
        mixed_dev,
        silu_dev,
        inject_weight_dev,
        mix_up_weight_dev,
        mix_down_weight_dev,
        normed_dev,
    ] {
        device.free_memory(region).unwrap();
    }
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}

#[test]
fn tiled_hyper_mix_down_silu_matches_f64_reference() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };

    let tokens = 128_usize;
    let width = 256_usize;
    let rank = 4_usize;
    let normed_host: Vec<f32> = (0_u32..32_768)
        .map(|index| (f32::from(u16::try_from(index % 29).unwrap()) - 14.0_f32) * 0.05_f32)
        .collect();
    let weight_host: Vec<f32> = (0_u32..1_024)
        .map(|index| (f32::from(u16::try_from(index % 19).unwrap()) - 9.0_f32) * 0.03_f32)
        .collect();

    let normed_bytes = Bf16Dtype.encode_from_f32(&normed_host);
    let weight_bytes = Bf16Dtype.encode_from_f32(&weight_host);
    let normed_dev = mem.uploaded(&normed_bytes).unwrap();
    let weight_dev = mem.uploaded(&weight_bytes).unwrap();
    let out_dev = mem.allocated(tokens * rank * 2).unwrap();

    kernels
        .qwen4_hyper_connection()
        .launch_on_stream(
            device,
            &stream,
            &Qwen4HyperConnectionLaunch::HyperMixDownSilu(HyperMixDownSilu {
                normed_streams: *normed_dev,
                mix_down_weight: *weight_dev,
                pre_silu_scale: 0.25_f32,
                flattened_stream_width: NonZeroU32::new(256).unwrap(),
                low_rank: NonZeroU32::new(4).unwrap(),
                token_count: NonZeroU32::new(128).unwrap(),
                low_rank_output: *out_dev,
            }),
            DependentLaunch::AtCompletion,
        )
        .unwrap();
    stream.synchronize(device).unwrap();

    let actual = mem.downloaded(&out_dev, &Bf16Dtype).unwrap();
    let normed_q = Bf16Dtype.decode_to_f64(&normed_bytes).unwrap();
    let weight_q = Bf16Dtype.decode_to_f64(&weight_bytes).unwrap();
    for (token_idx, (actual_row, input_row)) in actual
        .chunks_exact(rank)
        .zip(normed_q.chunks_exact(width))
        .enumerate()
    {
        for (rank_idx, (&actual_val, weight_row)) in actual_row
            .iter()
            .zip(weight_q.chunks_exact(width))
            .enumerate()
        {
            let dot: f64 = input_row
                .iter()
                .zip(weight_row)
                .map(|(&lhs, &rhs)| lhs * rhs)
                .sum();
            let scaled = dot * 0.25_f64;
            let expected = scaled / (1.0 + (-scaled).exp());
            let diff = (actual_val - expected).abs();
            assert!(
                diff <= 2e-2,
                "tiled mix_down_silu mismatch at ({token_idx},{rank_idx}): actual={actual_val} expected={expected} diff={diff}"
            );
        }
    }

    for region in [out_dev, weight_dev, normed_dev] {
        device.free_memory(region).unwrap();
    }
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}

#[test]
fn qwen4_35b_scale_grouped_rms_norm_matches_f64_reference() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };

    let rms_input: Vec<f32> = (0_u32..4_096)
        .map(|idx| (f32::from(u16::try_from(idx % 23).unwrap()) - 11.0_f32) * 0.1_f32)
        .collect();
    let rms_weight: Vec<f32> = (0_u32..4_096)
        .map(|idx| (f32::from(u16::try_from(idx % 17).unwrap()) - 8.0_f32) * 0.05_f32)
        .collect();
    let rms_in_dev = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&rms_input))
        .unwrap();
    let rms_w_dev = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&rms_weight))
        .unwrap();
    let rms_out_dev = mem.allocated(4_096 * 2).unwrap();
    kernels
        .qwen4_hyper_connection()
        .launch_on_stream(
            device,
            &stream,
            &Qwen4HyperConnectionLaunch::GroupedZeroCenteredRmsNormRows(
                GroupedZeroCenteredRmsNormRows {
                    input_rows: *rms_in_dev,
                    unit_offset_weight: *rms_w_dev,
                    epsilon: 1e-6_f64,
                    group_count: NonZeroU32::new(2).unwrap(),
                    group_size: NonZeroU32::new(2_048).unwrap(),
                    token_count: NonZeroU32::new(1).unwrap(),
                    output_rows: *rms_out_dev,
                },
            ),
            DependentLaunch::AtCompletion,
        )
        .unwrap();
    stream.synchronize(device).unwrap();

    let rms_actual = mem.downloaded(&rms_out_dev, &Bf16Dtype).unwrap();
    let rms_expected = reference_grouped_rms_norm(
        &Bf16Rounding::rounded_values(&rms_input).unwrap(),
        &Bf16Rounding::rounded_values(&rms_weight).unwrap(),
        1,
        2,
        2_048,
    );
    for (idx, (&actual_val, &expected_val)) in
        rms_actual.iter().zip(rms_expected.iter()).enumerate()
    {
        let one_bf16_ulp = (expected_val.abs() / 128.0_f64).max(1e-6_f64);
        let diff = (actual_val - expected_val).abs();
        assert!(
            diff <= one_bf16_ulp,
            "grouped_rms_norm diverged by >1 BF16 ULP at index {idx}: actual={actual_val} expected={expected_val} diff={diff} bound={one_bf16_ulp}"
        );
    }

    for region in [rms_out_dev, rms_w_dev, rms_in_dev] {
        device.free_memory(region).unwrap();
    }
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}

#[test]
fn grouped_rms_norm_preserves_fp64_accumulation_without_f32_overflow() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };

    let mut wide_input = vec![1.0_f32; 4_096];
    if let Some(first) = wide_input.first_mut() {
        *first = 1.0e19_f32;
    }
    if let Some(second_group) = wide_input.get_mut(2_048) {
        *second_group = -1.0e19_f32;
    }
    let rms_weight: Vec<f32> = (0_u32..4_096)
        .map(|idx| (f32::from(u16::try_from(idx % 17).unwrap()) - 8.0_f32) * 0.05_f32)
        .collect();
    let wide_in_dev = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&wide_input))
        .unwrap();
    let rms_w_dev = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&rms_weight))
        .unwrap();
    let rms_out_dev = mem.allocated(4_096 * 2).unwrap();

    kernels
        .qwen4_hyper_connection()
        .launch_on_stream(
            device,
            &stream,
            &Qwen4HyperConnectionLaunch::GroupedZeroCenteredRmsNormRows(
                GroupedZeroCenteredRmsNormRows {
                    input_rows: *wide_in_dev,
                    unit_offset_weight: *rms_w_dev,
                    epsilon: 1e-6_f64,
                    group_count: NonZeroU32::new(2).unwrap(),
                    group_size: NonZeroU32::new(2_048).unwrap(),
                    token_count: NonZeroU32::new(1).unwrap(),
                    output_rows: *rms_out_dev,
                },
            ),
            DependentLaunch::AtCompletion,
        )
        .unwrap();
    stream.synchronize(device).unwrap();

    let wide_actual = mem.downloaded(&rms_out_dev, &Bf16Dtype).unwrap();
    let wide_expected = reference_grouped_rms_norm(
        &Bf16Rounding::rounded_values(&wide_input).unwrap(),
        &Bf16Rounding::rounded_values(&rms_weight).unwrap(),
        1,
        2,
        2_048,
    );
    assert!(
        wide_actual
            .first()
            .is_some_and(|&val| val.is_finite() && val.abs() > 10.0),
        "grouped_rms_norm must accumulate in FP64 without f32 overflow: got {:?}",
        wide_actual.first()
    );
    assert_max_diff_below(&wide_actual, &wide_expected, 0.5_f64);

    for region in [rms_out_dev, rms_w_dev, wide_in_dev] {
        device.free_memory(region).unwrap();
    }
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}

#[test]
fn qwen4_35b_scale_hyper_stream_mix_matches_f64_reference() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };

    let low_rank_host: Vec<f32> = (0_u32..(5 * 64))
        .map(|idx| (f32::from(u16::try_from(idx % 19).unwrap()) - 9.0_f32) * 0.08_f32)
        .collect();
    let mix_up_host: Vec<f32> = (0_u32..(4 * 64 * 64))
        .map(|idx| (f32::from(u16::try_from(idx % 13).unwrap()) - 6.0_f32) * 0.05_f32)
        .collect();
    let normed_host: Vec<f32> = (0_u32..(5 * 4 * 64))
        .map(|idx| (f32::from(u16::try_from(idx % 11).unwrap()) - 5.0_f32) * 0.15_f32)
        .collect();
    let low_dev = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&low_rank_host))
        .unwrap();
    let up_dev = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&mix_up_host))
        .unwrap();
    let normed_dev = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&normed_host))
        .unwrap();
    let mixed_dev = mem.allocated(5 * 64 * 2).unwrap();
    kernels
        .qwen4_hyper_connection()
        .launch_on_stream(
            device,
            &stream,
            &Qwen4HyperConnectionLaunch::HyperStreamMix(HyperStreamMix {
                low_rank_rows: *low_dev,
                mix_up_weight: *up_dev,
                normed_streams: *normed_dev,
                stream_count: NonZeroU32::new(4).unwrap(),
                hidden_size: NonZeroU32::new(64).unwrap(),
                low_rank: NonZeroU32::new(64).unwrap(),
                token_count: NonZeroU32::new(5).unwrap(),
                mixed_output: *mixed_dev,
            }),
            DependentLaunch::AtCompletion,
        )
        .unwrap();
    stream.synchronize(device).unwrap();

    let low_q = Bf16Rounding::rounded_values(&low_rank_host).unwrap();
    let up_q = Bf16Rounding::rounded_values(&mix_up_host).unwrap();
    let normed_q = Bf16Rounding::rounded_values(&normed_host).unwrap();
    let mix_logits = reference_matmul_row_major(&low_q, &up_q, 5, 64, 256);
    let mix_expected = reference_hyper_mix(&mix_logits, &normed_q, 5, 4, 64);
    let mix_actual = mem.downloaded(&mixed_dev, &Bf16Dtype).unwrap();
    assert_max_diff_below(&mix_actual, &mix_expected, 2e-2_f64);

    for region in [mixed_dev, normed_dev, up_dev, low_dev] {
        device.free_memory(region).unwrap();
    }
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}

#[test]
fn scale_silu_rows_and_stream_mix_from_logits_match_f64_reference() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };

    for cols in [16_usize, 10_usize] {
        let tokens = 3_usize;
        let streams = 4_usize;
        let scale = 0.25_f32;
        let silu_in: Vec<f32> = (0_u32..u32::try_from(tokens * cols).unwrap())
            .map(|idx| (f32::from(u16::try_from(idx % 17).unwrap()) - 8.0_f32) * 0.2_f32)
            .collect();
        let silu_dev = mem.uploaded(&Bf16Dtype.encode_from_f32(&silu_in)).unwrap();
        let silu_out = mem.allocated(tokens * cols * 2).unwrap();
        kernels
            .qwen4_hyper_connection()
            .launch_on_stream(
                device,
                &stream,
                &Qwen4HyperConnectionLaunch::ScaleSiluRows(ScaleSiluRows {
                    input_rows: *silu_dev,
                    pre_silu_scale: scale,
                    column_count: NonZeroU32::new(u32::try_from(cols).unwrap()).unwrap(),
                    token_count: NonZeroU32::new(u32::try_from(tokens).unwrap()).unwrap(),
                    output_rows: *silu_out,
                }),
                DependentLaunch::AtCompletion,
            )
            .unwrap();

        let logits_in: Vec<f32> = (0_u32..u32::try_from(tokens * streams * cols).unwrap())
            .map(|idx| (f32::from(u16::try_from(idx % 13).unwrap()) - 6.0_f32) * 0.3_f32)
            .collect();
        let normed_in: Vec<f32> = (0_u32..u32::try_from(tokens * streams * cols).unwrap())
            .map(|idx| (f32::from(u16::try_from(idx % 11).unwrap()) - 5.0_f32) * 0.25_f32)
            .collect();
        let logits_dev = mem
            .uploaded(&Bf16Dtype.encode_from_f32(&logits_in))
            .unwrap();
        let normed_dev = mem
            .uploaded(&Bf16Dtype.encode_from_f32(&normed_in))
            .unwrap();
        let mixed_dev = mem.allocated(tokens * cols * 2).unwrap();
        kernels
            .qwen4_hyper_connection()
            .launch_on_stream(
                device,
                &stream,
                &Qwen4HyperConnectionLaunch::HyperStreamMixFromLogits(HyperStreamMixFromLogits {
                    mix_logits: *logits_dev,
                    normed_streams: *normed_dev,
                    stream_count: NonZeroU32::new(u32::try_from(streams).unwrap()).unwrap(),
                    hidden_size: NonZeroU32::new(u32::try_from(cols).unwrap()).unwrap(),
                    token_count: NonZeroU32::new(u32::try_from(tokens).unwrap()).unwrap(),
                    mixed_output: *mixed_dev,
                }),
                DependentLaunch::AtCompletion,
            )
            .unwrap();
        stream.synchronize(device).unwrap();

        let silu_expected: Vec<f64> = Bf16Rounding::rounded_values(&silu_in)
            .unwrap()
            .into_iter()
            .map(|value| {
                let scaled = value * f64::from(scale);
                scaled * sigmoid(scaled)
            })
            .collect();
        assert_max_diff_below(
            &mem.downloaded(&silu_out, &Bf16Dtype).unwrap(),
            &silu_expected,
            2e-2_f64,
        );

        let mix_expected = reference_hyper_mix(
            &Bf16Rounding::rounded_values(&logits_in).unwrap(),
            &Bf16Rounding::rounded_values(&normed_in).unwrap(),
            tokens,
            streams,
            cols,
        );
        assert_max_diff_below(
            &mem.downloaded(&mixed_dev, &Bf16Dtype).unwrap(),
            &mix_expected,
            2e-2_f64,
        );

        for region in [mixed_dev, normed_dev, logits_dev, silu_out, silu_dev] {
            device.free_memory(region).unwrap();
        }
    }

    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}

#[test]
fn fused_multi_stream_inject_matches_f64_reference() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };

    let tokens = 8_usize;
    let streams = 4_usize;
    let hidden = 16_usize;
    let hyper_width = streams * hidden;
    let normed_host: Vec<f32> = (0_u32..u32::try_from(tokens * hyper_width).unwrap())
        .map(|idx| (f32::from(u16::try_from(idx % 13).unwrap()) - 6.0_f32) * 0.15_f32)
        .collect();
    let block_host: Vec<f32> = (0_u32..u32::try_from(tokens * hidden).unwrap())
        .map(|idx| (f32::from(u16::try_from(idx % 11).unwrap()) - 5.0_f32) * 0.2_f32)
        .collect();
    let weight_host: Vec<f32> = (0_u32..u32::try_from(streams * hyper_width).unwrap())
        .map(|idx| (f32::from(u16::try_from(idx % 9).unwrap()) - 4.0_f32) * 0.05_f32)
        .collect();

    let normed_dev = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&normed_host))
        .unwrap();
    let block_dev = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&block_host))
        .unwrap();
    let weight_dev = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&weight_host))
        .unwrap();
    let out_dev = mem.allocated(tokens * hyper_width * 2).unwrap();

    kernels
        .qwen4_hyper_connection()
        .launch_on_stream(
            device,
            &stream,
            &Qwen4HyperConnectionLaunch::HyperStreamInject(HyperStreamInject {
                input_streams: *normed_dev,
                normed_streams: *normed_dev,
                block_inject_weight: *weight_dev,
                block_output: *block_dev,
                stream_count: NonZeroU32::new(4).unwrap(),
                hidden_size: NonZeroU32::new(16).unwrap(),
                token_count: NonZeroU32::new(8).unwrap(),
                output_streams: *out_dev,
            }),
            DependentLaunch::AtCompletion,
        )
        .unwrap();
    stream.synchronize(device).unwrap();

    let normed_q = Bf16Rounding::rounded_values(&normed_host).unwrap();
    let block_q = Bf16Rounding::rounded_values(&block_host).unwrap();
    let weight_q = Bf16Rounding::rounded_values(&weight_host).unwrap();
    let logits = reference_matmul_row_major(&normed_q, &weight_q, tokens, hyper_width, streams);
    let expected = reference_hyper_inject(&normed_q, &block_q, &logits, tokens, streams, hidden);
    assert_max_diff_below(
        &mem.downloaded(&out_dev, &Bf16Dtype).unwrap(),
        &expected,
        2e-2_f64,
    );

    for region in [out_dev, weight_dev, block_dev, normed_dev] {
        device.free_memory(region).unwrap();
    }
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
