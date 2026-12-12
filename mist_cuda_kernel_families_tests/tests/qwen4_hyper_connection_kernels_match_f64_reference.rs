use std::error::Error;
use std::num::NonZeroU32;

use mist_batch_dimension_expressions::dependent_launch::DependentLaunch;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::bf16_rounding::Bf16Rounding;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_qwen4_hyper_connection_kernels::expand_hyper_streams::ExpandHyperStreams;
use mist_cuda_qwen4_hyper_connection_kernels::grouped_zero_centered_rms_norm_rows::GroupedZeroCenteredRmsNormRows;
use mist_cuda_qwen4_hyper_connection_kernels::hyper_stream_inject::HyperStreamInject;
use mist_cuda_qwen4_hyper_connection_kernels::hyper_stream_mix::HyperStreamMix;
use mist_cuda_qwen4_hyper_connection_kernels::qwen4_hyper_connection_kernels::Qwen4HyperConnectionKernels;
use mist_cuda_qwen4_hyper_connection_kernels::qwen4_hyper_connection_launch::Qwen4HyperConnectionLaunch;
use mist_cuda_qwen4_hyper_connection_kernels::scale_then_silu_rows::ScaleThenSiluRows;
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

struct ExpandAndNormOutput {
    expanded: Vec<f64>,
    normed: Vec<f64>,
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
fn scale_silu_stream_mix_and_stream_inject_match_f64_reference() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };
    let streams = NonZeroU32::new(4).unwrap();
    let hidden = NonZeroU32::new(8).unwrap();
    let tokens = NonZeroU32::new(2).unwrap();

    let down_host: Vec<f32> = (0_u16..16)
        .map(|index| (f32::from(index) - 7.5_f32) * 0.4_f32)
        .collect();
    let mix_logits_host: Vec<f32> = (0_u16..64)
        .map(|index| (f32::from(index % 9) - 4.0_f32) * 0.3_f32)
        .collect();
    let normed_host: Vec<f32> = (0_u16..64)
        .map(|index| (f32::from(index % 5) - 2.0_f32) * 0.5_f32)
        .collect();
    let inject_logits_host = [0.4_f32, -1.2, 2.0, 0.0, -0.8, 1.6, -2.4, 0.8];

    let upload = |values: &[f32]| mem.uploaded(&Bf16Dtype.encode_from_f32(values)).unwrap();
    let down_dev = upload(&down_host);
    let silu_dev = mem.allocated(16 * 2).unwrap();
    let mix_logits_dev = upload(&mix_logits_host);
    let normed_dev = upload(&normed_host);
    let mixed_dev = mem.allocated(16 * 2).unwrap();
    let inject_logits_dev = upload(&inject_logits_host);
    let hyper_out_dev = mem.allocated(64 * 2).unwrap();

    for launch in [
        Qwen4HyperConnectionLaunch::ScaleThenSiluRows(ScaleThenSiluRows {
            input_rows: *down_dev,
            scale_factor: 0.25_f32,
            column_count: hidden,
            token_count: tokens,
            output_rows: *silu_dev,
        }),
        Qwen4HyperConnectionLaunch::HyperStreamMix(HyperStreamMix {
            mix_logits: *mix_logits_dev,
            normed_streams: *normed_dev,
            stream_count: streams,
            hidden_size: hidden,
            token_count: tokens,
            mixed_output: *mixed_dev,
        }),
        Qwen4HyperConnectionLaunch::HyperStreamInject(HyperStreamInject {
            input_streams: *normed_dev,
            block_output: *mixed_dev,
            inject_logits: *inject_logits_dev,
            stream_count: streams,
            hidden_size: hidden,
            token_count: tokens,
            output_streams: *hyper_out_dev,
        }),
    ] {
        kernels
            .qwen4_hyper_connection()
            .launch_on_stream(device, &stream, &launch, DependentLaunch::AtCompletion)
            .unwrap();
    }
    stream.synchronize(device).unwrap();

    let silu_expected: Vec<f64> = Bf16Rounding::rounded_values(&down_host)
        .unwrap()
        .iter()
        .map(|&value| (value * 0.25_f64) * sigmoid(value * 0.25_f64))
        .collect();
    assert_max_diff_below(
        &mem.downloaded(&silu_dev, &Bf16Dtype).unwrap(),
        &silu_expected,
        1e-2_f64,
    );

    let mixed_actual = mem.downloaded(&mixed_dev, &Bf16Dtype).unwrap();
    let normed_rounded = Bf16Rounding::rounded_values(&normed_host).unwrap();
    let mix_logits_rounded = Bf16Rounding::rounded_values(&mix_logits_host).unwrap();
    let inject_rounded = Bf16Rounding::rounded_values(&inject_logits_host).unwrap();
    assert_max_diff_below(
        &mixed_actual,
        &reference_hyper_mix(&mix_logits_rounded, &normed_rounded, 2, 4, 8),
        1e-2_f64,
    );
    assert_max_diff_below(
        &mem.downloaded(&hyper_out_dev, &Bf16Dtype).unwrap(),
        &reference_hyper_inject(&normed_rounded, &mixed_actual, &inject_rounded, 2, 4, 8),
        1.5e-2_f64,
    );

    for region in [
        hyper_out_dev,
        inject_logits_dev,
        mixed_dev,
        normed_dev,
        mix_logits_dev,
        silu_dev,
        down_dev,
    ] {
        device.free_memory(region).unwrap();
    }
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
