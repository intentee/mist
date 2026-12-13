use std::error::Error;
use std::num::NonZeroU32;

use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::bf16_rounding::Bf16Rounding;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_qwen4_ple_kernels::dequantize_fp8_ngram_rows::DequantizeFp8NgramRows;
use mist_cuda_qwen4_ple_kernels::dilated_conv1d_silu_add::DilatedConv1dSiluAdd;
use mist_cuda_qwen4_ple_kernels::qwen4_ple_kernels::Qwen4PleKernels;
use mist_cuda_qwen4_ple_kernels::qwen4_ple_launch::Qwen4PleLaunch;
use mist_cuda_qwen4_ple_kernels::signed_sqrt_gate::SignedSqrtGate;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_f64_vector_math::sigmoid::sigmoid;

fn reference_dilated_conv_add(
    conv_input: &[f64],
    gated_value: &[f64],
    weights: &[f64],
    initial_hidden: &[f64],
    token_count: usize,
    channels: usize,
) -> Vec<f64> {
    let mut output = Vec::with_capacity(token_count.saturating_mul(channels));
    for step in 0..token_count {
        for channel in 0..channels {
            let mut acc = 0.0_f64;
            for tap in 0_usize..4 {
                let lag = (3_usize.saturating_sub(tap)).saturating_mul(3);
                let sample = if step >= lag {
                    conv_input
                        .get(
                            step.saturating_sub(lag)
                                .saturating_mul(channels)
                                .saturating_add(channel),
                        )
                        .copied()
                        .unwrap_or(0.0_f64)
                } else {
                    0.0_f64
                };
                let tap_weight = weights
                    .get(channel.saturating_mul(4).saturating_add(tap))
                    .copied()
                    .unwrap_or(0.0_f64);
                acc = sample.mul_add(tap_weight, acc);
            }
            let silu = acc * sigmoid(acc);
            let offset = step.saturating_mul(channels).saturating_add(channel);
            let gated = gated_value.get(offset).copied().unwrap_or(0.0_f64);
            let base = initial_hidden.get(offset).copied().unwrap_or(0.0_f64);
            output.push(base + gated + silu);
        }
    }
    output
}

fn run_conv_chunk(
    device: &CudaDevice,
    stream: &CudaStream,
    kernels: &Qwen4PleKernels,
    ConvChunkInput {
        weights_dev,
        states_dev,
        conv_input_slice,
        gated_slice,
        hidden_slice,
        chunk_tokens,
        channels,
    }: ConvChunkInput<'_>,
) -> Result<Vec<f64>, Box<dyn Error>> {
    let mem = KernelCaseDeviceMemory { device };
    let conv_in_dev = mem.uploaded(&Bf16Dtype.encode_from_f32(conv_input_slice))?;
    let gated_dev = mem.uploaded(&Bf16Dtype.encode_from_f32(gated_slice))?;
    let hidden_dev = mem.uploaded(&Bf16Dtype.encode_from_f32(hidden_slice))?;
    let slots_dev = mem.uploaded(&0_u32.to_le_bytes())?;
    let starts_dev = mem.uploaded(&0_u32.to_le_bytes())?;
    let counts_dev = mem.uploaded(&chunk_tokens.to_le_bytes())?;

    kernels.launch_on_stream(
        device,
        stream,
        &Qwen4PleLaunch::DilatedConv1dSiluAdd(DilatedConv1dSiluAdd {
            conv_input: *conv_in_dev,
            gated_value: *gated_dev,
            conv_weight: *weights_dev,
            conv_states: *states_dev,
            sequence_slots: *slots_dev,
            sequence_token_starts: *starts_dev,
            sequence_token_counts: *counts_dev,
            channel_count: NonZeroU32::new(channels).ok_or("zero channels")?,
            kernel_size: NonZeroU32::new(4).ok_or("zero kernel")?,
            dilation: NonZeroU32::new(3).ok_or("zero dilation")?,
            slot_count: NonZeroU32::new(1).ok_or("zero slots")?,
            sequence_count: NonZeroU32::new(1).ok_or("zero seqs")?,
            total_token_count: NonZeroU32::new(chunk_tokens).ok_or("zero tokens")?,
            residual_hidden_states: *hidden_dev,
            defer_state_update: false,
        }),
        DependentLaunch::AtCompletion,
    )?;
    stream.synchronize(device)?;

    let out = mem.downloaded(&hidden_dev, &Bf16Dtype)?;
    for alloc in [
        counts_dev,
        starts_dev,
        slots_dev,
        hidden_dev,
        gated_dev,
        conv_in_dev,
    ] {
        device.free_memory(alloc)?;
    }
    Ok(out)
}

struct ConvChunkInput<'data> {
    weights_dev: &'data CudaDeviceRegion,
    states_dev: &'data CudaDeviceRegion,
    conv_input_slice: &'data [f32],
    gated_slice: &'data [f32],
    hidden_slice: &'data [f32],
    chunk_tokens: u32,
    channels: u32,
}

#[test]
fn dequantize_fp8_ngram_rows_matches_f64_reference() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };

    let fp8_source = [0.0_f32, 0.5, -1.5, 2.0, 4.0, -3.5, 0.25, -0.125];
    let fp8_encoded = F8E4m3Dtype.encode_from_f32(&fp8_source);
    let fp8_decoded = F8E4m3Dtype.decode_to_f64(&fp8_encoded).unwrap();
    let scale = 0.375_f32;
    let fp8_dev = mem.uploaded(&fp8_encoded).unwrap();
    let dequant_dev = mem.allocated(fp8_source.len() * 2).unwrap();

    kernels
        .qwen4_ple()
        .launch_on_stream(
            device,
            &stream,
            &Qwen4PleLaunch::DequantizeFp8NgramRows(DequantizeFp8NgramRows {
                fp8_bytes: *fp8_dev,
                weight_scale: scale,
                embedding_dim: NonZeroU32::new(4).unwrap(),
                token_count: NonZeroU32::new(2).unwrap(),
                output_rows: *dequant_dev,
            }),
            DependentLaunch::AtCompletion,
        )
        .unwrap();
    stream.synchronize(device).unwrap();

    let dequant_actual = mem.downloaded(&dequant_dev, &Bf16Dtype).unwrap();
    let dequant_expected: Vec<f64> = fp8_decoded
        .iter()
        .map(|&decoded| decoded * f64::from(scale))
        .collect();
    assert!(
        dequant_actual
            .iter()
            .zip(dequant_expected.iter())
            .map(|(&actual, &expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max)
            < 1e-2_f64
    );

    for alloc in [dequant_dev, fp8_dev] {
        device.free_memory(alloc).unwrap();
    }
    stream.destroy(device).unwrap();
    let released_device = kernels.unload().unwrap();
    released_device.close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}

#[test]
fn signed_sqrt_gate_matches_f64_reference() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };

    let key_host: Vec<f32> = [
        vec![0.5_f32; 8],
        vec![-0.5_f32; 8],
        vec![0.0_f32; 8],
        vec![0.25_f32; 8],
    ]
    .concat();
    let query_host: Vec<f32> = [
        vec![0.5_f32; 8],
        vec![0.5_f32; 8],
        vec![0.5_f32; 8],
        vec![-1.0_f32; 8],
    ]
    .concat();
    let value_host = [0.5_f32, -1.0, 1.5, -2.0, 0.25, 0.75, -0.5, 1.0];
    let key_dev = mem.uploaded(&Bf16Dtype.encode_from_f32(&key_host)).unwrap();
    let query_dev = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&query_host))
        .unwrap();
    let value_dev = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&value_host))
        .unwrap();
    let gated_dev = mem.allocated(32 * 2).unwrap();

    kernels
        .qwen4_ple()
        .launch_on_stream(
            device,
            &stream,
            &Qwen4PleLaunch::SignedSqrtGate(SignedSqrtGate {
                normed_keys: *key_dev,
                normed_queries: *query_dev,
                value_rows: *value_dev,
                stream_count: NonZeroU32::new(4).unwrap(),
                hidden_size: NonZeroU32::new(8).unwrap(),
                token_count: NonZeroU32::new(1).unwrap(),
                gated_value_output: *gated_dev,
            }),
            DependentLaunch::AtCompletion,
        )
        .unwrap();
    stream.synchronize(device).unwrap();

    let gated_actual = mem.downloaded(&gated_dev, &Bf16Dtype).unwrap();
    let key_rounded = Bf16Rounding::rounded_values(&key_host).unwrap();
    let query_rounded = Bf16Rounding::rounded_values(&query_host).unwrap();
    let value_rounded = Bf16Rounding::rounded_values(&value_host).unwrap();
    let mut gated_expected = Vec::with_capacity(32);
    for stream_idx in 0_usize..4 {
        let mut dot = 0.0_f64;
        for col in 0_usize..8 {
            let key_val = *key_rounded.get(stream_idx * 8 + col).unwrap();
            let query_val = *query_rounded.get(stream_idx * 8 + col).unwrap();
            dot = key_val.mul_add(query_val, dot);
        }
        let scaled = dot / 8.0_f64.sqrt();
        let sign = if scaled > 0.0_f64 {
            1.0_f64
        } else if scaled < 0.0_f64 {
            -1.0_f64
        } else {
            0.0_f64
        };
        let gate = sigmoid(scaled.abs().max(1e-6_f64).sqrt() * sign);
        for &val in &value_rounded {
            gated_expected.push(gate * val);
        }
    }
    assert!(
        gated_actual
            .iter()
            .zip(gated_expected.iter())
            .map(|(&actual, &expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max)
            < 1e-2_f64
    );

    for alloc in [gated_dev, value_dev, query_dev, key_dev] {
        device.free_memory(alloc).unwrap();
    }
    stream.destroy(device).unwrap();
    let released_device = kernels.unload().unwrap();
    released_device.close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}

#[test]
fn dilated_conv1d_silu_add_matches_f64_and_is_bit_invariant_across_chunking() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };

    let total_tokens = 14_usize;
    let channels = 12_usize;
    let conv_input: Vec<f32> = (0_u16..168)
        .map(|index| (f32::from(index % 13) - 6.0_f32) * 0.2_f32)
        .collect();
    let gated_value: Vec<f32> = (0_u16..168)
        .map(|index| (f32::from(index % 7) - 3.0_f32) * 0.15_f32)
        .collect();
    let initial_hidden: Vec<f32> = (0_u16..168)
        .map(|index| (f32::from(index % 9) - 4.0_f32) * 0.1_f32)
        .collect();
    let weights: Vec<f32> = (0_u16..48)
        .map(|index| (f32::from(index % 5) - 2.0_f32) * 0.25_f32)
        .collect();

    let weights_dev = mem.uploaded(&Bf16Dtype.encode_from_f32(&weights)).unwrap();
    let state_bytes = 9 * channels * 2;
    let full_states = mem.allocated(state_bytes).unwrap();
    device.zero_memory(&full_states).unwrap();

    let full_output = run_conv_chunk(
        device,
        &stream,
        kernels.qwen4_ple(),
        ConvChunkInput {
            weights_dev: &weights_dev,
            states_dev: &full_states,
            conv_input_slice: &conv_input,
            gated_slice: &gated_value,
            hidden_slice: &initial_hidden,
            chunk_tokens: 14,
            channels: 12,
        },
    )
    .unwrap();
    let reference = reference_dilated_conv_add(
        &Bf16Rounding::rounded_values(&conv_input).unwrap(),
        &Bf16Rounding::rounded_values(&gated_value).unwrap(),
        &Bf16Rounding::rounded_values(&weights).unwrap(),
        &Bf16Rounding::rounded_values(&initial_hidden).unwrap(),
        total_tokens,
        channels,
    );
    assert!(
        full_output
            .iter()
            .zip(reference.iter())
            .map(|(&actual, &expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max)
            < 1.5e-2_f64
    );

    let chunked_states = mem.allocated(state_bytes).unwrap();
    device.zero_memory(&chunked_states).unwrap();
    let mut chunked_output = Vec::with_capacity(full_output.len());
    let mut cursor = 0_usize;
    for chunk_tokens in [5_usize, 4, 1, 1, 3] {
        let start = cursor * channels;
        let end = (cursor + chunk_tokens) * channels;
        let out = run_conv_chunk(
            device,
            &stream,
            kernels.qwen4_ple(),
            ConvChunkInput {
                weights_dev: &weights_dev,
                states_dev: &chunked_states,
                conv_input_slice: conv_input.get(start..end).unwrap(),
                gated_slice: gated_value.get(start..end).unwrap(),
                hidden_slice: initial_hidden.get(start..end).unwrap(),
                chunk_tokens: u32::try_from(chunk_tokens).unwrap(),
                channels: 12,
            },
        )
        .unwrap();
        chunked_output.extend_from_slice(&out);
        cursor += chunk_tokens;
    }

    assert_eq!(chunked_output, full_output);
    assert_eq!(
        mem.downloaded(&chunked_states, &Bf16Dtype).unwrap(),
        mem.downloaded(&full_states, &Bf16Dtype).unwrap()
    );

    for alloc in [chunked_states, full_states, weights_dev] {
        device.free_memory(alloc).unwrap();
    }
    stream.destroy(device).unwrap();
    let released_device = kernels.unload().unwrap();
    released_device.close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
