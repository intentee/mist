use std::error::Error;
use std::iter;
use std::num::NonZeroU32;

use mist_cuda_dense_projection_kernels::constants::LINEAR_SCALE_SILU_SPLIT_K_FACTOR;
use mist_cuda_dense_projection_kernels::linear_rows::LinearRows;
use mist_cuda_dense_projection_kernels::linear_scale_silu_rows::LinearScaleSiluRows;
use mist_cuda_dense_projection_kernels::linear_stream_mix_rows::LinearStreamMixRows;
use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::bf16_rounding::Bf16Rounding;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_qwen4_hyper_connection_kernels::hyper_stream_mix_from_logits::HyperStreamMixFromLogits;
use mist_cuda_qwen4_hyper_connection_kernels::qwen4_hyper_connection_launch::Qwen4HyperConnectionLaunch;
use mist_cuda_qwen4_hyper_connection_kernels::scale_silu_rows::ScaleSiluRows;

fn run_linear_scale_silu_split_k_case(
    kernels: &KernelFamilies,
    stream: &CudaStream,
    output_cols: NonZeroU32,
    input_cols: NonZeroU32,
    rows: NonZeroU32,
) -> Result<SplitKCaseOutput, Box<dyn Error>> {
    let device = kernels.device();
    let mem = KernelCaseDeviceMemory { device };
    let pre_silu_scale = 0.25_f32;
    let row_count = rows.get();
    let active_elems = row_count.saturating_mul(input_cols.get()) as usize;
    let mut input_bytes = Bf16Rounding::deterministic_bytes(
        active_elems,
        0x601_u64.saturating_add(u64::from(row_count)),
    );
    input_bytes.extend(
        iter::repeat_n(
            0x7FC0_u16.to_le_bytes(),
            32_usize.saturating_mul(input_cols.get() as usize),
        )
        .flatten(),
    );
    let d_input = mem.uploaded(&input_bytes)?;
    let active_input = d_input
        .region
        .sub_region(0, active_elems.saturating_mul(size_of::<u16>()))?;
    let d_weight = mem.uploaded(&Bf16Rounding::deterministic_bytes(
        (output_cols.get().saturating_mul(input_cols.get())) as usize,
        0x702,
    ))?;
    let out_elems = row_count.saturating_mul(output_cols.get()) as usize;
    let out_byte_count = out_elems.saturating_mul(size_of::<u16>());
    let partials_byte_count = (LINEAR_SCALE_SILU_SPLIT_K_FACTOR as usize)
        .saturating_mul(out_elems)
        .saturating_mul(size_of::<f32>());
    let d_partials = mem.allocated(partials_byte_count)?;
    let d_fused = mem.allocated(out_byte_count)?;
    let d_unfused = mem.allocated(out_byte_count)?;
    let base_rows = LinearRows {
        input_rows: active_input,
        weight: d_weight.region,
        row_count: rows,
        input_column_count: input_cols,
        output_column_count: output_cols,
        output_rows: d_fused.region,
    };
    kernels.dense_projection().linear_scale_silu_rows(
        device,
        LinearScaleSiluRows {
            rows: base_rows,
            pre_silu_scale,
            split_k_partials: Some(d_partials.region),
        },
    )?;
    kernels.dense_projection().linear_rows(
        device,
        LinearRows {
            output_rows: d_unfused.region,
            ..base_rows
        },
    )?;
    kernels.qwen4_hyper_connection().launch_on_stream(
        device,
        stream,
        &Qwen4HyperConnectionLaunch::ScaleSiluRows(ScaleSiluRows {
            input_rows: d_unfused.region,
            pre_silu_scale,
            column_count: output_cols,
            token_count: rows,
            output_rows: d_unfused.region,
        }),
        DependentLaunch::for_round_token_count(rows),
    )?;
    stream.synchronize(device)?;
    Ok(SplitKCaseOutput {
        fused: mem.downloaded_bytes(&d_fused)?,
        unfused: mem.downloaded_bytes(&d_unfused)?,
    })
}

struct SplitKCaseOutput {
    fused: Vec<u8>,
    unfused: Vec<u8>,
}

#[test]
fn linear_scale_silu_rows_match_unfused_linear_and_scale_silu_bit_for_bit() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let input_cols = NonZeroU32::new(256).unwrap();
    let output_cols = NonZeroU32::new(128).unwrap();
    let pre_silu_scale = 0.25_f32;

    for row_count in [5_u32, 13, 35] {
        let rows = NonZeroU32::new(row_count).unwrap();
        let input_bytes = Bf16Rounding::deterministic_bytes(
            (row_count.saturating_mul(input_cols.get())) as usize,
            0x101_u64.saturating_add(u64::from(row_count)),
        );
        let weight_bytes = Bf16Rounding::deterministic_bytes(
            (output_cols.get().saturating_mul(input_cols.get())) as usize,
            0x202,
        );
        let out_byte_count =
            (row_count.saturating_mul(output_cols.get()) as usize).saturating_mul(size_of::<u16>());

        let d_input = device.allocate_memory(input_bytes.len()).unwrap();
        let d_weight = device.allocate_memory(weight_bytes.len()).unwrap();
        let d_fused = device.allocate_memory(out_byte_count).unwrap();
        let d_unfused = device.allocate_memory(out_byte_count).unwrap();

        device
            .copy_to_device(&d_input.region, 0, &input_bytes)
            .unwrap();
        device
            .copy_to_device(&d_weight.region, 0, &weight_bytes)
            .unwrap();

        kernels
            .dense_projection()
            .linear_scale_silu_rows(
                device,
                LinearScaleSiluRows {
                    rows: LinearRows {
                        input_rows: d_input.region,
                        weight: d_weight.region,
                        row_count: rows,
                        input_column_count: input_cols,
                        output_column_count: output_cols,
                        output_rows: d_fused.region,
                    },
                    pre_silu_scale,
                    split_k_partials: None,
                },
            )
            .unwrap();

        kernels
            .dense_projection()
            .linear_rows(
                device,
                LinearRows {
                    input_rows: d_input.region,
                    weight: d_weight.region,
                    row_count: rows,
                    input_column_count: input_cols,
                    output_column_count: output_cols,
                    output_rows: d_unfused.region,
                },
            )
            .unwrap();
        kernels
            .qwen4_hyper_connection()
            .launch_on_stream(
                device,
                &stream,
                &Qwen4HyperConnectionLaunch::ScaleSiluRows(ScaleSiluRows {
                    input_rows: d_unfused.region,
                    pre_silu_scale,
                    column_count: output_cols,
                    token_count: rows,
                    output_rows: d_unfused.region,
                }),
                DependentLaunch::for_round_token_count(rows),
            )
            .unwrap();
        stream.synchronize(device).unwrap();

        let mut fused_out = vec![0_u8; out_byte_count];
        let mut unfused_out = vec![0_u8; out_byte_count];
        device
            .copy_from_device(&d_fused.region, 0, &mut fused_out)
            .unwrap();
        device
            .copy_from_device(&d_unfused.region, 0, &mut unfused_out)
            .unwrap();
        assert_eq!(fused_out, unfused_out);

        device.free_memory(d_unfused).unwrap();
        device.free_memory(d_fused).unwrap();
        device.free_memory(d_weight).unwrap();
        device.free_memory(d_input).unwrap();
    }

    stream.destroy(device).unwrap();
}

#[test]
fn linear_stream_mix_rows_match_unfused_linear_and_stream_mix_bit_for_bit() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let mem = KernelCaseDeviceMemory { device };
    let stream = CudaStream::new(device).unwrap();
    let stream_count = NonZeroU32::new(4).unwrap();
    let hidden_size = NonZeroU32::new(144).unwrap();
    let hc_width = NonZeroU32::new(stream_count.get().saturating_mul(hidden_size.get())).unwrap();

    for (row_count, low_rank_raw) in [
        (1_u32, 64_u32),
        (5, 128),
        (19, 144),
        (32, 256),
        (32, 272),
        (35, 16),
    ] {
        let rows = NonZeroU32::new(row_count).unwrap();
        let low_rank = NonZeroU32::new(low_rank_raw).unwrap();
        let d_input = mem
            .uploaded(&Bf16Rounding::deterministic_bytes(
                (row_count.saturating_mul(low_rank_raw)) as usize,
                0x303_u64.saturating_add(u64::from(row_count)),
            ))
            .unwrap();
        let d_weight = mem
            .uploaded(&Bf16Rounding::deterministic_bytes(
                (hc_width.get().saturating_mul(low_rank_raw)) as usize,
                0x404_u64.saturating_add(u64::from(low_rank_raw)),
            ))
            .unwrap();
        let d_normed = mem
            .uploaded(&Bf16Rounding::deterministic_bytes(
                (row_count.saturating_mul(hc_width.get())) as usize,
                0x505,
            ))
            .unwrap();
        let d_logits = mem
            .allocated(
                (row_count.saturating_mul(hc_width.get()) as usize)
                    .saturating_mul(size_of::<u16>()),
            )
            .unwrap();
        let out_byte_count =
            (row_count.saturating_mul(hidden_size.get()) as usize).saturating_mul(size_of::<u16>());
        let d_fused = mem.allocated(out_byte_count).unwrap();
        let d_unfused = mem.allocated(out_byte_count).unwrap();

        kernels
            .dense_projection()
            .linear_stream_mix_rows(
                device,
                LinearStreamMixRows {
                    input_rows: d_input.region,
                    weight: d_weight.region,
                    normed_streams: d_normed.region,
                    stream_count,
                    hidden_size,
                    low_rank,
                    row_count: rows,
                    output_rows: d_fused.region,
                },
            )
            .unwrap();
        kernels
            .dense_projection()
            .linear_rows(
                device,
                LinearRows {
                    input_rows: d_input.region,
                    weight: d_weight.region,
                    row_count: rows,
                    input_column_count: low_rank,
                    output_column_count: hc_width,
                    output_rows: d_logits.region,
                },
            )
            .unwrap();
        kernels
            .qwen4_hyper_connection()
            .launch_on_stream(
                device,
                &stream,
                &Qwen4HyperConnectionLaunch::HyperStreamMixFromLogits(HyperStreamMixFromLogits {
                    mix_logits: d_logits.region,
                    normed_streams: d_normed.region,
                    stream_count,
                    hidden_size,
                    token_count: rows,
                    mixed_output: d_unfused.region,
                }),
                DependentLaunch::for_round_token_count(rows),
            )
            .unwrap();
        stream.synchronize(device).unwrap();

        assert_eq!(
            mem.downloaded_bytes(&d_fused).unwrap(),
            mem.downloaded_bytes(&d_unfused).unwrap(),
        );
    }

    stream.destroy(device).unwrap();
}

#[test]
fn linear_scale_silu_split_k_matches_unfused_reference_bit_for_bit() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let output_cols = NonZeroU32::new(256).unwrap();

    for (input_cols_u32, row_count) in [
        (2_048, 1),
        (2_048, 13),
        (2_048, 35),
        (2_064, 65),
        (8_192, 6),
        (8_192, 39),
        (8_192, 64),
        (8_192, 75),
        (8_192, 127),
        (8_192, 128),
        (8_192, 129),
        (8_192, 191),
    ] {
        let SplitKCaseOutput { fused, unfused } = run_linear_scale_silu_split_k_case(
            &kernels,
            &stream,
            output_cols,
            NonZeroU32::new(input_cols_u32).unwrap(),
            NonZeroU32::new(row_count).unwrap(),
        )
        .unwrap();
        assert_eq!(
            fused, unfused,
            "canonical 8-segment split-K must match unfused reference bit-for-bit for K={input_cols_u32}, M={row_count}"
        );
    }

    stream.destroy(device).unwrap();
}
