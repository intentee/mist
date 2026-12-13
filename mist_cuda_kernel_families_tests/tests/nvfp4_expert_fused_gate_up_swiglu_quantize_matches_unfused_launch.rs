use std::error::Error;
use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::expert_assignments_case::ExpertAssignmentsCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::nvfp4_token_rows_case::Nvfp4TokenRowsCase;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_cuda_routed_experts_kernels::expert_tiles::ExpertTiles;
use mist_cuda_routed_experts_kernels::nvfp4_expert_gate_up_swiglu_quantize_rows::Nvfp4ExpertGateUpSwigluQuantizeRows;
use mist_cuda_routed_experts_kernels::nvfp4_expert_input_rows::Nvfp4ExpertInputRows;
use mist_cuda_routed_experts_kernels::nvfp4_expert_linear_rows::Nvfp4ExpertLinearRows;
use mist_cuda_routed_experts_kernels::nvfp4_expert_weights::Nvfp4ExpertWeights;
use mist_cuda_routed_experts_kernels::routed_experts_kernels_error::RoutedExpertsKernelsError;
use mist_cuda_routed_experts_kernels::routed_experts_launch::RoutedExpertsLaunch;
use mist_cuda_routed_experts_kernels::swiglu_and_quantize_nvfp4_grouped_rows::SwigluAndQuantizeNvfp4GroupedRows;
use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_nvfp4_seeded_operand_fixtures::nvfp4_rows::Nvfp4Rows;

fn run_fused_gate_up_swiglu_quantize(
    kernels: &KernelFamilies,
    stream: &CudaStream,
    mem: KernelCaseDeviceMemory<'_>,
    &UnfusedGateUpContext {
        token_rows,
        token_count,
        grouped_row_token_indices,
        weights,
        down_global_scales,
        routing,
        expert_tiles,
        assignment_count,
        input_row_bytes,
        intermediate_row_bytes,
        ..
    }: &UnfusedGateUpContext,
) -> Result<FusedGateUpOutcome, Box<dyn Error>> {
    let device = kernels.device();
    let d_packed = mem.allocated(
        (assignment_count.get() as usize)
            .saturating_mul(intermediate_row_bytes.packed_byte_count().get() as usize),
    )?;
    let d_scales = mem.allocated(
        (assignment_count.get() as usize)
            .saturating_mul(intermediate_row_bytes.block_scale_byte_count().get() as usize),
    )?;
    let fused_launch = Nvfp4ExpertGateUpSwigluQuantizeRows {
        token_rows,
        token_count,
        grouped_row_token_indices,
        weights,
        expert_down_input_global_scales: down_global_scales,
        routing,
        expert_tiles,
        assignment_count,
        input_row_bytes,
        intermediate_row_bytes,
        quantized_rows: Nvfp4ActivationRowsAndBlockScales {
            packed_code_rows: d_packed.region,
            block_scale_rows: d_scales.region,
        },
    };
    kernels.routed_experts().enqueue_on_stream(
        device,
        stream,
        &RoutedExpertsLaunch::Nvfp4ExpertGateUpSwigluQuantizeRows(fused_launch),
    )?;
    stream.synchronize(device)?;

    let invalid = Nvfp4ExpertGateUpSwigluQuantizeRows {
        weights: Nvfp4ExpertWeights {
            output_columns_per_accumulator_scale: NonZeroU32::new(32).ok_or("invalid scale")?,
            ..weights
        },
        ..fused_launch
    };
    let rejected_invalid_scale = matches!(
        kernels.routed_experts().enqueue_on_stream(
            device,
            stream,
            &RoutedExpertsLaunch::Nvfp4ExpertGateUpSwigluQuantizeRows(invalid),
        ),
        Err(
            RoutedExpertsKernelsError::Nvfp4ExpertAccumulatorScaleColumnsNotWholeColumnTiles { .. }
        )
    );
    Ok(FusedGateUpOutcome {
        packed: mem.downloaded_bytes(&d_packed)?,
        scales: mem.downloaded_bytes(&d_scales)?,
        rejected_invalid_scale,
    })
}

fn run_unfused_gate_up_swiglu_quantize(
    kernels: &KernelFamilies,
    stream: &CudaStream,
    mem: KernelCaseDeviceMemory<'_>,
    &UnfusedGateUpContext {
        token_rows,
        token_count,
        grouped_row_token_indices,
        weights,
        down_global_scales,
        routing,
        expert_tiles,
        assignment_count,
        input_row_bytes,
        intermediate_cols,
        two_inter,
        intermediate_row_bytes,
    }: &UnfusedGateUpContext,
) -> Result<QuantizedSwigluOutputs, Box<dyn Error>> {
    let device = kernels.device();
    let out_packed_bytes = (assignment_count.get() as usize)
        .saturating_mul(intermediate_row_bytes.packed_byte_count().get() as usize);
    let out_scales_bytes = (assignment_count.get() as usize)
        .saturating_mul(intermediate_row_bytes.block_scale_byte_count().get() as usize);
    let d_gate_up = mem.allocated(
        (assignment_count.get() as usize)
            .saturating_mul(two_inter.get() as usize)
            .saturating_mul(size_of::<u16>()),
    )?;
    let d_packed = mem.allocated(out_packed_bytes)?;
    let d_scales = mem.allocated(out_scales_bytes)?;

    kernels.routed_experts().enqueue_on_stream(
        device,
        stream,
        &RoutedExpertsLaunch::Nvfp4ExpertLinearRows(Nvfp4ExpertLinearRows {
            input_rows: Nvfp4ExpertInputRows::TokenRows {
                token_rows,
                token_count,
                grouped_row_token_indices,
            },
            weights,
            routing,
            expert_tiles,
            assignment_count,
            input_row_bytes,
            output_column_count: two_inter,
            output_rows: d_gate_up.region,
        }),
    )?;
    kernels.routed_experts().enqueue_on_stream(
        device,
        stream,
        &RoutedExpertsLaunch::SwigluAndQuantizeNvfp4GroupedRows(
            SwigluAndQuantizeNvfp4GroupedRows {
                gate: TokenRowColumns {
                    rows: d_gate_up.region,
                    row_column_count: two_inter,
                    first_column: 0,
                },
                up: TokenRowColumns {
                    rows: d_gate_up.region,
                    row_column_count: two_inter,
                    first_column: intermediate_cols.get(),
                },
                row_bytes: intermediate_row_bytes,
                expert_down_input_global_scales: down_global_scales,
                routing,
                expert_tiles,
                assignment_count,
                quantized_rows: Nvfp4ActivationRowsAndBlockScales {
                    packed_code_rows: d_packed.region,
                    block_scale_rows: d_scales.region,
                },
            },
        ),
    )?;
    stream.synchronize(device)?;
    Ok(QuantizedSwigluOutputs {
        packed: mem.downloaded_bytes(&d_packed)?,
        scales: mem.downloaded_bytes(&d_scales)?,
    })
}

fn upload_test_expert_weights(
    mem: KernelCaseDeviceMemory<'_>,
    expert_count: u32,
    two_inter: NonZeroU32,
    input_row_bytes: Nvfp4RowBytes,
) -> Result<FusedExpertWeightsBuffers, Box<dyn Error>> {
    let weight_row_count = expert_count.saturating_mul(two_inter.get());
    let weights_host = Nvfp4Rows::seeded(0xA22, weight_row_count, input_row_bytes, 1.0_f32);
    let acc_scales_bytes: Vec<u8> = [0.75_f32, 1.25, 0.5, 0.875, 1.125, 0.625]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let down_global_scales_bytes: Vec<u8> = [131.0_f32, 138.0, 145.0]
        .into_iter()
        .map(Nvfp4InputGlobalScale::of_global_scale)
        .flat_map(
            |Nvfp4InputGlobalScale {
                 global_scale,
                 reciprocal_global_scale,
             }| {
                [global_scale, reciprocal_global_scale]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
            },
        )
        .collect();
    Ok(FusedExpertWeightsBuffers {
        packed: mem.uploaded(&weights_host.packed_rows)?,
        scales: mem.uploaded(&weights_host.block_scale_rows)?,
        acc_scales: mem.uploaded(&acc_scales_bytes)?,
        down_global_scales: mem.uploaded(&down_global_scales_bytes)?,
    })
}

struct FusedExpertWeightsBuffers {
    packed: CudaDeviceAllocation,
    scales: CudaDeviceAllocation,
    acc_scales: CudaDeviceAllocation,
    down_global_scales: CudaDeviceAllocation,
}

struct FusedGateUpOutcome {
    packed: Vec<u8>,
    scales: Vec<u8>,
    rejected_invalid_scale: bool,
}

struct QuantizedSwigluOutputs {
    packed: Vec<u8>,
    scales: Vec<u8>,
}

struct UnfusedGateUpContext {
    token_rows: Nvfp4ActivationRowsAndBlockScales,
    token_count: NonZeroU32,
    grouped_row_token_indices: CudaDeviceRegion,
    weights: Nvfp4ExpertWeights,
    down_global_scales: CudaDeviceRegion,
    routing: ExpertRouting,
    expert_tiles: ExpertTiles,
    assignment_count: NonZeroU32,
    input_row_bytes: Nvfp4RowBytes,
    intermediate_cols: NonZeroU32,
    two_inter: NonZeroU32,
    intermediate_row_bytes: Nvfp4RowBytes,
}

#[test]
fn nvfp4_expert_fused_gate_up_swiglu_quantize_matches_unfused_launch_bit_for_bit() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let mem = KernelCaseDeviceMemory { device };
    let stream = CudaStream::new(device).unwrap();
    let routing = ExpertRouting {
        expert_count: NonZeroU32::new(3).unwrap(),
        experts_per_token: NonZeroU32::new(2).unwrap(),
    };
    let token_count = NonZeroU32::new(17).unwrap();
    let assignment_count = token_count.checked_mul(routing.experts_per_token).unwrap();
    let input_row_bytes = Nvfp4RowBytes::of_input_columns(NonZeroU32::new(512).unwrap()).unwrap();
    let intermediate_cols = NonZeroU32::new(64).unwrap();
    let two_inter = NonZeroU32::new(128).unwrap();
    let intermediate_row_bytes = Nvfp4RowBytes::of_input_columns(intermediate_cols).unwrap();

    let grouped = ExpertAssignmentsCase::cycling(token_count, routing)
        .kernel_grouped_assignments(mem, &kernels)
        .unwrap();
    let quantized_input = Nvfp4TokenRowsCase {
        input_rows: (0..(token_count.get() as usize)
            .saturating_mul(input_row_bytes.columns().get() as usize))
            .map(|idx| {
                let raw = u16::try_from(idx.wrapping_mul(17).wrapping_add(5) % 97).unwrap_or(0);
                (f32::from(raw) - 48.0_f32) * 0.03125_f32
            })
            .collect(),
        row_count: token_count,
        row_bytes: input_row_bytes,
        input_global_scale: Nvfp4InputGlobalScale::of_global_scale(131.0),
    }
    .kernel_quantized_rows(mem, &kernels)
    .unwrap();
    let weight_bufs =
        upload_test_expert_weights(mem, routing.expert_count.get(), two_inter, input_row_bytes)
            .unwrap();
    let ctx = UnfusedGateUpContext {
        token_rows: quantized_input.regions(),
        token_count,
        grouped_row_token_indices: *grouped.grouped_row_token_indices,
        weights: Nvfp4ExpertWeights {
            packed_rows: weight_bufs.packed.region,
            block_scale_rows: weight_bufs.scales.region,
            accumulator_scales: weight_bufs.acc_scales.region,
            output_columns_per_accumulator_scale: intermediate_cols,
        },
        down_global_scales: weight_bufs.down_global_scales.region,
        routing,
        expert_tiles: grouped.expert_tiles(),
        assignment_count,
        input_row_bytes,
        intermediate_cols,
        two_inter,
        intermediate_row_bytes,
    };

    let FusedGateUpOutcome {
        packed: fused_packed,
        scales: fused_scales,
        rejected_invalid_scale: rejected_invalid,
    } = run_fused_gate_up_swiglu_quantize(&kernels, &stream, mem, &ctx).unwrap();
    let QuantizedSwigluOutputs {
        packed: unfused_packed,
        scales: unfused_scales,
    } = run_unfused_gate_up_swiglu_quantize(&kernels, &stream, mem, &ctx).unwrap();

    assert_eq!(fused_packed, unfused_packed);
    assert_eq!(fused_scales, unfused_scales);
    assert!(rejected_invalid);
    stream.destroy(device).unwrap();
}
