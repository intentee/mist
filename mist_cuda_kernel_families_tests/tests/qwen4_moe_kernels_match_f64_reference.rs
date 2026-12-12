use std::error::Error;
use std::num::NonZeroU32;

use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::bf16_rounding::Bf16Rounding;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_qwen4_moe_kernels::add_gated_shared_expert::AddGatedSharedExpert;
use mist_cuda_qwen4_moe_kernels::bf16_expert_linear_gathering_rows::Bf16ExpertLinearGatheringRows;
use mist_cuda_qwen4_moe_kernels::bf16_expert_linear_grouped_rows::Bf16ExpertLinearGroupedRows;
use mist_cuda_qwen4_moe_kernels::qwen4_moe_launch::Qwen4MoeLaunch;
use mist_cuda_qwen4_moe_kernels::route_tokens_with_shared_gate::RouteTokensWithSharedGate;
use mist_cuda_routed_experts_kernels::combine_expert_outputs::CombineExpertOutputs;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_cuda_routed_experts_kernels::expert_tiles::ExpertTiles;
use mist_cuda_routed_experts_kernels::group_expert_assignments::GroupExpertAssignments;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_f64_vector_math::sigmoid::sigmoid;

fn reference_moe_outputs(
    inputs: &[f64],
    up_weights: &[f64],
    down_weights: &[f64],
    shared_out: &[f64],
    shared_logits: &[f32],
    chosen: &[ChosenExpert],
) -> Vec<f64> {
    let mut expected = Vec::with_capacity(16);
    for token in 0_usize..2 {
        let mut combined = [0.0_f64; 8];
        for slot in 0_usize..2 {
            let ChosenExpert { expert, weight } = chosen
                .get(token.saturating_mul(2).saturating_add(slot))
                .copied()
                .unwrap_or(ChosenExpert {
                    expert: 0,
                    weight: 0.0,
                });
            let mut mid = [0.0_f64; 4];
            for (mid_col, mid_slot) in mid.iter_mut().enumerate() {
                let mut sum = 0.0_f64;
                for in_col in 0_usize..8 {
                    let input_val = inputs
                        .get(token.saturating_mul(8).saturating_add(in_col))
                        .copied()
                        .unwrap_or(0.0);
                    let weight_idx = expert
                        .saturating_mul(4)
                        .saturating_add(mid_col)
                        .saturating_mul(8)
                        .saturating_add(in_col);
                    let weight_val = up_weights.get(weight_idx).copied().unwrap_or(0.0);
                    sum = input_val.mul_add(weight_val, sum);
                }
                *mid_slot = sum;
            }
            for (out_col, acc) in combined.iter_mut().enumerate() {
                let mut down_sum = 0.0_f64;
                for (mid_col, &mid_val) in mid.iter().enumerate() {
                    let weight_idx = expert
                        .saturating_mul(8)
                        .saturating_add(out_col)
                        .saturating_mul(4)
                        .saturating_add(mid_col);
                    let weight_val = down_weights.get(weight_idx).copied().unwrap_or(0.0);
                    down_sum = mid_val.mul_add(weight_val, down_sum);
                }
                *acc = weight.mul_add(down_sum, *acc);
            }
        }
        let shared_gate = sigmoid(f64::from(shared_logits.get(token).copied().unwrap_or(0.0)));
        for (col, &routed_val) in combined.iter().enumerate() {
            let shared_val = shared_out
                .get(token.saturating_mul(8).saturating_add(col))
                .copied()
                .unwrap_or(0.0);
            expected.push(shared_gate.mul_add(shared_val, routed_val));
        }
    }
    expected
}

fn allocate_moe_scratch(
    mem: KernelCaseDeviceMemory<'_>,
) -> Result<MoeScratchBuffers, Box<dyn Error>> {
    Ok(MoeScratchBuffers {
        token_experts: mem.allocated(16)?,
        routing_weights: mem.allocated(16)?,
        shared_gate: mem.allocated(8)?,
        grouped_token_idx: mem.allocated(16)?,
        assign_grouped_idx: mem.allocated(16)?,
        tile_experts: mem.allocated(16)?,
        tile_first: mem.allocated(16)?,
        tile_rows: mem.allocated(16)?,
        tile_count: mem.allocated(4)?,
        mid_out: mem.allocated(32)?,
        expert_out: mem.allocated(64)?,
        routed_out: mem.allocated(32)?,
        combined_out: mem.allocated(32)?,
    })
}

fn free_moe_scratch(
    device: &CudaDevice,
    MoeScratchBuffers {
        token_experts,
        routing_weights,
        shared_gate,
        grouped_token_idx,
        assign_grouped_idx,
        tile_experts,
        tile_first,
        tile_rows,
        tile_count,
        mid_out,
        expert_out,
        routed_out,
        combined_out,
    }: MoeScratchBuffers,
) -> Result<(), Box<dyn Error>> {
    for alloc in [
        combined_out,
        routed_out,
        expert_out,
        mid_out,
        tile_count,
        tile_rows,
        tile_first,
        tile_experts,
        assign_grouped_idx,
        grouped_token_idx,
        shared_gate,
        routing_weights,
        token_experts,
    ] {
        device.free_memory(alloc)?;
    }
    Ok(())
}

fn run_bf16_experts_and_combine(
    kernels: &KernelFamilies,
    stream: &CudaStream,
    MoeRunInputs {
        inputs_dev,
        up_weights_dev,
        down_weights_dev,
        shared_out_dev,
        scratch:
            MoeScratchBuffers {
                token_experts,
                routing_weights,
                shared_gate,
                grouped_token_idx,
                assign_grouped_idx,
                tile_experts,
                tile_first,
                tile_rows,
                tile_count,
                mid_out,
                expert_out,
                routed_out,
                combined_out,
            },
    }: &MoeRunInputs<'_>,
) -> Result<(), Box<dyn Error>> {
    let device = kernels.device();
    let two = NonZeroU32::new(2).ok_or("zero")?;
    let four = NonZeroU32::new(4).ok_or("zero")?;
    let eight = NonZeroU32::new(8).ok_or("zero")?;
    let routing = ExpertRouting {
        expert_count: four,
        experts_per_token: two,
    };
    let tiles = ExpertTiles {
        experts: tile_experts.region,
        first_rows: tile_first.region,
        row_counts: tile_rows.region,
        count: tile_count.region,
    };

    let block_histograms = device.allocate_memory(64)?;
    kernels.routed_experts().group_expert_assignments(
        device,
        GroupExpertAssignments {
            token_experts: token_experts.region,
            routing,
            token_count: two,
            grouped_row_token_indices: grouped_token_idx.region,
            assignment_grouped_row_indices: assign_grouped_idx.region,
            block_histograms: block_histograms.region,
            expert_tiles: tiles,
        },
    )?;
    device.free_memory(block_histograms)?;

    for launch in [
        Qwen4MoeLaunch::Bf16ExpertLinearGatheringRows(Bf16ExpertLinearGatheringRows {
            token_input_rows: inputs_dev.region,
            grouped_row_token_indices: grouped_token_idx.region,
            expert_weights: up_weights_dev.region,
            expert_tiles: tiles,
            routing,
            token_count: two,
            assignment_count: four,
            input_column_count: eight,
            output_column_count: four,
            output_rows: mid_out.region,
        }),
        Qwen4MoeLaunch::Bf16ExpertLinearGroupedRows(Bf16ExpertLinearGroupedRows {
            grouped_input_rows: mid_out.region,
            expert_weights: down_weights_dev.region,
            expert_tiles: tiles,
            routing,
            assignment_count: four,
            input_column_count: four,
            output_column_count: eight,
            output_rows: expert_out.region,
        }),
    ] {
        kernels.qwen4_moe().launch_on_stream(
            device,
            stream,
            &launch,
            DependentLaunch::AtCompletion,
        )?;
    }
    stream.synchronize(device)?;

    kernels.routed_experts().combine_expert_outputs(
        device,
        CombineExpertOutputs {
            token_expert_routing_weights: routing_weights.region,
            assignment_grouped_row_indices: assign_grouped_idx.region,
            expert_output_rows: expert_out.region,
            experts_per_token: routing.experts_per_token,
            column_count: eight,
            token_count: two,
            output_rows: routed_out.region,
        },
    )?;
    kernels.qwen4_moe().launch_on_stream(
        device,
        stream,
        &Qwen4MoeLaunch::AddGatedSharedExpert(AddGatedSharedExpert {
            routed_output: routed_out.region,
            shared_output: shared_out_dev.region,
            shared_expert_gate_scales: shared_gate.region,
            hidden_size: eight,
            token_count: two,
            combined_output: combined_out.region,
        }),
        DependentLaunch::AtCompletion,
    )?;
    stream.synchronize(device)?;
    Ok(())
}

fn build_moe_host_fixtures() -> MoeHostFixtures {
    let spread = |len: u16, modulo: u16, bias: f32, scale: f32| -> Vec<f32> {
        (0_u16..len)
            .map(|index| (f32::from(index.checked_rem(modulo).unwrap_or(0)) - bias) * scale)
            .collect()
    };
    MoeHostFixtures {
        router_logits: [0.5_f32, 1.5, 1.5, -0.5, 2.0, -1.0, 0.0, 1.0],
        shared_gate_weight: [0.25_f32, -0.5, 0.75, -0.25, 0.5, -0.75, 0.25, 0.5],
        inputs: spread(16, 7, 3.0, 0.25),
        up_weights: spread(128, 9, 4.0, 0.15),
        down_weights: spread(128, 5, 2.0, 0.2),
        shared_out: spread(16, 11, 5.0, 0.1),
    }
}

fn chosen_experts_fixture() -> [ChosenExpert; 4] {
    let weight_t1_0 = 1.0_f64 / (1.0_f64 + (-1.0_f64).exp());
    [
        ChosenExpert {
            expert: 1,
            weight: 0.5,
        },
        ChosenExpert {
            expert: 2,
            weight: 0.5,
        },
        ChosenExpert {
            expert: 0,
            weight: weight_t1_0,
        },
        ChosenExpert {
            expert: 3,
            weight: 1.0_f64 - weight_t1_0,
        },
    ]
}

fn shared_gate_logits_f32(inputs: &[f32], gate_weight: &[f32]) -> [f32; 2] {
    [0_usize, 1].map(|token| {
        let start = token.saturating_mul(8);
        inputs
            .get(start..start.saturating_add(8))
            .unwrap_or(&[])
            .iter()
            .zip(gate_weight)
            .map(|(&lhs, &rhs)| lhs * rhs)
            .sum()
    })
}

struct MoeHostFixtures {
    router_logits: [f32; 8],
    shared_gate_weight: [f32; 8],
    inputs: Vec<f32>,
    up_weights: Vec<f32>,
    down_weights: Vec<f32>,
    shared_out: Vec<f32>,
}

#[derive(Clone, Copy)]
struct ChosenExpert {
    expert: usize,
    weight: f64,
}

struct MoeScratchBuffers {
    token_experts: CudaDeviceAllocation,
    routing_weights: CudaDeviceAllocation,
    shared_gate: CudaDeviceAllocation,
    grouped_token_idx: CudaDeviceAllocation,
    assign_grouped_idx: CudaDeviceAllocation,
    tile_experts: CudaDeviceAllocation,
    tile_first: CudaDeviceAllocation,
    tile_rows: CudaDeviceAllocation,
    tile_count: CudaDeviceAllocation,
    mid_out: CudaDeviceAllocation,
    expert_out: CudaDeviceAllocation,
    routed_out: CudaDeviceAllocation,
    combined_out: CudaDeviceAllocation,
}

struct MoeRunInputs<'dev> {
    inputs_dev: &'dev CudaDeviceAllocation,
    up_weights_dev: &'dev CudaDeviceAllocation,
    down_weights_dev: &'dev CudaDeviceAllocation,
    shared_out_dev: &'dev CudaDeviceAllocation,
    scratch: &'dev MoeScratchBuffers,
}

#[test]
fn qwen4_route_bf16_experts_and_gated_shared_add_match_f64_reference() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };

    let MoeHostFixtures {
        router_logits: router_logits_host,
        shared_gate_weight: shared_gate_weight_host,
        inputs: inputs_host,
        up_weights: up_weights_host,
        down_weights: down_weights_host,
        shared_out: shared_out_host,
    } = build_moe_host_fixtures();

    let to_f32_bytes =
        |values: &[f32]| -> Vec<u8> { values.iter().copied().flat_map(f32::to_le_bytes).collect() };
    let upload_bf16 = |values: &[f32]| mem.uploaded(&Bf16Dtype.encode_from_f32(values)).unwrap();
    let router_logits_dev = mem.uploaded(&to_f32_bytes(&router_logits_host)).unwrap();
    let shared_gate_weight_dev = upload_bf16(&shared_gate_weight_host);
    let inputs_dev = upload_bf16(&inputs_host);
    let up_weights_dev = upload_bf16(&up_weights_host);
    let down_weights_dev = upload_bf16(&down_weights_host);
    let shared_out_dev = upload_bf16(&shared_out_host);
    let scratch = allocate_moe_scratch(mem).unwrap();

    kernels
        .qwen4_moe()
        .launch_on_stream(
            device,
            &stream,
            &Qwen4MoeLaunch::RouteTokensWithSharedGate(RouteTokensWithSharedGate {
                router_logits: *router_logits_dev,
                token_input_rows: *inputs_dev,
                shared_expert_gate_weight: *shared_gate_weight_dev,
                hidden_size: NonZeroU32::new(8).unwrap(),
                expert_count: NonZeroU32::new(4).unwrap(),
                experts_per_token: NonZeroU32::new(2).unwrap(),
                token_count: NonZeroU32::new(2).unwrap(),
                token_experts: *scratch.token_experts,
                token_expert_routing_weights: *scratch.routing_weights,
                shared_expert_gate_scales: *scratch.shared_gate,
            }),
            DependentLaunch::AtCompletion,
        )
        .unwrap();
    stream.synchronize(device).unwrap();
    assert_eq!(
        mem.downloaded_u32s(&scratch.token_experts).unwrap(),
        vec![1, 2, 0, 3]
    );

    run_bf16_experts_and_combine(
        &kernels,
        &stream,
        &MoeRunInputs {
            inputs_dev: &inputs_dev,
            up_weights_dev: &up_weights_dev,
            down_weights_dev: &down_weights_dev,
            shared_out_dev: &shared_out_dev,
            scratch: &scratch,
        },
    )
    .unwrap();

    let expected = reference_moe_outputs(
        &Bf16Rounding::rounded_values(&inputs_host).unwrap(),
        &Bf16Rounding::rounded_values(&up_weights_host).unwrap(),
        &Bf16Rounding::rounded_values(&down_weights_host).unwrap(),
        &Bf16Rounding::rounded_values(&shared_out_host).unwrap(),
        &shared_gate_logits_f32(&inputs_host, &shared_gate_weight_host),
        &chosen_experts_fixture(),
    );
    let actual = mem.downloaded(&scratch.combined_out, &Bf16Dtype).unwrap();
    let max_diff = actual
        .iter()
        .zip(expected.iter())
        .map(|(&act, &exp)| (act - exp).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_diff < 1.5e-2_f64, "max_diff={max_diff}");

    free_moe_scratch(device, scratch).unwrap();
    for alloc in [
        shared_out_dev,
        down_weights_dev,
        up_weights_dev,
        inputs_dev,
        shared_gate_weight_dev,
        router_logits_dev,
    ] {
        device.free_memory(alloc).unwrap();
    }
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
