use std::num::NonZeroU32;

use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_qwen4_moe_kernels::add_gated_shared_expert::AddGatedSharedExpert;
use mist_cuda_qwen4_moe_kernels::bf16_expert_linear_gathering_rows::Bf16ExpertLinearGatheringRows;
use mist_cuda_qwen4_moe_kernels::bf16_expert_linear_grouped_rows::Bf16ExpertLinearGroupedRows;
use mist_cuda_qwen4_moe_kernels::qwen4_moe_buffer_argument::Qwen4MoeBufferArgument;
use mist_cuda_qwen4_moe_kernels::qwen4_moe_kernels::Qwen4MoeKernels;
use mist_cuda_qwen4_moe_kernels::qwen4_moe_kernels_error::Qwen4MoeKernelsError;
use mist_cuda_qwen4_moe_kernels::qwen4_moe_launch::Qwen4MoeLaunch;
use mist_cuda_qwen4_moe_kernels::route_tokens_with_shared_gate::RouteTokensWithSharedGate;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_cuda_routed_experts_kernels::expert_tiles::ExpertTiles;

#[test]
fn qwen4_moe_buffer_argument_names_are_non_empty() {
    for argument in [
        Qwen4MoeBufferArgument::RouteRouterLogits,
        Qwen4MoeBufferArgument::RouteTokenInputRows,
        Qwen4MoeBufferArgument::RouteSharedExpertGateWeight,
        Qwen4MoeBufferArgument::RouteTokenExperts,
        Qwen4MoeBufferArgument::RouteTokenExpertRoutingWeights,
        Qwen4MoeBufferArgument::RouteSharedExpertGateScales,
        Qwen4MoeBufferArgument::AddGatedRoutedOutput,
        Qwen4MoeBufferArgument::AddGatedSharedOutput,
        Qwen4MoeBufferArgument::AddGatedSharedExpertGateScales,
        Qwen4MoeBufferArgument::AddGatedCombinedOutput,
        Qwen4MoeBufferArgument::Bf16ExpertTokenInputRows,
        Qwen4MoeBufferArgument::Bf16ExpertGroupedRowTokenIndices,
        Qwen4MoeBufferArgument::Bf16ExpertGroupedInputRows,
        Qwen4MoeBufferArgument::Bf16ExpertWeights,
        Qwen4MoeBufferArgument::Bf16ExpertTileExperts,
        Qwen4MoeBufferArgument::Bf16ExpertTileFirstRows,
        Qwen4MoeBufferArgument::Bf16ExpertTileRowCounts,
        Qwen4MoeBufferArgument::Bf16ExpertTileCount,
        Qwen4MoeBufferArgument::Bf16ExpertOutputRows,
    ] {
        assert_ne!(argument.to_string(), "");
    }
}

#[test]
fn qwen4_moe_kernels_reject_invalid_buffers_and_routing_geometry() {
    let device = CudaDevice::open_only_visible().unwrap();
    let stream = CudaStream::new(&device).unwrap();
    let kernels = Qwen4MoeKernels::load(&device).unwrap();
    let tiny = device.allocate_memory(2).unwrap();
    let big = device.allocate_memory(4096).unwrap();
    let four = NonZeroU32::new(4).unwrap();
    let two = NonZeroU32::new(2).unwrap();
    let eight = NonZeroU32::new(8).unwrap();
    let routing = ExpertRouting {
        expert_count: four,
        experts_per_token: two,
    };
    let tiles = ExpertTiles {
        experts: *big,
        first_rows: *big,
        row_counts: *big,
        count: *big,
    };

    for launch in [
        Qwen4MoeLaunch::RouteTokensWithSharedGate(RouteTokensWithSharedGate {
            router_logits: *tiny,
            token_input_rows: *big,
            shared_expert_gate_weight: *big,
            hidden_size: eight,
            expert_count: four,
            experts_per_token: two,
            token_count: four,
            token_experts: *big,
            token_expert_routing_weights: *big,
            shared_expert_gate_scales: *big,
        }),
        Qwen4MoeLaunch::AddGatedSharedExpert(AddGatedSharedExpert {
            routed_output: *tiny,
            shared_output: *big,
            shared_expert_gate_scales: *big,
            hidden_size: eight,
            token_count: four,
            combined_output: *big,
        }),
        Qwen4MoeLaunch::Bf16ExpertLinearGatheringRows(Bf16ExpertLinearGatheringRows {
            token_input_rows: *tiny,
            grouped_row_token_indices: *big,
            expert_weights: *big,
            expert_tiles: tiles,
            routing,
            token_count: four,
            assignment_count: eight,
            input_column_count: eight,
            output_column_count: eight,
            output_rows: *big,
        }),
        Qwen4MoeLaunch::Bf16ExpertLinearGroupedRows(Bf16ExpertLinearGroupedRows {
            grouped_input_rows: *tiny,
            expert_weights: *big,
            expert_tiles: tiles,
            routing,
            assignment_count: eight,
            input_column_count: eight,
            output_column_count: eight,
            output_rows: *big,
        }),
    ] {
        assert!(matches!(
            kernels.launch_on_stream(&device, &stream, &launch, DependentLaunch::AtCompletion),
            Err(Qwen4MoeKernelsError::BufferArgumentRejected(_))
        ));
    }

    assert!(matches!(
        kernels.launch_on_stream(
            &device,
            &stream,
            &Qwen4MoeLaunch::RouteTokensWithSharedGate(RouteTokensWithSharedGate {
                router_logits: *big,
                token_input_rows: *big,
                shared_expert_gate_weight: *big,
                hidden_size: eight,
                expert_count: two,
                experts_per_token: four,
                token_count: two,
                token_experts: *big,
                token_expert_routing_weights: *big,
                shared_expert_gate_scales: *big,
            }),
            DependentLaunch::AtCompletion,
        ),
        Err(Qwen4MoeKernelsError::RoutingGeometryUnsupported { .. })
    ));

    device.free_memory(big).unwrap();
    device.free_memory(tiny).unwrap();
    stream.destroy(&device).unwrap();
    kernels.unload(&device).unwrap();
    device.close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
