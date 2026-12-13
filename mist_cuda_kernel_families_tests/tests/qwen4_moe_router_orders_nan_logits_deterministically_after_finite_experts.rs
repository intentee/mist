use std::num::NonZeroU32;

use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_qwen4_moe_kernels::qwen4_moe_launch::Qwen4MoeLaunch;
use mist_cuda_qwen4_moe_kernels::route_tokens_with_shared_gate::RouteTokensWithSharedGate;

#[test]
fn qwen4_moe_router_orders_nan_logits_deterministically_after_finite_experts() {
    let device = CudaDevice::open_only_visible().unwrap();
    let kernels = KernelFamilies::load(device).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };

    let expert_count = 64_usize;
    let experts_per_token = 8_usize;
    let hidden_size = 8_usize;
    let token_count = 2_usize;

    let mut router_logits = vec![f32::NAN; token_count * expert_count];
    for (expert, logit) in [(3_usize, 1.0_f32), (17, 4.0), (42, 2.5), (60, -5.0)] {
        if let Some(slot) = router_logits.get_mut(expert_count.saturating_add(expert)) {
            *slot = logit;
        }
    }
    let router_logit_bytes: Vec<u8> = router_logits
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();

    let router_logits_dev = mem.uploaded(&router_logit_bytes).unwrap();
    let token_inputs_dev = mem
        .uploaded(&vec![0_u8; token_count * hidden_size * size_of::<u16>()])
        .unwrap();
    let shared_gate_weight_dev = mem
        .uploaded(&vec![0_u8; hidden_size * size_of::<u16>()])
        .unwrap();
    let token_experts_dev = mem
        .allocated(token_count * experts_per_token * size_of::<u32>())
        .unwrap();
    let routing_weights_dev = mem
        .allocated(token_count * experts_per_token * size_of::<f32>())
        .unwrap();
    let shared_gate_scales_dev = mem.allocated(token_count * size_of::<f32>()).unwrap();

    kernels
        .qwen4_moe()
        .launch_on_stream(
            device,
            &stream,
            &Qwen4MoeLaunch::RouteTokensWithSharedGate(RouteTokensWithSharedGate {
                router_logits: router_logits_dev.region,
                token_input_rows: token_inputs_dev.region,
                shared_expert_gate_weight: shared_gate_weight_dev.region,
                hidden_size: NonZeroU32::new(8).unwrap(),
                expert_count: NonZeroU32::new(64).unwrap(),
                experts_per_token: NonZeroU32::new(8).unwrap(),
                token_count: NonZeroU32::new(2).unwrap(),
                token_experts: token_experts_dev.region,
                token_expert_routing_weights: routing_weights_dev.region,
                shared_expert_gate_scales: shared_gate_scales_dev.region,
            }),
            DependentLaunch::AtCompletion,
        )
        .unwrap();
    stream.synchronize(device).unwrap();

    let experts = mem.downloaded_u32s(&token_experts_dev).unwrap();
    assert_eq!(
        experts,
        vec![0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 17, 42, 60]
    );

    for alloc in [
        shared_gate_scales_dev,
        routing_weights_dev,
        token_experts_dev,
        shared_gate_weight_dev,
        token_inputs_dev,
        router_logits_dev,
    ] {
        device.free_memory(alloc).unwrap();
    }
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
