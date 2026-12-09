use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::expert_routing_case::ExpertRoutingCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::routed_token::RoutedToken;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;

#[test]
fn route_tokens_select_the_highest_logits_with_ties_to_the_lower_expert() {
    let case = ExpertRoutingCase::seeded(
        NonZeroU32::new(37).unwrap(),
        ExpertRouting {
            expert_count: NonZeroU32::new(256).unwrap(),
            experts_per_token: NonZeroU32::new(8).unwrap(),
        },
    )
    .unwrap();
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let experts_of = |routed_tokens: Vec<RoutedToken>| {
        routed_tokens
            .into_iter()
            .map(|RoutedToken { experts, .. }| experts)
            .collect::<Vec<Vec<usize>>>()
    };

    assert_eq!(
        experts_of(
            case.kernel_routed_tokens(
                KernelCaseDeviceMemory {
                    device: kernels.device(),
                },
                &kernels
            )
            .unwrap()
        ),
        experts_of(case.reference_routed_tokens().unwrap())
    );
}
