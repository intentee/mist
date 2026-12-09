use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::expert_routing_case::ExpertRoutingCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::rounding_error_bound::RoundingErrorBound;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;

#[test]
fn route_tokens_weigh_their_experts_within_their_rounding_bound() {
    let experts_per_token = NonZeroU32::new(8).unwrap();
    let case = ExpertRoutingCase::seeded(
        NonZeroU32::new(37).unwrap(),
        ExpertRouting {
            expert_count: NonZeroU32::new(256).unwrap(),
            experts_per_token,
        },
    )
    .unwrap();
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let bound = RoundingErrorBound {
        rounded_operation_count: experts_per_token.get() + 10,
    };
    let tolerance = bound.f32_gamma() + bound.f64_gamma();

    assert!(
        case.kernel_routed_tokens(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            &kernels
        )
        .unwrap()
        .iter()
        .zip(case.reference_routed_tokens().unwrap())
        .all(|(kernel, reference)| {
            kernel.weights.iter().zip(&reference.weights).all(
                |(kernel_weight, reference_weight)| {
                    (kernel_weight - reference_weight).abs() <= tolerance * reference_weight
                },
            )
        })
    );
}
