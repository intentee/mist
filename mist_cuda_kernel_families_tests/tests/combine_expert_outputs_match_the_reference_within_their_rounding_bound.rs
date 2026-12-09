use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::combine_expert_outputs_case::CombineExpertOutputsCase;
use mist_cuda_kernel_families_tests::expert_assignments_case::ExpertAssignmentsCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::rounding_error_bound::RoundingErrorBound;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;

#[test]
fn combine_expert_outputs_match_the_reference_within_their_rounding_bound() {
    let experts_per_token = NonZeroU32::new(4).unwrap();
    let case = CombineExpertOutputsCase::seeded(
        ExpertAssignmentsCase::cycling(
            NonZeroU32::new(9).unwrap(),
            ExpertRouting {
                expert_count: NonZeroU32::new(6).unwrap(),
                experts_per_token,
            },
        ),
        NonZeroU32::new(1500).unwrap(),
    )
    .unwrap();
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let kernel_rows = case
        .kernel_output_rows(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            &kernels,
        )
        .unwrap();
    let [reference_rows, sums_of_absolute_terms] = case.reference_output_rows().unwrap();
    let bound = RoundingErrorBound {
        rounded_operation_count: experts_per_token.get() + 10,
    };

    assert!(
        kernel_rows
            .iter()
            .zip(reference_rows)
            .zip(sums_of_absolute_terms)
            .all(|((kernel, reference), sum_of_absolute_terms)| {
                (kernel - reference).abs()
                    <= bound.bf16_dot_product_absolute_tolerance(reference, sum_of_absolute_terms)
            })
    );
}
