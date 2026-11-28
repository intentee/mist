use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::expert_routing::ExpertRouting;
use mist_cuda_kernels_tests::expert_assignments_case::ExpertAssignmentsCase;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn nvfp4_expert_linear_row_tiles_cover_the_most_tiles_their_assignments_can_fill() {
    let case = ExpertAssignmentsCase {
        token_count: NonZeroU32::new(20).unwrap(),
        routing: ExpertRouting {
            expert_count: NonZeroU32::new(4).unwrap(),
            experts_per_token: NonZeroU32::new(1).unwrap(),
        },
        token_experts: vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3],
    };
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let [kernel_rows, expected_rows] = case
        .expert_projection_output_rows(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            &kernels,
            NonZeroU32::new(256).unwrap(),
            NonZeroU32::new(160).unwrap(),
            NonZeroU32::new(160).unwrap(),
        )
        .unwrap();

    assert_eq!(
        kernel_rows
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>(),
        expected_rows
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>()
    );
}
