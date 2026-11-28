use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::expert_routing::ExpertRouting;
use mist_cuda_kernels_tests::cuda_kernels_tests_error::CudaKernelsTestsError;
use mist_cuda_kernels_tests::expert_assignments_case::ExpertAssignmentsCase;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn nvfp4_expert_global_scales_shared_across_partial_tiles_are_rejected() {
    let case = ExpertAssignmentsCase::cycling(
        NonZeroU32::new(4).unwrap(),
        ExpertRouting {
            expert_count: NonZeroU32::new(2).unwrap(),
            experts_per_token: NonZeroU32::MIN,
        },
    );
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();

    assert!(matches!(
        case.expert_projection_output_rows(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            &kernels,
            NonZeroU32::new(256).unwrap(),
            NonZeroU32::new(160).unwrap(),
            NonZeroU32::new(80).unwrap(),
        ),
        Err(CudaKernelsTestsError::KernelNotRun(
            CudaKernelsError::Nvfp4ExpertGlobalScaleColumnsNotWholeTiles {
                columns_per_global_scale: 80,
                output_column_count: 160,
                tile_column_count: 32,
            }
        ))
    ));
}
