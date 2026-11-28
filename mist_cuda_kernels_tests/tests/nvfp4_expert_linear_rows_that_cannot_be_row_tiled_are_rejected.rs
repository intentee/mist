use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::expert_routing::ExpertRouting;
use mist_cuda_kernels_tests::cuda_kernels_tests_error::CudaKernelsTestsError;
use mist_cuda_kernels_tests::expert_assignments_case::ExpertAssignmentsCase;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn nvfp4_expert_linear_rows_that_cannot_be_row_tiled_are_rejected() {
    let case = ExpertAssignmentsCase::cycling(
        NonZeroU32::new(3).unwrap(),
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
            NonZeroU32::new(48).unwrap(),
            NonZeroU32::new(8).unwrap(),
            NonZeroU32::new(8).unwrap(),
        ),
        Err(CudaKernelsTestsError::KernelNotRun(
            CudaKernelsError::Nvfp4ExpertLinearRowsNotRowTiled {
                input_column_count: 48,
                chunk_input_columns: 128,
            }
        ))
    ));
}
