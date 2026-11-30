use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::kernel_launch_list_builder::KernelLaunchListBuilder;
use mist_cuda_kernels::readout_program_count_expression::ReadoutProgramCountExpression;
use mist_cuda_kernels::readout_program_counts::ReadoutProgramCounts;

#[test]
fn readout_program_chunk_rows_exceeding_the_chunk_capacity_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let kernel_launch_list =
        KernelLaunchListBuilder::<ReadoutProgramCountExpression>::new(ReadoutProgramCounts {
            chunk_rows: NonZeroU32::new(4).unwrap(),
        })
        .finish();

    assert!(matches!(
        kernel_launch_list.launch_all_and_await(
            &kernels,
            ReadoutProgramCounts {
                chunk_rows: NonZeroU32::new(5).unwrap(),
            },
        ),
        Err(CudaKernelsError::ReadoutProgramChunkRowsExceedChunkCapacity { .. })
    ));
}
