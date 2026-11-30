use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::kernel_launch_list_builder::KernelLaunchListBuilder;
use mist_cuda_kernels::readout_gather_count_expression::ReadoutGatherCountExpression;
use mist_cuda_kernels::readout_gather_counts::ReadoutGatherCounts;

#[test]
fn readout_gather_final_hidden_rows_exceeding_the_step_capacity_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let kernel_launch_list =
        KernelLaunchListBuilder::<ReadoutGatherCountExpression>::new(ReadoutGatherCounts {
            final_hidden_state_rows: NonZeroU32::new(4).unwrap(),
            readout_rows: NonZeroU32::new(2).unwrap(),
        })
        .finish();

    assert!(matches!(
        kernel_launch_list.launch_all_and_await(
            &kernels,
            ReadoutGatherCounts {
                final_hidden_state_rows: NonZeroU32::new(5).unwrap(),
                readout_rows: NonZeroU32::new(2).unwrap(),
            },
        ),
        Err(CudaKernelsError::ReadoutGatherFinalHiddenRowsExceedStepCapacity { .. })
    ));
}
