use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::kernel_launch_list_builder::KernelLaunchListBuilder;
use mist_cuda_kernels::readout_count_expression::ReadoutCountExpression;
use mist_cuda_kernels::readout_counts::ReadoutCounts;

#[test]
fn readout_final_hidden_rows_exceeding_the_step_capacity_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let kernel_launch_list =
        KernelLaunchListBuilder::<ReadoutCountExpression>::new(ReadoutCounts {
            final_hidden_rows: NonZeroU32::new(4).unwrap(),
            readout_rows: NonZeroU32::new(2).unwrap(),
        })
        .finish();

    assert!(matches!(
        kernel_launch_list.launch_all(
            &kernels,
            ReadoutCounts {
                final_hidden_rows: NonZeroU32::new(5).unwrap(),
                readout_rows: NonZeroU32::new(2).unwrap(),
            },
        ),
        Err(CudaKernelsError::ReadoutFinalHiddenRowsExceedStepCapacity { .. })
    ));
}
