use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::kernel_launch_list_builder::KernelLaunchListBuilder;
use mist_cuda_kernels::round_count_expression::RoundCountExpression;
use mist_cuda_kernels::round_counts::RoundCounts;

#[test]
fn round_page_table_entries_past_the_step_capacity_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let kernel_launch_list = KernelLaunchListBuilder::<RoundCountExpression>::new(RoundCounts {
        tokens: NonZeroU32::new(4).unwrap(),
        sequences: NonZeroU32::new(2).unwrap(),
        page_table_entries: NonZeroU32::new(8).unwrap(),
    })
    .finish();

    assert!(matches!(
        kernel_launch_list.launch_all(
            &kernels,
            RoundCounts {
                tokens: NonZeroU32::new(4).unwrap(),
                sequences: NonZeroU32::new(2).unwrap(),
                page_table_entries: NonZeroU32::new(9).unwrap(),
            },
        ),
        Err(CudaKernelsError::RoundPageTableEntriesPastStepCapacity { .. })
    ));
}
