use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::launch_sequence_builder::LaunchSequenceBuilder;
use mist_cuda_kernels::round_count::RoundCount;
use mist_cuda_kernels::round_counts::RoundCounts;

#[test]
fn round_page_table_entries_past_the_step_capacity_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let launch_sequence = LaunchSequenceBuilder::<RoundCount>::new(RoundCounts {
        tokens: NonZeroU32::new(4).unwrap(),
        sequences: NonZeroU32::new(2).unwrap(),
        page_table_entries: NonZeroU32::new(8).unwrap(),
    })
    .finish();

    assert!(matches!(
        launch_sequence.replay(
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
