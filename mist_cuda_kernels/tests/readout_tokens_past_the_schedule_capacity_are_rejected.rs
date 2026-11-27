use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::launch_schedule_builder::LaunchScheduleBuilder;
use mist_cuda_kernels::readout_count::ReadoutCount;
use mist_cuda_kernels::readout_counts::ReadoutCounts;

#[test]
fn readout_tokens_past_the_schedule_capacity_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let schedule = LaunchScheduleBuilder::<ReadoutCount>::new(ReadoutCounts {
        tokens: NonZeroU32::new(4).unwrap(),
        readout_rows: NonZeroU32::new(2).unwrap(),
    })
    .finish();

    assert!(matches!(
        schedule.run(
            &kernels,
            ReadoutCounts {
                tokens: NonZeroU32::new(5).unwrap(),
                readout_rows: NonZeroU32::new(2).unwrap(),
            },
        ),
        Err(CudaKernelsError::RoundTokensPastScheduleCapacity { .. })
    ));
}
