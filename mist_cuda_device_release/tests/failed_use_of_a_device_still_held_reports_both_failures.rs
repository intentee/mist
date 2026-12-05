use std::fmt;

use mist_cuda_device_release::cuda_device_release_error::CudaDeviceReleaseError;
use mist_cuda_device_release::device_released_after::device_released_after;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;

#[test]
fn failed_use_of_a_device_still_held_reports_both_failures() {
    let device = CudaDevice::open_only_visible().unwrap();

    assert!(matches!(
        device_released_after(Err::<u8, fmt::Error>(fmt::Error)),
        Err(CudaDeviceReleaseError::UseFailedAndNotReleased {
            use_failure: fmt::Error,
            release_failure: CudaDriverError::PrimaryContextStillRetained { ordinal: 0 },
        })
    ));

    drop(device);
}
