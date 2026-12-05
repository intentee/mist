use std::fmt;

use mist_cuda_device_release::cuda_device_release_error::CudaDeviceReleaseError;
use mist_cuda_device_release::device_released_after::device_released_after;
use mist_cuda_driver_api::cuda_device::CudaDevice;

#[test]
fn failed_use_of_a_released_device_reports_the_use() {
    drop(CudaDevice::open_only_visible().unwrap());

    assert!(matches!(
        device_released_after(Err::<u8, fmt::Error>(fmt::Error)),
        Err(CudaDeviceReleaseError::UseFailed(fmt::Error))
    ));
}
