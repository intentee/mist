use mist_cuda_device_release_check::device_release_verified_after::device_release_verified_after;
use mist_cuda_driver_api::cuda_device::CudaDevice;

use mist_cuda_device_release_check_tests::use_of_the_device_failure::UseOfTheDeviceFailure;

#[test]
fn failed_use_of_a_released_device_returns_the_use_failure_unchanged() {
    drop(CudaDevice::open_only_visible().unwrap());

    assert!(matches!(
        device_release_verified_after(
            Err::<u8, _>(UseOfTheDeviceFailure::Failed),
            UseOfTheDeviceFailure::ReleaseNotVerified
        ),
        Err(UseOfTheDeviceFailure::Failed)
    ));
}
