use mist_cuda_device_release_check::cuda_device_release_check_error::CudaDeviceReleaseCheckError;
use mist_cuda_device_release_check::device_release_verified_after_failure::device_release_verified_after_failure;
use mist_cuda_driver_api::cuda_device::CudaDevice;

use mist_cuda_device_release_check_tests::use_of_the_device_failure::UseOfTheDeviceFailure;

#[test]
fn failed_use_is_checked_for_the_release_of_the_device() {
    let device = CudaDevice::open_only_visible().unwrap();

    assert!(matches!(
        device_release_verified_after_failure(
            Err::<u8, _>(UseOfTheDeviceFailure::Failed),
            UseOfTheDeviceFailure::ReleaseNotVerified
        ),
        Err(UseOfTheDeviceFailure::ReleaseNotVerified(
            CudaDeviceReleaseCheckError::UseFailedAndReleaseNotVerified { .. }
        ))
    ));

    drop(device);
}
