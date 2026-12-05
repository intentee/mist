use mist_cuda_device_release_check::cuda_device_release_check_error::CudaDeviceReleaseCheckError;
use mist_cuda_device_release_check::device_release_verified_after_failure::device_release_verified_after_failure;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;

use mist_cuda_device_release_check_tests::use_of_the_device_failure::UseOfTheDeviceFailure;

#[test]
fn failure_only_check_reports_a_failed_use_of_a_device_still_held() {
    let device = CudaDevice::open_only_visible().unwrap();

    assert!(matches!(
        device_release_verified_after_failure(
            Err::<u8, _>(UseOfTheDeviceFailure::Failed),
            UseOfTheDeviceFailure::ReleaseNotVerified
        ),
        Err(UseOfTheDeviceFailure::ReleaseNotVerified(
            CudaDeviceReleaseCheckError::UseFailedAndReleaseNotVerified {
                release_check_failure: CudaDriverError::PrimaryContextStillRetained { ordinal: 0 },
                ..
            }
        ))
    ));

    drop(device);
}
