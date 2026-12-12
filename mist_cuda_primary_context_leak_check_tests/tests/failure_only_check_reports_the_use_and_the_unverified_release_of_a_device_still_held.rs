use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_primary_context_leak_check::cuda_device_release_check_error::CudaDeviceReleaseCheckError;
use mist_cuda_primary_context_leak_check::device_release_verified_after_failure::device_release_verified_after_failure;

use mist_cuda_primary_context_leak_check_tests::use_or_release_check_failure::UseOrReleaseCheckFailure;

#[test]
fn failure_only_check_reports_the_use_and_the_unverified_release_of_a_device_still_held() {
    let device = CudaDevice::open_only_visible().unwrap();
    let verified = device_release_verified_after_failure(
        || Err::<u8, _>(UseOrReleaseCheckFailure::UseFailed),
        UseOrReleaseCheckFailure::ReleaseNotVerified,
    );

    assert!(
        matches!(
            &verified,
            Err(UseOrReleaseCheckFailure::ReleaseNotVerified(
                CudaDeviceReleaseCheckError::UseFailedAndReleaseNotVerified {
                    use_failure,
                    release_check_failure: CudaDriverError::PrimaryContextStillRetained { ordinal: 0 },
                }
            )) if matches!(**use_failure, UseOrReleaseCheckFailure::UseFailed)
        ),
        "{verified:?}"
    );

    drop(device);
}
