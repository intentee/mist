use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_primary_context_leak_check::cuda_device_release_check_error::CudaDeviceReleaseCheckError;
use mist_cuda_primary_context_leak_check::device_release_verified_after::device_release_verified_after;

use mist_cuda_primary_context_leak_check_tests::use_or_release_check_failure::UseOrReleaseCheckFailure;

#[test]
fn always_check_reports_the_release_not_verified_after_a_successful_use_of_a_device_still_held() {
    let device = CudaDevice::open_only_visible().unwrap();

    assert!(matches!(
        device_release_verified_after(
            || Ok::<u8, UseOrReleaseCheckFailure>(7),
            UseOrReleaseCheckFailure::ReleaseNotVerified
        ),
        Err(UseOrReleaseCheckFailure::ReleaseNotVerified(
            CudaDeviceReleaseCheckError::UseSucceededAndReleaseNotVerified(
                CudaDriverError::PrimaryContextStillRetained { ordinal: 0 }
            )
        ))
    ));

    drop(device);
}
