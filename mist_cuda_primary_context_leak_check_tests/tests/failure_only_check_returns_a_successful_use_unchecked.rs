use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_primary_context_leak_check::device_release_verified_after_failure::device_release_verified_after_failure;

use mist_cuda_primary_context_leak_check_tests::use_or_release_check_failure::UseOrReleaseCheckFailure;

#[test]
fn failure_only_check_returns_a_successful_use_unchecked() {
    let device = CudaDevice::open_only_visible().unwrap();

    assert!(matches!(
        device_release_verified_after_failure(
            || Ok::<u8, UseOrReleaseCheckFailure>(7),
            UseOrReleaseCheckFailure::ReleaseNotVerified
        ),
        Ok(7)
    ));

    drop(device);
}
