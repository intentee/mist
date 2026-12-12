use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_primary_context_leak_check::device_release_verified_after::device_release_verified_after;

use mist_cuda_primary_context_leak_check_tests::use_or_release_check_failure::UseOrReleaseCheckFailure;

#[test]
fn always_check_keeps_the_output_of_a_successful_use_of_a_released_device() {
    drop(CudaDevice::open_only_visible().unwrap());

    assert!(matches!(
        device_release_verified_after(
            || Ok::<u8, UseOrReleaseCheckFailure>(7),
            UseOrReleaseCheckFailure::ReleaseNotVerified
        ),
        Ok(7)
    ));
}
