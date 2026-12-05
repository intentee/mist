use mist_cuda_device_release_check::device_release_verified_after_failure::device_release_verified_after_failure;
use mist_cuda_driver_api::cuda_device::CudaDevice;

use mist_cuda_device_release_check_tests::use_of_the_device_failure::UseOfTheDeviceFailure;

#[test]
fn successful_use_of_a_device_it_still_holds_is_not_checked() {
    let device = CudaDevice::open_only_visible().unwrap();

    assert!(matches!(
        device_release_verified_after_failure(
            Ok::<u8, UseOfTheDeviceFailure>(7),
            UseOfTheDeviceFailure::ReleaseNotVerified
        ),
        Ok(7)
    ));

    drop(device);
}
