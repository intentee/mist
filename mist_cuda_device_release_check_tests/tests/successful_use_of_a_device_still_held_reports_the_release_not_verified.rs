use mist_cuda_device_release_check::cuda_device_release_check_error::CudaDeviceReleaseCheckError;
use mist_cuda_device_release_check::device_release_verified_after::device_release_verified_after;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;

use mist_cuda_device_release_check_tests::use_of_the_device_failure::UseOfTheDeviceFailure;

#[test]
fn successful_use_of_a_device_still_held_reports_the_release_not_verified() {
    let device = CudaDevice::open_only_visible().unwrap();

    assert!(matches!(
        device_release_verified_after(
            Ok::<u8, UseOfTheDeviceFailure>(7),
            UseOfTheDeviceFailure::ReleaseNotVerified
        ),
        Err(UseOfTheDeviceFailure::ReleaseNotVerified(
            CudaDeviceReleaseCheckError::UseSucceededAndReleaseNotVerified(
                CudaDriverError::PrimaryContextStillRetained { ordinal: 0 }
            )
        ))
    ));

    drop(device);
}
