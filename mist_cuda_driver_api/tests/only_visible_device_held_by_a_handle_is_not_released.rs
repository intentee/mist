use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;

#[test]
fn only_visible_device_held_by_a_handle_is_not_released() {
    let device = CudaDevice::open_only_visible().unwrap();

    assert!(matches!(
        CudaDevice::verify_only_visible_released(),
        Err(CudaDriverError::PrimaryContextStillRetained { ordinal: 0 })
    ));

    drop(device);
}
