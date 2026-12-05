use mist_cuda_driver_api::cuda_device::CudaDevice;

#[test]
fn only_visible_device_is_released_once_its_last_handle_drops() {
    drop(CudaDevice::open_only_visible().unwrap());

    assert!(matches!(CudaDevice::verify_only_visible_released(), Ok(())));
}
