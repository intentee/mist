use std::fmt;

use mist_cuda_device_release::device_released_after::device_released_after;
use mist_cuda_driver_api::cuda_device::CudaDevice;

#[test]
fn successful_use_of_a_released_device_keeps_its_output() {
    drop(CudaDevice::open_only_visible().unwrap());

    assert!(matches!(
        device_released_after(Ok::<u8, fmt::Error>(7)),
        Ok(7)
    ));
}
