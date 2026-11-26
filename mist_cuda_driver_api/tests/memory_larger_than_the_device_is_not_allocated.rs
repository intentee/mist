use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_properties::CudaDeviceProperties;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;

#[test]
fn memory_larger_than_the_device_is_not_allocated() {
    let device = CudaDevice::open(0).unwrap();
    let CudaDeviceProperties {
        total_memory_bytes, ..
    } = device.properties().unwrap();
    let byte_count = total_memory_bytes.saturating_add(1);

    assert!(matches!(
        device.allocate_memory(byte_count),
        Err(CudaDriverError::DeviceMemoryNotAllocated {
            byte_count: rejected_byte_count,
            status: CudaStatus { code: 2 }
        }) if rejected_byte_count == byte_count
    ));
}
