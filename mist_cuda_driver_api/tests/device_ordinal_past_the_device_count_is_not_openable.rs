use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;

#[test]
fn device_ordinal_past_the_device_count_is_not_openable() {
    assert!(matches!(
        CudaDevice::open(i32::MAX),
        Err(CudaDriverError::DeviceNotOpenable {
            ordinal: i32::MAX,
            status: CudaStatus { code: 101 }
        })
    ));
}
