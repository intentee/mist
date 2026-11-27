use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;

#[test]
fn read_past_the_allocation_is_rejected() {
    let device = CudaDevice::open(0).unwrap();
    let allocation = device.allocate_memory(8).unwrap();

    assert!(matches!(
        device.copy_from_device(&allocation, 6, &mut [0; 4]),
        Err(CudaDriverError::CopyFromDeviceRangeOutsideRegion(
            CudaDeviceRegionError::SubRegionOutsideRegion {
                byte_offset: 6,
                byte_count: 4,
                region_byte_count: 8
            }
        ))
    ));
}
