use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;

#[test]
fn copy_within_the_device_between_regions_of_different_sizes_is_rejected() {
    let device = CudaDevice::open(0).unwrap();
    let allocation = device.allocate_memory(6).unwrap();

    assert!(matches!(
        device.copy_within_device(
            &allocation.sub_region(0, 3).unwrap(),
            &allocation.sub_region(3, 2).unwrap(),
        ),
        Err(
            CudaDriverError::CopyWithinDeviceBetweenRegionsOfDifferentSizes {
                source_byte_count: 3,
                destination_byte_count: 2,
            }
        )
    ));
}
