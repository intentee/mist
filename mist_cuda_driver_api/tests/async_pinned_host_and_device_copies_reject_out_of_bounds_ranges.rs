use std::num::NonZeroUsize;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_pinned_host_allocation::CudaPinnedHostAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;

#[test]
fn async_pinned_host_and_device_copies_reject_out_of_bounds_ranges() {
    let device = CudaDevice::open_only_visible().unwrap();
    let mut host = CudaPinnedHostAllocation::new(&device, NonZeroUsize::new(16).unwrap()).unwrap();
    let small_device = device.allocate_memory(8).unwrap();
    let large_device = device.allocate_memory(32).unwrap();
    let stream = CudaStream::new(&device).unwrap();

    assert!(matches!(
        stream.copy_pinned_host_to_device_async(&device, &host, 12, &large_device, 0, 8),
        Err(CudaDriverError::PinnedHostRangeOutOfBounds {
            byte_offset: 12,
            byte_count: 8,
            allocation_byte_count: 16,
        })
    ));
    assert!(matches!(
        stream.copy_pinned_host_to_device_async(&device, &host, 0, &small_device, 4, 8),
        Err(CudaDriverError::CopyToDeviceRangeNotCarved(_))
    ));
    assert!(matches!(
        stream.copy_device_to_pinned_host_async(&device, &large_device, 0, &mut host, 12, 8),
        Err(CudaDriverError::PinnedHostRangeOutOfBounds {
            byte_offset: 12,
            byte_count: 8,
            allocation_byte_count: 16,
        })
    ));
    assert!(matches!(
        stream.copy_device_to_pinned_host_async(&device, &small_device, 4, &mut host, 0, 8),
        Err(CudaDriverError::CopyFromDeviceRangeNotCarved(_))
    ));
    assert!(matches!(
        stream.copy_device_to_device_async(&device, &small_device, &large_device),
        Err(
            CudaDriverError::CopyWithinDeviceBetweenRegionsOfDifferentSizes {
                source_byte_count: 8,
                destination_byte_count: 32,
            }
        )
    ));

    stream.destroy(&device).unwrap();
    host.free(&device).unwrap();
    device.free_memory(large_device).unwrap();
    device.free_memory(small_device).unwrap();
    device.close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
