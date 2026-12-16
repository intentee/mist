use std::num::NonZeroUsize;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_mapped_pinned_host_allocation::CudaMappedPinnedHostAllocation;

#[test]
fn mapped_pinned_host_allocation_maps_into_device_memory_and_frees_cleanly() {
    let device = CudaDevice::open_only_visible().unwrap();
    let byte_count = NonZeroUsize::new(4096).unwrap();

    let oversized = CudaMappedPinnedHostAllocation::new(&device, NonZeroUsize::MAX);
    assert!(matches!(
        oversized,
        Err(CudaDriverError::PinnedHostMemoryNotAllocated { .. })
    ));

    let mut mapped = CudaMappedPinnedHostAllocation::new(&device, byte_count).unwrap();
    assert_eq!(mapped.byte_count(), 4096);
    assert!(mapped.as_slice().iter().all(|&byte| byte == 0));
    assert_eq!(mapped.device_region().byte_count, 4096);

    for (index, slot) in mapped.as_mut_slice().iter_mut().enumerate() {
        *slot = u8::try_from(index & 0xFF).unwrap_or(0);
    }

    let mut device_readback = vec![0_u8; 4096];
    device
        .copy_from_device(&mapped.device_region(), 0, &mut device_readback)
        .unwrap();
    assert_eq!(device_readback, mapped.as_slice());

    mapped.free(&device).unwrap();

    let dropped = CudaMappedPinnedHostAllocation::new(&device, byte_count).unwrap();
    drop(dropped);

    device.close().unwrap();
    CudaDevice::verify_only_visible_released().unwrap();
}
