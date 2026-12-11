use std::num::NonZeroUsize;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_pinned_host_allocation::CudaPinnedHostAllocation;

#[test]
fn pinned_host_allocation_larger_than_host_memory_is_rejected() {
    let device = CudaDevice::open_only_visible().unwrap();

    assert!(matches!(
        CudaPinnedHostAllocation::new(&device, NonZeroUsize::MAX),
        Err(CudaDriverError::PinnedHostMemoryNotAllocated {
            byte_count: usize::MAX,
            ..
        })
    ));

    device.close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
