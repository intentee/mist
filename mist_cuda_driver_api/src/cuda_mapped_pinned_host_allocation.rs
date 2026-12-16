use std::ffi::c_uint;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::num::NonZeroUsize;
use std::ptr;
use std::slice;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_device::CudaDevice;
use crate::cuda_driver_error::CudaDriverError;
use crate::cuda_status::CudaStatus;

/// `CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP` = `0x1 | 0x2` in CUDA 13.2's `cuda.h`.
const MEM_HOST_ALLOC_PORTABLE_DEVICEMAP_FLAGS: c_uint = 0x3;

#[link(name = "cuda")]
unsafe extern "C" {
    #[link_name = "cuMemFreeHost"]
    fn cu_mem_free_host(pointer: *mut c_void) -> c_uint;
    #[link_name = "cuMemHostAlloc"]
    fn cu_mem_host_alloc(pointer: *mut *mut c_void, byte_count: usize, flags: c_uint) -> c_uint;
    #[link_name = "cuMemHostGetDevicePointer_v2"]
    fn cu_mem_host_get_device_pointer(
        device_pointer: *mut u64,
        host_pointer: *mut c_void,
        flags: c_uint,
    ) -> c_uint;
}

/// Zero-initialized portable page-locked host allocation mapped into device address space.
///
/// Kernels and captured CUDA graphs read directly from [`Self::device_region`] over `PCIe` without
/// occupying device VRAM. Dropping frees the allocation; call [`Self::free`] to check driver status.
#[derive(Debug)]
pub struct CudaMappedPinnedHostAllocation {
    pointer: *mut u8,
    device_region: CudaDeviceRegion,
    context: *mut c_void,
}

unsafe impl Send for CudaMappedPinnedHostAllocation {}

unsafe impl Sync for CudaMappedPinnedHostAllocation {}

impl CudaMappedPinnedHostAllocation {
    /// Allocates and zero-initializes `byte_count` bytes of device-mapped page-locked host memory.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current, allocation fails, or the
    /// mapped device pointer cannot be obtained.
    pub fn new(device: &CudaDevice, byte_count: NonZeroUsize) -> Result<Self, CudaDriverError> {
        device.make_current().and_then(|()| {
            let mut host_pointer: *mut c_void = ptr::null_mut();

            CudaStatus::result_of(
                unsafe {
                    cu_mem_host_alloc(
                        &raw mut host_pointer,
                        byte_count.get(),
                        MEM_HOST_ALLOC_PORTABLE_DEVICEMAP_FLAGS,
                    )
                },
                |status| CudaDriverError::PinnedHostMemoryNotAllocated {
                    byte_count: byte_count.get(),
                    status,
                },
            )
            .and_then(|()| {
                let typed_pointer: *mut u8 = host_pointer.cast();
                let mut allocation = Self {
                    pointer: typed_pointer,
                    device_region: CudaDeviceRegion {
                        device_pointer: 0,
                        byte_count: byte_count.get(),
                    },
                    context: device.raw_context(),
                };
                let mut device_pointer: u64 = 0;
                let status = unsafe {
                    cu_mem_host_get_device_pointer(&raw mut device_pointer, host_pointer, 0)
                };

                CudaStatus::result_of(
                    status,
                    CudaDriverError::MappedPinnedHostDevicePointerNotObtained,
                )
                .map(|()| {
                    unsafe { ptr::write_bytes(typed_pointer, 0, byte_count.get()) };
                    allocation.device_region.device_pointer = device_pointer;
                    allocation
                })
            })
        })
    }

    /// Returns a mutable byte slice over the full mapped pinned host allocation.
    #[must_use]
    pub const fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { slice::from_raw_parts_mut(self.pointer, self.device_region.byte_count) }
    }

    /// Returns a byte slice over the full mapped pinned host allocation.
    #[must_use]
    pub const fn as_slice(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.pointer, self.device_region.byte_count) }
    }

    /// Returns the allocation size in bytes.
    #[must_use]
    pub const fn byte_count(&self) -> usize {
        self.device_region.byte_count
    }

    /// Returns the device-addressable region for direct GPU kernel and CUDA graph reads.
    #[must_use]
    pub const fn device_region(&self) -> CudaDeviceRegion {
        self.device_region
    }

    /// Frees the mapped pinned host allocation on `device`'s context and returns any driver error.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or freeing fails.
    pub fn free(self, device: &CudaDevice) -> Result<(), CudaDriverError> {
        device.make_current().and_then(|()| {
            let freed = ManuallyDrop::new(self);

            CudaStatus::result_of(
                unsafe { cu_mem_free_host(freed.pointer.cast()) },
                CudaDriverError::PinnedHostMemoryNotFreed,
            )
        })
    }
}

impl Drop for CudaMappedPinnedHostAllocation {
    fn drop(&mut self) {
        CudaDevice::set_raw_context_current(self.context);
        let _: c_uint = unsafe { cu_mem_free_host(self.pointer.cast()) };
    }
}
