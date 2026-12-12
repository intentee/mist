use std::ffi::c_uint;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::num::NonZeroUsize;
use std::ptr;
use std::slice;
use std::sync::atomic::AtomicU8;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use crate::cuda_device::CudaDevice;
use crate::cuda_driver_error::CudaDriverError;
use crate::cuda_status::CudaStatus;

/// `CU_MEMHOSTALLOC_PORTABLE` = `0x1` in CUDA 13.2's `cuda.h`.
const MEM_HOST_ALLOC_PORTABLE_FLAG: c_uint = 0x1;

#[link(name = "cuda")]
unsafe extern "C" {
    #[link_name = "cuMemFreeHost"]
    fn cu_mem_free_host(pointer: *mut c_void) -> c_uint;
    #[link_name = "cuMemHostAlloc"]
    fn cu_mem_host_alloc(pointer: *mut *mut c_void, byte_count: usize, flags: c_uint) -> c_uint;
}

/// Zero-initialized portable page-locked host allocation (`CU_MEMHOSTALLOC_PORTABLE`).
///
/// Dropping frees the allocation without surfacing errors; call [`Self::free`] on an active [`CudaDevice`] to check status.
/// Callers queueing asynchronous DMA copies must keep this allocation alive and avoid conflicting host accesses until the stream or event completes.
#[derive(Debug)]
pub struct CudaPinnedHostAllocation {
    pointer: *mut u8,
    byte_count: usize,
    context: *mut c_void,
}

unsafe impl Send for CudaPinnedHostAllocation {}

unsafe impl Sync for CudaPinnedHostAllocation {}

impl CudaPinnedHostAllocation {
    /// Allocates and zero-initializes `byte_count` bytes of portable page-locked host memory.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or allocation fails.
    pub fn new(device: &CudaDevice, byte_count: NonZeroUsize) -> Result<Self, CudaDriverError> {
        device.make_current().and_then(|()| {
            let mut pointer: *mut c_void = ptr::null_mut();

            CudaStatus::result_of(
                unsafe {
                    cu_mem_host_alloc(
                        &raw mut pointer,
                        byte_count.get(),
                        MEM_HOST_ALLOC_PORTABLE_FLAG,
                    )
                },
                |status| CudaDriverError::PinnedHostMemoryNotAllocated {
                    byte_count: byte_count.get(),
                    status,
                },
            )
            .map(|()| {
                let typed_pointer: *mut u8 = pointer.cast();

                unsafe { ptr::write_bytes(typed_pointer, 0, byte_count.get()) };

                Self {
                    pointer: typed_pointer,
                    byte_count: byte_count.get(),
                    context: device.raw_context(),
                }
            })
        })
    }

    /// Returns a mutable byte slice over the full pinned host allocation.
    #[must_use]
    pub const fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { slice::from_raw_parts_mut(self.pointer, self.byte_count) }
    }

    /// Returns a byte slice over the full pinned host allocation.
    #[must_use]
    pub const fn as_slice(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.pointer, self.byte_count) }
    }

    /// Returns the allocation size in bytes.
    #[must_use]
    pub const fn byte_count(&self) -> usize {
        self.byte_count
    }

    /// Frees the pinned host allocation on `device`'s context and returns any driver error.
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

    /// Copies `source` into `self` at `byte_offset` using relaxed atomic stores so multiple
    /// threads sharing an `Arc<Self>` can populate disjoint ranges concurrently without aliasing UB.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError::PinnedHostRangeOutOfBounds`] when `byte_offset + source.len()`
    /// exceeds the allocation size.
    pub fn write_disjoint_range(
        &self,
        byte_offset: usize,
        source: &[u8],
    ) -> Result<(), CudaDriverError> {
        self.ensure_byte_range(byte_offset, source.len()).map(|()| {
            let destination_ptr = unsafe { self.pointer.add(byte_offset) };
            let atomic_bytes =
                unsafe { slice::from_raw_parts(destination_ptr.cast::<AtomicU8>(), source.len()) };
            let (prefix, middle, suffix) = unsafe { atomic_bytes.align_to::<AtomicU64>() };
            let prefix_len = prefix.len();
            let middle_bytes = middle.len().saturating_mul(size_of::<u64>());
            let suffix_start = prefix_len.saturating_add(middle_bytes);

            for (destination_byte, &source_byte) in prefix.iter().zip(source) {
                destination_byte.store(source_byte, Ordering::Relaxed);
            }
            for (destination_word, &source_word) in middle.iter().zip(
                source
                    .get(prefix_len..)
                    .unwrap_or_default()
                    .as_chunks::<8>()
                    .0,
            ) {
                destination_word.store(u64::from_le_bytes(source_word), Ordering::Relaxed);
            }
            for (destination_byte, &source_byte) in suffix
                .iter()
                .zip(source.get(suffix_start..).unwrap_or_default())
            {
                destination_byte.store(source_byte, Ordering::Relaxed);
            }
        })
    }

    pub(crate) fn checked_byte_offset_pointer(
        &self,
        byte_offset: usize,
        byte_count: usize,
    ) -> Result<*const c_void, CudaDriverError> {
        self.ensure_byte_range(byte_offset, byte_count)
            .map(|()| unsafe { self.pointer.add(byte_offset) }.cast_const().cast())
    }

    pub(crate) fn checked_mut_byte_offset_pointer(
        &mut self,
        byte_offset: usize,
        byte_count: usize,
    ) -> Result<*mut c_void, CudaDriverError> {
        self.ensure_byte_range(byte_offset, byte_count)
            .map(|()| unsafe { self.pointer.add(byte_offset) }.cast())
    }

    fn ensure_byte_range(
        &self,
        byte_offset: usize,
        byte_count: usize,
    ) -> Result<(), CudaDriverError> {
        byte_offset
            .checked_add(byte_count)
            .filter(|&end| end <= self.byte_count)
            .map(|_| ())
            .ok_or(CudaDriverError::PinnedHostRangeOutOfBounds {
                byte_offset,
                byte_count,
                allocation_byte_count: self.byte_count,
            })
    }
}

impl Drop for CudaPinnedHostAllocation {
    fn drop(&mut self) {
        CudaDevice::set_raw_context_current(self.context);
        let _: c_uint = unsafe { cu_mem_free_host(self.pointer.cast()) };
    }
}
