use std::ffi::c_uint;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::num::NonZeroUsize;
use std::ptr;
use std::slice;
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

struct AlignedWordRange {
    word_offset: usize,
    word_count: usize,
}

/// Portable page-locked host buffer backed strictly by `AtomicU64` words.
///
/// Unlike [`crate::cuda_pinned_host_allocation::CudaPinnedHostAllocation`], this buffer never
/// exposes `&[u8]` or `&mut [u8]`, allowing concurrent disjoint writes across threads via shared
/// references without aliasing undefined behavior.
#[derive(Debug)]
pub struct CudaPinnedHostAtomicBuffer {
    pointer: *mut AtomicU64,
    word_count: usize,
    context: *mut c_void,
}

unsafe impl Send for CudaPinnedHostAtomicBuffer {}

unsafe impl Sync for CudaPinnedHostAtomicBuffer {}

impl CudaPinnedHostAtomicBuffer {
    /// Allocates and zero-initializes `word_count` 64-bit atomic words of portable page-locked host memory.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `word_count * 8` overflows, `device` cannot be made
    /// current, or allocation fails.
    pub fn new(device: &CudaDevice, word_count: NonZeroUsize) -> Result<Self, CudaDriverError> {
        word_count
            .get()
            .checked_mul(size_of::<u64>())
            .ok_or(CudaDriverError::PinnedHostRangeOutOfBounds {
                byte_offset: 0,
                byte_count: usize::MAX,
                allocation_byte_count: 0,
            })
            .and_then(|byte_count| {
                device.make_current().and_then(|()| {
                    let mut pointer: *mut c_void = ptr::null_mut();

                    CudaStatus::result_of(
                        unsafe {
                            cu_mem_host_alloc(
                                &raw mut pointer,
                                byte_count,
                                MEM_HOST_ALLOC_PORTABLE_FLAG,
                            )
                        },
                        |status| CudaDriverError::PinnedHostMemoryNotAllocated {
                            byte_count,
                            status,
                        },
                    )
                    .map(|()| {
                        unsafe { ptr::write_bytes(pointer.cast::<u8>(), 0, byte_count) };

                        Self {
                            pointer: pointer.cast::<AtomicU64>(),
                            word_count: word_count.get(),
                            context: device.raw_context(),
                        }
                    })
                })
            })
    }

    /// Returns the allocation size in bytes.
    #[must_use]
    pub const fn byte_count(&self) -> usize {
        self.word_count.saturating_mul(size_of::<u64>())
    }

    /// Copies an 8-byte-aligned byte range out of the buffer using relaxed atomic word loads.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError::PinnedHostRangeOutOfBounds`] when `byte_offset` or `byte_count`
    /// is not 8-byte aligned or exceeds the allocation size.
    pub fn copy_aligned_bytes(
        &self,
        byte_offset: usize,
        byte_count: usize,
    ) -> Result<Vec<u8>, CudaDriverError> {
        self.ensure_aligned_byte_range(byte_offset, byte_count).map(
            |AlignedWordRange {
                 word_offset,
                 word_count,
             }| {
                let words =
                    unsafe { slice::from_raw_parts(self.pointer.add(word_offset), word_count) };
                let mut output = Vec::with_capacity(byte_count);
                for word in words {
                    output.extend_from_slice(&word.load(Ordering::Relaxed).to_ne_bytes());
                }
                output
            },
        )
    }

    /// Frees the pinned host buffer on `device`'s context and returns any driver error.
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

    /// Writes an 8-byte-aligned `source` slice into `self` at 8-byte-aligned `byte_offset` using
    /// relaxed `AtomicU64` stores so threads sharing an `Arc<Self>` can populate disjoint ranges.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError::PinnedHostRangeOutOfBounds`] when `byte_offset` or
    /// `source.len()` is not 8-byte aligned or exceeds the allocation size.
    pub fn write_aligned_words(
        &self,
        byte_offset: usize,
        source: &[u8],
    ) -> Result<(), CudaDriverError> {
        self.ensure_aligned_byte_range(byte_offset, source.len())
            .map(
                |AlignedWordRange {
                     word_offset,
                     word_count,
                 }| {
                    let words =
                        unsafe { slice::from_raw_parts(self.pointer.add(word_offset), word_count) };
                    for (destination_word, &source_word) in
                        words.iter().zip(source.as_chunks::<8>().0)
                    {
                        destination_word.store(u64::from_ne_bytes(source_word), Ordering::Relaxed);
                    }
                },
            )
    }

    pub(crate) fn checked_byte_offset_pointer(
        &self,
        byte_offset: usize,
        byte_count: usize,
    ) -> Result<*const c_void, CudaDriverError> {
        let allocation_byte_count = self.byte_count();
        byte_offset
            .checked_add(byte_count)
            .filter(|&end| end <= allocation_byte_count)
            .ok_or(CudaDriverError::PinnedHostRangeOutOfBounds {
                byte_offset,
                byte_count,
                allocation_byte_count,
            })
            .map(|_| {
                unsafe { self.pointer.cast::<u8>().add(byte_offset) }
                    .cast_const()
                    .cast()
            })
    }

    fn ensure_aligned_byte_range(
        &self,
        byte_offset: usize,
        byte_count: usize,
    ) -> Result<AlignedWordRange, CudaDriverError> {
        let allocation_byte_count = self.byte_count();
        let word_bytes = NonZeroUsize::MIN.saturating_add(size_of::<u64>().saturating_sub(1));
        (byte_offset.is_multiple_of(word_bytes.get())
            && byte_count.is_multiple_of(word_bytes.get()))
        .then(|| {
            byte_offset
                .checked_add(byte_count)
                .filter(|&end| end <= allocation_byte_count)
        })
        .flatten()
        .map(|_| AlignedWordRange {
            word_offset: byte_offset / word_bytes,
            word_count: byte_count / word_bytes,
        })
        .ok_or(CudaDriverError::PinnedHostRangeOutOfBounds {
            byte_offset,
            byte_count,
            allocation_byte_count,
        })
    }
}

impl Drop for CudaPinnedHostAtomicBuffer {
    fn drop(&mut self) {
        CudaDevice::set_raw_context_current(self.context);
        let _: c_uint = unsafe { cu_mem_free_host(self.pointer.cast()) };
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::CudaPinnedHostAtomicBuffer;
    use crate::cuda_device::CudaDevice;
    use crate::cuda_driver_error::CudaDriverError;

    #[test]
    fn atomic_pinned_buffer_writes_reads_rejects_invalid_ranges_and_frees_cleanly() {
        let device = CudaDevice::open_only_visible().unwrap();
        let word_count = NonZeroUsize::new(4).unwrap();
        let buffer = CudaPinnedHostAtomicBuffer::new(&device, word_count).unwrap();
        assert_eq!(buffer.byte_count(), 32);

        let payload = [1_u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        buffer.write_aligned_words(8, &payload).unwrap();
        assert_eq!(buffer.copy_aligned_bytes(8, 16).unwrap(), payload);

        assert!(matches!(
            buffer.write_aligned_words(4, &payload),
            Err(CudaDriverError::PinnedHostRangeOutOfBounds { .. })
        ));
        assert!(matches!(
            buffer.write_aligned_words(0, &[0_u8; 3]),
            Err(CudaDriverError::PinnedHostRangeOutOfBounds { .. })
        ));
        assert!(matches!(
            buffer.write_aligned_words(24, &payload),
            Err(CudaDriverError::PinnedHostRangeOutOfBounds { .. })
        ));
        assert!(matches!(
            buffer.copy_aligned_bytes(0, 40),
            Err(CudaDriverError::PinnedHostRangeOutOfBounds { .. })
        ));
        assert!(matches!(
            buffer.checked_byte_offset_pointer(24, 16),
            Err(CudaDriverError::PinnedHostRangeOutOfBounds { .. })
        ));
        assert!(matches!(
            CudaPinnedHostAtomicBuffer::new(&device, NonZeroUsize::MAX),
            Err(CudaDriverError::PinnedHostRangeOutOfBounds { .. })
        ));

        buffer.free(&device).unwrap();

        let dropped_buffer = CudaPinnedHostAtomicBuffer::new(&device, word_count).unwrap();
        drop(dropped_buffer);

        device.close().unwrap();
        assert!(CudaDevice::verify_only_visible_released().is_ok());
    }
}
