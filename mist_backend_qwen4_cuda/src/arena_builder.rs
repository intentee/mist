use crate::arena_slice_plan::ArenaSlicePlan;
use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;

/// Alignment in bytes for every device buffer carved from a static arena (satisfies TMA and MMA).
const ARENA_ALIGNMENT_BYTES: usize = 256;

/// Deterministic 256-byte-aligned bump planner for static device allocations.
#[derive(Clone, Copy, Debug, Default)]
pub struct ArenaBuilder {
    next_offset: usize,
    overflowed: bool,
}

impl ArenaBuilder {
    pub fn checked_product_bytes(
        counts: &[u32],
        element_bytes: usize,
    ) -> Result<usize, Qwen4CudaBackendError> {
        counts
            .iter()
            .try_fold(element_bytes, |accumulator, &count| {
                usize::try_from(count)
                    .ok()
                    .and_then(|dimension| accumulator.checked_mul(dimension))
            })
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
    }

    pub fn reserve(&mut self, byte_count: usize) -> ArenaSlicePlan {
        if let Some((aligned_offset, end)) = self
            .next_offset
            .checked_next_multiple_of(ARENA_ALIGNMENT_BYTES)
            .and_then(|aligned_offset| {
                aligned_offset
                    .checked_add(byte_count)
                    .map(|end| (aligned_offset, end))
            })
        {
            self.next_offset = end;
            ArenaSlicePlan {
                byte_offset: aligned_offset,
                byte_count,
            }
        } else {
            self.overflowed = true;
            ArenaSlicePlan {
                byte_offset: 0,
                byte_count: 0,
            }
        }
    }

    pub fn reserve_elements(&mut self, counts: &[u32], element_bytes: usize) -> ArenaSlicePlan {
        if let Ok(byte_count) = Self::checked_product_bytes(counts, element_bytes) {
            self.reserve(byte_count)
        } else {
            self.overflowed = true;
            ArenaSlicePlan {
                byte_offset: 0,
                byte_count: 0,
            }
        }
    }

    pub fn total_bytes(self) -> Result<usize, Qwen4CudaBackendError> {
        (!self.overflowed)
            .then_some(self.next_offset.max(ARENA_ALIGNMENT_BYTES))
            .and_then(|bytes| bytes.checked_next_multiple_of(ARENA_ALIGNMENT_BYTES))
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
    }
}

#[cfg(test)]
mod tests {
    use crate::arena_builder::ArenaBuilder;
    use crate::arena_slice_plan::ArenaSlicePlan;
    use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;

    #[test]
    fn arena_builder_latches_overflow_in_reserve_and_reserve_elements() {
        let mut first = ArenaBuilder::default();
        let _: ArenaSlicePlan = first.reserve(1);
        let _: ArenaSlicePlan = first.reserve(usize::MAX);
        assert!(matches!(
            first.total_bytes(),
            Err(Qwen4CudaBackendError::ByteSizeOverflow)
        ));

        let mut second = ArenaBuilder::default();
        let _: ArenaSlicePlan = second.reserve_elements(&[u32::MAX, u32::MAX], usize::MAX);
        assert!(matches!(
            second.total_bytes(),
            Err(Qwen4CudaBackendError::ByteSizeOverflow)
        ));
    }
}
