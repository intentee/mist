use std::num::NonZeroU64;

use crate::cuda_memory_layout_error::CudaMemoryLayoutError;
use crate::cuda_recurrent_state_fragment_placement::CudaRecurrentStateFragmentPlacement;

pub struct RecurrentStateFragmentPacking {
    pub placements: Vec<CudaRecurrentStateFragmentPlacement>,
    pub next_free_placement: CudaRecurrentStateFragmentPlacement,
}

impl RecurrentStateFragmentPacking {
    pub fn with_fragment(
        self,
        fragment_byte_count: u64,
        bytes_per_kv_page: NonZeroU64,
        fragment_alignment: NonZeroU64,
    ) -> Result<Self, CudaMemoryLayoutError> {
        let Self {
            mut placements,
            next_free_placement,
        } = self;

        if fragment_byte_count > bytes_per_kv_page.get() {
            return Err(
                CudaMemoryLayoutError::RecurrentStateFragmentLargerThanKvPage {
                    fragment_byte_count,
                    bytes_per_kv_page,
                },
            );
        }

        next_free_placement
            .byte_offset_in_kv_page
            .checked_next_multiple_of(fragment_alignment.get())
            .ok_or(CudaMemoryLayoutError::RecurrentStateFragmentOffsetOverflow)
            .and_then(|aligned_offset| {
                if aligned_offset
                    .checked_add(fragment_byte_count)
                    .is_some_and(|fragment_end| fragment_end <= bytes_per_kv_page.get())
                {
                    Ok(CudaRecurrentStateFragmentPlacement {
                        ordinal_among_recurrent_state_pages: next_free_placement
                            .ordinal_among_recurrent_state_pages,
                        byte_offset_in_kv_page: aligned_offset,
                    })
                } else {
                    next_free_placement
                        .ordinal_among_recurrent_state_pages
                        .checked_add(1)
                        .ok_or(CudaMemoryLayoutError::RecurrentStatePageOrdinalExceedsU32)
                        .map(|ordinal_among_recurrent_state_pages| {
                            CudaRecurrentStateFragmentPlacement {
                                ordinal_among_recurrent_state_pages,
                                byte_offset_in_kv_page: 0,
                            }
                        })
                }
            })
            .map(|placement| {
                placements.push(placement);

                Self {
                    placements,
                    next_free_placement: CudaRecurrentStateFragmentPlacement {
                        ordinal_among_recurrent_state_pages: placement
                            .ordinal_among_recurrent_state_pages,
                        byte_offset_in_kv_page: placement
                            .byte_offset_in_kv_page
                            .saturating_add(fragment_byte_count),
                    },
                }
            })
    }
}
