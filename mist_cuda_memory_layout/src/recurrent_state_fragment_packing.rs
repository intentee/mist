use std::num::NonZeroU64;

use crate::cuda_memory_layout_error::CudaMemoryLayoutError;
use crate::cuda_recurrent_state_fragment_placement::CudaRecurrentStateFragmentPlacement;

struct FragmentSlot {
    page_ordinal: usize,
    byte_offset_in_kv_page: u64,
}

pub struct RecurrentStateFragmentPacking {
    pub placements: Vec<CudaRecurrentStateFragmentPlacement>,
    pub first_free_byte_offsets_of_kv_pages: Vec<u64>,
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
            mut first_free_byte_offsets_of_kv_pages,
        } = self;

        if fragment_byte_count > bytes_per_kv_page.get() {
            return Err(
                CudaMemoryLayoutError::RecurrentStateFragmentLargerThanKvPage {
                    fragment_byte_count,
                    bytes_per_kv_page,
                },
            );
        }

        let aligned_offsets = first_free_byte_offsets_of_kv_pages
            .iter()
            .map(|&free_offset| {
                free_offset
                    .checked_next_multiple_of(fragment_alignment.get())
                    .ok_or(CudaMemoryLayoutError::RecurrentStateFragmentOffsetOverflow)
            })
            .collect::<Result<Vec<u64>, CudaMemoryLayoutError>>()?;
        let slot = aligned_offsets
            .iter()
            .enumerate()
            .find(|&(_, &aligned_offset)| {
                aligned_offset
                    .checked_add(fragment_byte_count)
                    .is_some_and(|fragment_end| fragment_end <= bytes_per_kv_page.get())
            })
            .map_or(
                FragmentSlot {
                    page_ordinal: first_free_byte_offsets_of_kv_pages.len(),
                    byte_offset_in_kv_page: 0,
                },
                |(page_ordinal, &byte_offset_in_kv_page)| FragmentSlot {
                    page_ordinal,
                    byte_offset_in_kv_page,
                },
            );

        if slot.page_ordinal == first_free_byte_offsets_of_kv_pages.len() {
            first_free_byte_offsets_of_kv_pages.push(0);
        }

        let ordinal_among_recurrent_state_pages = u32::try_from(slot.page_ordinal)
            .ok()
            .ok_or(CudaMemoryLayoutError::RecurrentStatePageOrdinalExceedsU32)?;

        first_free_byte_offsets_of_kv_pages
            .get_mut(slot.page_ordinal)
            .map(|free_offset| {
                *free_offset = slot
                    .byte_offset_in_kv_page
                    .saturating_add(fragment_byte_count);
            })
            .ok_or(CudaMemoryLayoutError::RecurrentStatePageOrdinalExceedsU32)?;
        placements.push(CudaRecurrentStateFragmentPlacement {
            ordinal_among_recurrent_state_pages,
            byte_offset_in_kv_page: slot.byte_offset_in_kv_page,
        });

        Ok(Self {
            placements,
            first_free_byte_offsets_of_kv_pages,
        })
    }
}
