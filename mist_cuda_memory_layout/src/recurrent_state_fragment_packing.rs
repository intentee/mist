use std::num::NonZeroU64;

use crate::cuda_memory_layout_error::CudaMemoryLayoutError;
use crate::cuda_recurrent_state_fragment_placement::CudaRecurrentStateFragmentPlacement;

enum FragmentSlot {
    InKvPage {
        page_ordinal: usize,
        byte_offset_in_kv_page: u64,
    },
    OnNewKvPage {
        page_ordinal: usize,
    },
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

        first_free_byte_offsets_of_kv_pages
            .iter()
            .map(|&free_offset| {
                free_offset
                    .checked_next_multiple_of(fragment_alignment.get())
                    .ok_or(CudaMemoryLayoutError::RecurrentStateFragmentOffsetOverflow)
            })
            .collect::<Result<Vec<u64>, CudaMemoryLayoutError>>()
            .map(|aligned_offsets| {
                aligned_offsets
                    .iter()
                    .enumerate()
                    .find(|&(_, &aligned_offset)| {
                        aligned_offset
                            .checked_add(fragment_byte_count)
                            .is_some_and(|fragment_end| fragment_end <= bytes_per_kv_page.get())
                    })
                    .map_or(
                        FragmentSlot::OnNewKvPage {
                            page_ordinal: aligned_offsets.len(),
                        },
                        |(page_ordinal, &byte_offset_in_kv_page)| FragmentSlot::InKvPage {
                            page_ordinal,
                            byte_offset_in_kv_page,
                        },
                    )
            })
            .and_then(|slot| {
                let (FragmentSlot::InKvPage { page_ordinal, .. }
                | FragmentSlot::OnNewKvPage { page_ordinal }) = slot;

                u32::try_from(page_ordinal)
                    .ok()
                    .ok_or(CudaMemoryLayoutError::RecurrentStatePageOrdinalExceedsU32)
                    .map(|ordinal_among_recurrent_state_pages| {
                        let byte_offset_in_kv_page = match slot {
                            FragmentSlot::InKvPage {
                                page_ordinal,
                                byte_offset_in_kv_page,
                            } => {
                                first_free_byte_offsets_of_kv_pages
                                    .iter_mut()
                                    .skip(page_ordinal)
                                    .take(1)
                                    .for_each(|free_offset| {
                                        *free_offset = byte_offset_in_kv_page
                                            .saturating_add(fragment_byte_count);
                                    });

                                byte_offset_in_kv_page
                            }
                            FragmentSlot::OnNewKvPage { .. } => {
                                first_free_byte_offsets_of_kv_pages.push(fragment_byte_count);

                                0
                            }
                        };

                        placements.push(CudaRecurrentStateFragmentPlacement {
                            ordinal_among_recurrent_state_pages,
                            byte_offset_in_kv_page,
                        });

                        Self {
                            placements,
                            first_free_byte_offsets_of_kv_pages,
                        }
                    })
            })
    }
}
