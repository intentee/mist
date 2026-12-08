use std::num::NonZeroU64;

use crate::cuda_memory_layout_error::CudaMemoryLayoutError;
use crate::cuda_recurrent_state_fragment_placement::CudaRecurrentStateFragmentPlacement;
use crate::recurrent_state_fragment_packing::RecurrentStateFragmentPacking;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaRecurrentStateFragmentMap {
    pub placements: Vec<CudaRecurrentStateFragmentPlacement>,
    pub fragment_count: u32,
    pub kv_pages_per_recurrent_state: usize,
}

impl CudaRecurrentStateFragmentMap {
    /// # Errors
    ///
    /// Returns the [`CudaMemoryLayoutError`] of more fragments than u32 counts, of a fragment larger than a KV page, or of offsets or page ordinals that overflow.
    pub fn packed(
        fragment_byte_counts: &[u64],
        bytes_per_kv_page: NonZeroU64,
        fragment_alignment: NonZeroU64,
    ) -> Result<Self, CudaMemoryLayoutError> {
        u32::try_from(fragment_byte_counts.len())
            .ok()
            .ok_or(CudaMemoryLayoutError::RecurrentStateFragmentCountExceedsU32)
            .and_then(|fragment_count| {
                fragment_byte_counts
                    .iter()
                    .try_fold(
                        RecurrentStateFragmentPacking {
                            placements: Vec::with_capacity(fragment_byte_counts.len()),
                            first_free_byte_offsets_of_kv_pages: Vec::new(),
                        },
                        |packing, &fragment_byte_count| {
                            packing.with_fragment(
                                fragment_byte_count,
                                bytes_per_kv_page,
                                fragment_alignment,
                            )
                        },
                    )
                    .map(
                        |RecurrentStateFragmentPacking {
                             placements,
                             first_free_byte_offsets_of_kv_pages,
                         }| Self {
                            placements,
                            fragment_count,
                            kv_pages_per_recurrent_state: first_free_byte_offsets_of_kv_pages.len(),
                        },
                    )
            })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use super::CudaRecurrentStateFragmentMap;
    use crate::cuda_memory_layout_error::CudaMemoryLayoutError;
    use crate::cuda_recurrent_state_fragment_placement::CudaRecurrentStateFragmentPlacement;

    fn packed(
        fragment_byte_counts: &[u64],
    ) -> Result<CudaRecurrentStateFragmentMap, CudaMemoryLayoutError> {
        CudaRecurrentStateFragmentMap::packed(
            fragment_byte_counts,
            NonZeroU64::new(100).unwrap(),
            NonZeroU64::new(16).unwrap(),
        )
    }

    #[test]
    fn fragments_fill_a_kv_page_at_aligned_offsets_and_continue_on_the_next() {
        assert_eq!(
            packed(&[40, 30, 40]).unwrap(),
            CudaRecurrentStateFragmentMap {
                placements: vec![
                    CudaRecurrentStateFragmentPlacement {
                        ordinal_among_recurrent_state_pages: 0,
                        byte_offset_in_kv_page: 0,
                    },
                    CudaRecurrentStateFragmentPlacement {
                        ordinal_among_recurrent_state_pages: 0,
                        byte_offset_in_kv_page: 48,
                    },
                    CudaRecurrentStateFragmentPlacement {
                        ordinal_among_recurrent_state_pages: 1,
                        byte_offset_in_kv_page: 0,
                    },
                ],
                fragment_count: 3,
                kv_pages_per_recurrent_state: 2,
            }
        );
    }

    #[test]
    fn later_recurrent_state_fragment_is_placed_in_the_room_left_in_an_earlier_kv_page() {
        assert_eq!(
            packed(&[40, 70, 40]).unwrap(),
            CudaRecurrentStateFragmentMap {
                placements: vec![
                    CudaRecurrentStateFragmentPlacement {
                        ordinal_among_recurrent_state_pages: 0,
                        byte_offset_in_kv_page: 0,
                    },
                    CudaRecurrentStateFragmentPlacement {
                        ordinal_among_recurrent_state_pages: 1,
                        byte_offset_in_kv_page: 0,
                    },
                    CudaRecurrentStateFragmentPlacement {
                        ordinal_among_recurrent_state_pages: 0,
                        byte_offset_in_kv_page: 48,
                    },
                ],
                fragment_count: 3,
                kv_pages_per_recurrent_state: 2,
            }
        );
    }

    #[test]
    fn model_without_recurrent_state_takes_no_kv_pages() {
        assert_eq!(
            packed(&[]).unwrap(),
            CudaRecurrentStateFragmentMap {
                placements: Vec::new(),
                fragment_count: 0,
                kv_pages_per_recurrent_state: 0,
            }
        );
    }

    #[test]
    fn fragment_larger_than_a_kv_page_is_rejected() {
        assert_eq!(
            packed(&[40, 101]),
            Err(
                CudaMemoryLayoutError::RecurrentStateFragmentLargerThanKvPage {
                    fragment_byte_count: 101,
                    bytes_per_kv_page: NonZeroU64::new(100).unwrap(),
                }
            )
        );
    }
}
