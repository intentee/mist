use std::num::NonZeroU64;

use crate::cuda_memory_layout_error::CudaMemoryLayoutError;
use crate::cuda_recurrent_state_fragment_placement::CudaRecurrentStateFragmentPlacement;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaRecurrentStateFragmentMap {
    pub placements: Vec<CudaRecurrentStateFragmentPlacement>,
    pub kv_pages_per_recurrent_state: u32,
}

impl CudaRecurrentStateFragmentMap {
    /// # Errors
    ///
    /// Returns the [`CudaMemoryLayoutError`] of a fragment larger than a KV page, or of offsets or page ordinals that overflow.
    pub fn packed(
        fragment_byte_counts: &[u64],
        bytes_per_kv_page: NonZeroU64,
        fragment_alignment: NonZeroU64,
    ) -> Result<Self, CudaMemoryLayoutError> {
        let mut placements = Vec::with_capacity(fragment_byte_counts.len());
        let mut next_free = CudaRecurrentStateFragmentPlacement {
            ordinal_among_recurrent_state_pages: 0,
            byte_offset_in_kv_page: 0,
        };

        for &fragment_byte_count in fragment_byte_counts {
            if fragment_byte_count > bytes_per_kv_page.get() {
                return Err(
                    CudaMemoryLayoutError::RecurrentStateFragmentLargerThanKvPage {
                        fragment_byte_count,
                        bytes_per_kv_page,
                    },
                );
            }

            let aligned_offset = next_free
                .byte_offset_in_kv_page
                .checked_next_multiple_of(fragment_alignment.get())
                .ok_or(CudaMemoryLayoutError::RecurrentStateFragmentOffsetOverflow)?;
            let placement = if aligned_offset
                .checked_add(fragment_byte_count)
                .is_some_and(|fragment_end| fragment_end <= bytes_per_kv_page.get())
            {
                CudaRecurrentStateFragmentPlacement {
                    ordinal_among_recurrent_state_pages: next_free
                        .ordinal_among_recurrent_state_pages,
                    byte_offset_in_kv_page: aligned_offset,
                }
            } else {
                CudaRecurrentStateFragmentPlacement {
                    ordinal_among_recurrent_state_pages: next_free
                        .ordinal_among_recurrent_state_pages
                        .checked_add(1)
                        .ok_or(CudaMemoryLayoutError::RecurrentStatePageOrdinalExceedsU32)?,
                    byte_offset_in_kv_page: 0,
                }
            };

            placements.push(placement);
            next_free = CudaRecurrentStateFragmentPlacement {
                ordinal_among_recurrent_state_pages: placement.ordinal_among_recurrent_state_pages,
                byte_offset_in_kv_page: placement
                    .byte_offset_in_kv_page
                    .saturating_add(fragment_byte_count),
            };
        }

        Ok(Self {
            kv_pages_per_recurrent_state: match placements.last() {
                Some(&CudaRecurrentStateFragmentPlacement {
                    ordinal_among_recurrent_state_pages,
                    ..
                }) => ordinal_among_recurrent_state_pages
                    .checked_add(1)
                    .ok_or(CudaMemoryLayoutError::RecurrentStatePageOrdinalExceedsU32)?,
                None => 0,
            },
            placements,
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
