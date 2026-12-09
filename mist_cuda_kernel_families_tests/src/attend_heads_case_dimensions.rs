use std::num::NonZeroU32;

use crate::kernel_families_tests_error::KernelFamiliesTestsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttendHeadsCaseDimensions {
    pub head_dimension: usize,
    pub query_head_count: usize,
    pub key_value_head_count: usize,
    pub query_heads_per_key_value_head: usize,
    pub token_query_element_count: usize,
    pub tokens_per_page: usize,
}

impl AttendHeadsCaseDimensions {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a dimension that does not fit `usize` or of arithmetic on the dimensions that overflows.
    pub fn new(
        head_dimension: NonZeroU32,
        query_head_count: NonZeroU32,
        key_value_head_count: NonZeroU32,
        tokens_per_page: NonZeroU32,
    ) -> Result<Self, KernelFamiliesTestsError> {
        usize::try_from(head_dimension.get())
            .and_then(|head_dimension| {
                usize::try_from(query_head_count.get()).and_then(|query_head_count| {
                    usize::try_from(key_value_head_count.get()).and_then(|key_value_head_count| {
                        usize::try_from(tokens_per_page.get()).map(|tokens_per_page| {
                            [
                                head_dimension,
                                query_head_count,
                                key_value_head_count,
                                tokens_per_page,
                            ]
                        })
                    })
                })
            })
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
            .and_then(
                |[
                    head_dimension,
                    query_head_count,
                    key_value_head_count,
                    tokens_per_page,
                ]| {
                    query_head_count
                        .checked_div(key_value_head_count)
                        .and_then(|query_heads_per_key_value_head| {
                            head_dimension.checked_mul(query_head_count).map(
                                |token_query_element_count| Self {
                                    head_dimension,
                                    query_head_count,
                                    key_value_head_count,
                                    query_heads_per_key_value_head,
                                    token_query_element_count,
                                    tokens_per_page,
                                },
                            )
                        })
                        .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
                },
            )
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a slot head index that overflows or lies past the slot values.
    pub fn slot_head(
        &self,
        slot_values: &[f64],
        slot: usize,
        key_value_head: usize,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        slot.checked_mul(self.key_value_head_count)
            .and_then(|slot_start| slot_start.checked_add(key_value_head))
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
            .and_then(|slot_head| {
                slot_values
                    .chunks_exact(self.head_dimension)
                    .nth(slot_head)
                    .map(<[f64]>::to_vec)
                    .ok_or(KernelFamiliesTestsError::SlotHeadMissing { slot_head })
            })
    }
}
