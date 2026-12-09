use mist_transformer_decoder_tensor_inventory::shared_delta_net_layout::SharedDeltaNetLayout;

use crate::reference_dimension::reference_dimension;
use crate::reference_transformer_error::ReferenceTransformerError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReferenceDeltaRuleHeads {
    pub convolution_kernel_size: usize,
    pub query_key_head_dimension: usize,
    pub query_or_key_width: usize,
    pub value_head_dimension: usize,
    pub value_head_count: usize,
    pub value_heads_per_query_key_head: usize,
    pub query_scale: f64,
    pub l2_norm_epsilon: f64,
}

impl ReferenceDeltaRuleHeads {
    /// # Errors
    ///
    /// Returns the [`ReferenceTransformerError`] of a head count or dimension that does not fit `usize`, or of a query-key width that overflows.
    pub fn new(
        SharedDeltaNetLayout {
            heads,
            convolution_kernel_size,
            l2_norm_epsilon,
            ..
        }: &SharedDeltaNetLayout,
    ) -> Result<Self, ReferenceTransformerError> {
        Ok(Self {
            convolution_kernel_size: reference_dimension(*convolution_kernel_size)?,
            query_key_head_dimension: reference_dimension(heads.query_key_head_dimension)?,
            query_or_key_width: reference_dimension(
                heads
                    .query_key_head_count
                    .checked_mul(heads.query_key_head_dimension)
                    .ok_or(ReferenceTransformerError::QueryKeyWidthOverflow)?,
            )?,
            value_head_dimension: reference_dimension(heads.value_head_dimension)?,
            value_head_count: reference_dimension(heads.value_head_count)?,
            value_heads_per_query_key_head: usize::try_from(heads.value_heads_per_query_key_head())
                .map_err(ReferenceTransformerError::DimensionExceedsUsize)?,
            query_scale: heads.query_scale(),
            l2_norm_epsilon: *l2_norm_epsilon,
        })
    }
}
