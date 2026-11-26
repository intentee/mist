use std::num::NonZeroU32;

use crate::reference_transformer_error::ReferenceTransformerError;

/// # Errors
///
/// Returns [`ReferenceTransformerError::DimensionExceedsUsize`] when the dimension does not fit `usize`.
pub fn reference_dimension(dimension: NonZeroU32) -> Result<usize, ReferenceTransformerError> {
    usize::try_from(dimension.get()).map_err(ReferenceTransformerError::DimensionExceedsUsize)
}
