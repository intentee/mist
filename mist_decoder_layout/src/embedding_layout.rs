use std::num::NonZeroU32;

use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EmbeddingLayout {
    pub tensor_name: String,
    pub row_count: NonZeroU32,
    pub width: NonZeroU32,
    pub dtype: DenseFloatDtype,
}
